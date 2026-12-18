package com.llmate.openai;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.exception.LlmErrorCode;
import com.llmate.exception.LlmException;
import com.llmate.gateway.LlmGateway;
import com.llmate.model.*;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.web.bind.annotation.*;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

import java.util.*;

/**
 * Stateless OpenAI Responses API ({@code POST /v1/responses}), bridged to the chat path: the request is translated to
 * a chat-completions body (same routing, fallbacks, limits, cost), the answer is translated back to {@code output}
 * items. {@code background:true} runs the call on this instance and is polled with GET (cancel disposes it).
 * {@code previous_response_id} / {@code conversation} use LLMate's stores. {@code mcp}, {@code file_search} and
 * {@code web_search} are bridged; image_generation is emulated on the images gateway when no wire deployment serves the model; other built-in tools are forwarded raw to an {@code openai-passthrough} deployment
 * ({@link ResponsesForwarder}), else refused (400).
 */
@RestController
@RequestMapping("/v1")
public class OpenAiResponsesController {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final LlmGateway gateway;
    private final ResponseStore store;
    private final ConversationStore conversations;

    @org.springframework.beans.factory.annotation.Autowired
    public OpenAiResponsesController(LlmGateway gateway, ResponseStore store, ConversationStore conversations) {
        this.gateway = gateway;
        this.store = store;
        this.conversations = conversations;
        this.forwarder = new ResponsesForwarder(gateway, new WireIdAffinity());
    }

    /** Built-in tools the bridge cannot run go to openai-passthrough deployments; their ids are kept in this affinity. */
    private ResponsesForwarder forwarder;

    @org.springframework.beans.factory.annotation.Autowired(required = false)
    void setAffinity(WireIdAffinity affinity) {
        this.forwarder = new ResponsesForwarder(gateway, affinity);
    }

    /** Stored prompt templates ({@code llmate.prompts}); without any, {@code prompt} goes raw to a wire deployment. */
    private PromptTemplates prompts = new PromptTemplates(Map.of());

    @org.springframework.beans.factory.annotation.Autowired(required = false)
    void setProps(com.llmate.config.LlmateProperties props) {
        this.prompts = new PromptTemplates(props.getPrompts());
    }

    public OpenAiResponsesController(LlmGateway gateway) {
        this(gateway, new ResponseStore(), new ConversationStore());
    }

    @PostMapping("/responses")
    public Mono<ResponseEntity<Object>> responses(@RequestBody Map<String, Object> body,
            @RequestHeader Map<String, String> headers) {
        return responses(body, headers, false, false);
    }

    private Mono<ResponseEntity<Object>> responses(Map<String, Object> body, Map<String, String> headers, boolean emulateImage) {
        return responses(body, headers, emulateImage, false);
    }

    /**
     * {@code emulateImage}: the {@code image_generation} tool is run by LLMate (no wire deployment serves the model).
     * {@code liveEvents}: a background + stream request whose plain model call streams its events into the store as they come.
     */
    private Mono<ResponseEntity<Object>> responses(Map<String, Object> request, Map<String, String> headers, boolean emulateImage,
            boolean liveEvents) {
        return responses(request, headers, emulateImage, emulateImage && codeInterpreter != null, liveEvents);
    }

    /** As above; {@code emulateCode}: the {@code code_interpreter} tool is run by LLMate in its sandbox (no wire deployment). */
    private Mono<ResponseEntity<Object>> responses(Map<String, Object> request, Map<String, String> headers, boolean emulateImage,
            boolean emulateCode, boolean liveEvents) {
        Map<String, Object> body = withLoadedTools(prompts.expand(request));
        java.util.Optional<String> hosted = ResponsesForwarder.hostedTool(body, emulateImage, emulateCode, programs != null);
        if (hosted.isEmpty() && body.get("prompt") != null) {
            // a stored prompt template goes raw to an openai-passthrough deployment, as built-in tools do
            hosted = java.util.Optional.of(ResponsesForwarder.PROMPT_TEMPLATE);
        }
        boolean upstreamPrevious = body.get("previous_response_id") instanceof String prev && store.load(prev).isEmpty()
                && forwarder != null && forwardedId(prev);
        Map<String, Object> moderation = OpenAiController.moderationParam(body);
        if (moderation != null && (hosted.isPresent() || upstreamPrevious || Boolean.TRUE.equals(body.get("stream"))
                || Boolean.TRUE.equals(body.get("background")) || hasMcp(body) || hasFileSearch(body)
                || (webSearch != null && hasWebSearch(body)))) {
            throw new OpenAiController.OpenAiBadRequest("'moderation' is supported on non-streamed, non-background responses"
                    + " without tools or previous_response_id", "moderation", "unsupported_parameter");
        }
        if (hosted.isPresent() || upstreamPrevious) {
            String tool = hosted.orElse("previous_response_id");
            String convId = conversationId(body);
            java.util.function.Consumer<List<Map<String, Object>>> onDone = out -> { };
            if (convId != null) {
                if (body.get("previous_response_id") != null) {
                    throw new OpenAiController.OpenAiBadRequest("use either 'previous_response_id' or 'conversation'",
                            "conversation", null);
                }
                if (conversations.load(convId).isEmpty()) {
                    throw new OpenAiController.OpenAiNotFound("Conversation with id '" + convId + "' not found.", "conversation");
                }
                List<Map<String, Object>> inputs = inputItems(body);
                onDone = out -> appendItems(convId, inputs, out);
            }
            java.util.function.Consumer<List<Map<String, Object>>> keep = onDone;
            // the built-in tools LLMate can run itself: image_generation (images gateway), code_interpreter (sandbox, when enabled)
            boolean emulable = hosted.isPresent() && !ResponsesForwarder.PROMPT_TEMPLATE.equals(tool)
                    && ResponsesForwarder.hostedTool(body, true, codeInterpreter != null, programs != null).isEmpty();
            if (emulable && forwarder == null) {
                return responses(body, headers, true, codeInterpreter != null, false);
            }
            Mono<ResponseEntity<Object>> forwarded = Mono.fromCallable(() -> forwarder.create(body, tool, keep))
                    .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
            // no wire deployment serves the model: those tools run in LLMate instead
            return emulable
                    ? forwarded.onErrorResume(OpenAiController.OpenAiBadRequest.class,
                            e -> "unsupported_parameter".equals(e.code()) && "tools".equals(e.param())
                                    ? responses(body, headers, true, codeInterpreter != null, false) : Mono.error(e))
                    : forwarded;
        }
        checkAudioOutput(body);
        Integer compactAt = compactThreshold(body);
        if (compactAt != null) {
            return withCompaction(body, headers, compactAt);
        }
        if (Boolean.TRUE.equals(body.get("background")) && Boolean.TRUE.equals(body.get("stream"))) {
            // background + stream: the run is queued as a plain background call, then its events are streamed (response.queued
            // first); the events are stored when the run ends, and GET /responses/{id}?stream=true&starting_after=N resumes them
            Map<String, Object> queuedBody = new LinkedHashMap<>(body);
            queuedBody.put("stream", false);
            return responses(queuedBody, headers, false, true).map(entity -> {
                if (!(entity.getBody() instanceof Map<?, ?> queued) || !"queued".equals(queued.get("status"))) {
                    return entity;
                }
                @SuppressWarnings("unchecked")
                Map<String, Object> resp = (Map<String, Object>) queued;
                Map<String, Object> echoed = new LinkedHashMap<>(resp);
                echoed.put("stream", true);
                Flux<ServerSentEvent<String>> events = Flux.concat(
                        Flux.just(ev(new int[] {0}, "response.queued", Map.of("response", echoed))),
                        resume(String.valueOf(resp.get("id")), 0));
                return ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM)
                        .<Object>body(OpenAiController.withObfuscation(events, body));
            });
        }
        String convId = conversationId(body);
        List<Map<String, Object>> history = convId != null ? conversationHistory(convId) : historyOf(body);
        List<Decision> decisions = decisions(body, history);
        Map<String, Object> chatBody = toChatBody(body, history);
        LlmChatRequest req = OpenAiController.toChatRequest(chatBody, headers);
        boolean truncate = "auto".equals(body.get("truncation"));
        boolean emulatedSearch = webSearch != null && hasWebSearch(body);
        if (truncate && (hasMcp(body) || hasFileSearch(body) || emulatedSearch)) {
            throw new OpenAiController.OpenAiBadRequest("truncation 'auto' is not supported with 'mcp', 'file_search' or an emulated 'web_search'",
                    "truncation", "unsupported_parameter");
        }
        boolean stream = Boolean.TRUE.equals(body.get("stream"));
        boolean keep = !Boolean.FALSE.equals(body.get("store"));
        String respId = newId("resp_");
        List<Map<String, Object>> inputs = inputItems(body);
        Saver saver = (resp, answer) -> {
            if (convId != null) {
                resp.put("conversation", Map.of("id", convId));
                @SuppressWarnings("unchecked")
                List<Map<String, Object>> out = (List<Map<String, Object>>) resp.get("output");
                var c = conversations.load(convId);
                if (c.isPresent()) {
                    c.get().items().addAll(inputs);
                    // an item the conversation already holds (the compaction item) is not appended twice
                    Set<Object> held = new java.util.HashSet<>();
                    c.get().items().forEach(i -> held.add(i.get("id")));
                    out.stream().filter(i -> i.get("id") == null || !held.contains(i.get("id"))).forEach(c.get().items()::add);
                    conversations.save(c.get());
                }
            }
            if (keep) {
                store.save(respId, new ResponseStore.Entry(resp, inputs, transcript(chatBody, answer)));
            }
        };
        if (emulateImage && programs != null && ProgramBridge.hasTool(body)) {
            if (hasMcp(body) || hasFileSearch(body)) {
                throw new OpenAiController.OpenAiBadRequest("'programmatic_tool_calling' is not supported with 'mcp' or 'file_search'",
                        "tools", "unsupported_parameter");
            }
            if (Boolean.TRUE.equals(body.get("background"))) {
                return backgroundTool(body, inputs, respId, () -> programRun(body, chatBody, history, headers, respId,
                        backgroundSaver(respId, saver), inputs));
            }
            Mono<ResponseEntity<Object>> run = Mono.fromCallable(() -> programRun(body, chatBody, history, headers, respId, saver, inputs))
                    .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
            if (!stream) {
                return run;
            }
            return run.map(entity -> {
                @SuppressWarnings("unchecked")
                Map<String, Object> resp = (Map<String, Object>) entity.getBody();
                return ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM)
                        .<Object>body(OpenAiController.withObfuscation(replay(resp), body));
            });
        }
        if (emulateImage && hasServerToolSearch(body)) {
            if (emulatedSearch || hasMcp(body) || hasFileSearch(body) || hasImageGeneration(body)
                    || (emulateCode && hasContainerTool(body))) {
                throw new OpenAiController.OpenAiBadRequest("an emulated 'tool_search' is not supported with 'mcp', 'file_search',"
                        + " 'web_search', 'image_generation' or 'code_interpreter'", "tools", "unsupported_parameter");
            }
            if (Boolean.TRUE.equals(body.get("background"))) {
                return backgroundTool(body, inputs, respId, () -> toolSearchRun(body, chatBody, headers, respId,
                        backgroundSaver(respId, saver)));
            }
            Mono<ResponseEntity<Object>> run = Mono.fromCallable(() -> toolSearchRun(body, chatBody, headers, respId, saver))
                    .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
            if (!stream) {
                return run;
            }
            return run.map(entity -> {
                Map<String, Object> resp = (Map<String, Object>) entity.getBody();
                return ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM)
                        .<Object>body(OpenAiController.withObfuscation(replay(resp), body));
            });
        }
        if (emulatedSearch) {
            if (hasMcp(body) || hasFileSearch(body) || (emulateImage && hasImageGeneration(body))
                    || (emulateCode && hasContainerTool(body))) {
                throw new OpenAiController.OpenAiBadRequest(
                        "an emulated 'web_search' is not supported with 'mcp', 'file_search', 'image_generation' or 'code_interpreter'",
                        "tools", "unsupported_parameter");
            }
            Map<String, Object> wsBody = webSearchChatBody(chatBody);
            LlmChatRequest wsReq = OpenAiController.toChatRequest(wsBody, headers);
            if (Boolean.TRUE.equals(body.get("background"))) {
                return backgroundTool(body, inputs, respId, () -> webSearchRun(body, wsBody, wsReq, headers, respId,
                        backgroundSaver(respId, saver)));
            }
            if (stream) {
                return Mono.just(ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM).<Object>body(
                        OpenAiController.withObfuscation(webSearchStream(body, wsBody, wsReq, headers, respId, saver), body)));
            }
            return Mono.fromCallable(() -> webSearchRun(body, wsBody, wsReq, headers, respId, saver))
                    .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
        }
        if (hasMcp(body)) {
            if (hasFileSearch(body)) {
                throw new OpenAiController.OpenAiBadRequest("'mcp' tools are not supported with 'file_search'",
                        "tools", "unsupported_parameter");
            }
            if (mcp == null) {
                throw new OpenAiController.OpenAiBadRequest("'mcp' tools need llmate.mcp.servers", "tools", "unsupported_parameter");
            }
            if (Boolean.TRUE.equals(body.get("background"))) {
                return backgroundTool(body, inputs, respId, () -> mcpLoop(body, chatBody, headers, respId,
                        backgroundSaver(respId, saver), List.of()));
            }
            if (stream) {
                return Mono.fromCallable(() -> mcpSetup(body, chatBody))
                        .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic())
                        .map(setup -> ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM).<Object>body(
                                OpenAiController.withObfuscation(mcpStream(setup, body, chatBody, headers, respId, saver, decisions), body)));
            }
            return Mono.fromCallable(() -> mcpLoop(body, chatBody, headers, respId, saver, decisions))
                    .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
        }
        if (emulateCode && hasContainerTool(body)) {
            if (hasMcp(body) || hasFileSearch(body) || hasImageGeneration(body)) {
                throw new OpenAiController.OpenAiBadRequest(
                        "an emulated 'code_interpreter' or hosted 'shell' is not supported with 'mcp', 'file_search' or 'image_generation'",
                        "tools", "unsupported_parameter");
            }
            String owner = com.llmate.codeinterpreter.CodeInterpreterService.ownerOf(headers);
            String[] ci = codeInterpreterContainer(body, owner);
            String reuse = ci[0];
            String memory = ci[1];
            List<OpenAiFileFetcher.Fetched> uploads = codeInterpreterFiles(body, owner);
            if (Boolean.TRUE.equals(body.get("background"))) {
                return backgroundTool(body, inputs, respId, () -> codeInterpreterRun(body, chatBody, headers, respId, owner, reuse,
                        memory, uploads, backgroundSaver(respId, saver)));
            }
            if (stream) {
                return Mono.fromCallable(() -> codeInterpreterRun(body, chatBody, headers, respId, owner, reuse, memory, uploads, saver))
                        .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic())
                        .map(entity -> {
                            @SuppressWarnings("unchecked")
                            Map<String, Object> resp = (Map<String, Object>) entity.getBody();
                            return ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM)
                                    .<Object>body(OpenAiController.withObfuscation(replay(resp), body));
                        });
            }
            return Mono.fromCallable(() -> codeInterpreterRun(body, chatBody, headers, respId, owner, reuse, memory, uploads, saver))
                    .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
        }
        if (emulateImage && hasImageGeneration(body)) {
            if (Boolean.TRUE.equals(body.get("background"))) {
                return backgroundTool(body, inputs, respId, () -> imageGeneration(body, chatBody, req, headers, respId,
                        backgroundSaver(respId, saver)));
            }
            if (stream) {
                return Mono.fromCallable(() -> imageGeneration(body, chatBody, req, headers, respId, saver))
                        .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic())
                        .map(entity -> {
                            @SuppressWarnings("unchecked")
                            Map<String, Object> resp = (Map<String, Object>) entity.getBody();
                            return ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM)
                                    .<Object>body(OpenAiController.withObfuscation(replay(resp), body));
                        });
            }
            return Mono.fromCallable(() -> imageGeneration(body, chatBody, req, headers, respId, saver))
                    .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
        }
        if (hasFileSearch(body)) {
            if (rag == null) {
                throw new OpenAiController.OpenAiBadRequest("'file_search' needs the RAG service (llmate.rag.enabled=true)",
                        "tools", "unsupported_parameter");
            }
            if (Boolean.TRUE.equals(body.get("background"))) {
                return backgroundTool(body, inputs, respId, () -> fileSearch(body, chatBody, req, headers, respId,
                        backgroundSaver(respId, saver)));
            }
            if (stream) {
                return Mono.just(ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM).<Object>body(
                        OpenAiController.withObfuscation(fileSearchStream(body, chatBody, req, headers, respId, saver), body)));
            }
            return Mono.fromCallable(() -> fileSearch(body, chatBody, req, headers, respId, saver))
                    .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
        }
        if (Boolean.TRUE.equals(body.get("background"))) {
            long now = System.currentTimeMillis() / 1000;
            Map<String, Object> queued = response(body, respId, null, now, "queued", null, List.of(), null);
            queued.put("background", true);
            store.save(respId, new ResponseStore.Entry(queued, inputs, List.of()));
            if (liveEvents) {
                running.put(respId, liveBackground(body, respId, req, truncate, saver, inputs, now));
                return Mono.just(ResponseEntity.ok().contentType(MediaType.APPLICATION_JSON).<Object>body(queued));
            }
            running.put(respId, Mono.fromCallable(() -> chatFitting(req, truncate))
                    .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic())
                    .doFinally(sig -> running.remove(respId))
                    .subscribe(r -> finishBackground(body, respId, r, saver, now),
                            err -> failBackground(body, respId, err, inputs, now)));
            return Mono.just(ResponseEntity.ok().contentType(MediaType.APPLICATION_JSON).<Object>body(queued));
        }
        if (!stream) {
            return Mono.fromCallable(() -> {
                // the input is moderated before the model runs: block mode refuses a flagged input without a call
                Map<String, Object> inputMod = moderation == null ? null : moderationSide(moderation, "input", inputModeration(moderation, req));
                LlmChatResponse r = chatFitting(req, truncate);
                boolean cut = r.getChoices() != null && !r.getChoices().isEmpty() && r.getChoices().get(0).getFinishReason() != null
                        && Set.of("length", "max_tokens").contains(r.getChoices().get(0).getFinishReason().toLowerCase(Locale.ROOT));
                List<Map<String, Object>> output = new ArrayList<>(webSearchItems(body, r));
                output.addAll(outputOf(r, customToolNames(body)));
                Map<String, Object> resp = response(body, respId, r.getModel(), seconds(r),
                        cut ? "incomplete" : "completed", cut ? "max_output_tokens" : null, output, r.getUsage());
                if (moderation != null) {
                    Map<String, Object> outMod = moderationSide(moderation, "output", textModeration(moderation, outputText(output)));
                    var both = new LinkedHashMap<String, Object>();
                    both.put("input", inputMod);
                    both.put("output", outMod);
                    resp.put("moderation", both);
                }
                saver.save(resp, answerOf(output));
                return OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, r.getServedBy())
                        .contentType(MediaType.APPLICATION_JSON).<Object>body(resp);
            }).subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
        }
        return planFitting(req, truncate).map(plan ->OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, plan.primary())
                .contentType(MediaType.TEXT_EVENT_STREAM)
                .header("x-llmate-primary", plan.primary())
                .<Object>body(OpenAiController.withObfuscation(webSearchSse(plan.flux(), body, req.getModel(), respId, saver), body)));
    }

    /**
     * One side of the response's {@code moderation} ({@code input} or {@code output}): the {@code moderation_result} of
     * {@code q}, or the moderation error body; null when there is nothing to moderate ({@code q} null). In {@code block}
     * mode a flagged side is refused (400 {@code moderation_blocked}).
     */
    private Map<String, Object> moderationSide(Map<String, Object> param, String side, LlmModerationRequest q) {
        if (q == null) {
            return null;
        }
        String model = (String) param.get("model");
        Map<String, Object> answer = OpenAiController.moderationResults(model, List.of(q),
                x -> gateway.moderateWithMeta(x).value());
        if ("error".equals(answer.get("type"))) {
            return answer;
        }
        @SuppressWarnings("unchecked")
        Map<String, Object> result = (Map<String, Object>) ((List<?>) answer.get("results")).get(0);
        if (Boolean.TRUE.equals(result.get("flagged")) && "block".equals(policyMode(param, side))) {
            throw new OpenAiController.OpenAiBadRequest("the " + side + " was flagged by moderation", "moderation",
                    "moderation_blocked");
        }
        return result;
    }

    /** The policy mode of a side ({@code score} or {@code block}); {@code score} when the policy does not name it. */
    private static String policyMode(Map<String, Object> param, String side) {
        if (param.get("policy") instanceof Map<?, ?> p && p.get(side) instanceof Map<?, ?> s && s.get("mode") instanceof String m) {
            return m;
        }
        return "score";
    }

    /** A text moderation request, or null for blank text (nothing to moderate). */
    private static LlmModerationRequest textModeration(Map<String, Object> param, String text) {
        return text.isBlank() ? null : new LlmModerationRequest(null, (String) param.get("model"), text);
    }

    /**
     * The input side's moderation request (LLMate_work-n9f.1): with a multimodal moderation model and input images, one
     * request with the messages' text and every {@code input_image} as {@code image_url} parts, as on chat; otherwise the
     * text alone. Null when there is neither text nor a moderated image.
     */
    static LlmModerationRequest inputModeration(Map<String, Object> param, LlmChatRequest req) {
        String model = (String) param.get("model");
        String text = inputText(req);
        if (OpenAiController.acceptsImages(model)) {
            List<Map<String, Object>> images = new ArrayList<>();
            for (LlmMessage m : req.getMessages()) {
                if (m.hasImages()) {
                    images.addAll(OpenAiController.moderationParts(m, false));
                }
            }
            if (!images.isEmpty()) {
                List<Map<String, Object>> parts = new ArrayList<>();
                if (!text.isBlank()) {
                    parts.add(Map.of("type", "text", "text", text));
                }
                parts.addAll(images);
                return new LlmModerationRequest(null, model, null, parts);
            }
        }
        return textModeration(param, text);
    }

    /** The text of the request's messages, for the input side of the moderation. */
    private static String inputText(LlmChatRequest req) {
        StringBuilder sb = new StringBuilder();
        for (LlmMessage m : req.getMessages()) {
            if (m.getContent() != null && !m.getContent().isBlank()) {
                sb.append(m.getContent()).append('\n');
            }
        }
        return sb.toString();
    }

    /** The text of the output's message parts ({@code output_text}), for the output side of the moderation. */
    private static String outputText(List<Map<String, Object>> output) {
        StringBuilder sb = new StringBuilder();
        for (Map<String, Object> item : output) {
            if ("message".equals(item.get("type")) && item.get("content") instanceof List<?> parts) {
                for (Object part : parts) {
                    if (part instanceof Map<?, ?> m && "output_text".equals(m.get("type")) && m.get("text") instanceof String t) {
                        sb.append(t);
                    }
                }
            }
        }
        return sb.toString();
    }

    /**
     * Emulated {@code file_search} (LiteLLM {@code emulated_handler}): call 1 with a function tool, run the RAG search for
     * each call, call 2 without tools; output = {@code file_search_call} + message with {@code file_citation} annotations.
     * All {@code vector_store_ids} map to the one RAG store.
     */
    private ResponseEntity<Object> fileSearch(Map<String, Object> body, Map<String, Object> chatBody, LlmChatRequest req,
            Map<String, String> headers, String respId, Saver saver) {
        LlmChatResponse first = gateway.chat(req);
        List<LlmToolCall> fsCalls = fileSearchCalls(first, body);
        LlmChatResponse last = first;
        List<String> queries = new ArrayList<>();
        List<com.llmate.rag.LlmRagService.Hit> hits = new ArrayList<>();
        if (fsCalls.isEmpty()) {
            queries.addAll(fallbackQueries(body));
        } else {
            FsSearch search = searchAll(fsCalls, chatBody, fallbackQuery(body));
            queries.addAll(search.queries());
            hits.addAll(search.hits());
            last = gateway.chat(OpenAiController.toChatRequest(answerRequest(chatBody, search.messages()), headers));
        }
        String text = answerText(last);
        Map<String, Object> fs = fileSearchItem(newId("fs_"), queries, hits, withResults(body));
        Map<String, Object> msg = messageItem(newId("msg_"), text, "completed");
        ((Map<String, Object>) ((List<Object>) msg.get("content")).get(0)).put("annotations", fileCitations(hits, text.length()));
        List<Map<String, Object>> output = List.of(fs, msg);
        Map<String, Object> resp = response(body, respId, last.getModel(), seconds(last), "completed", null, output, last.getUsage());
        saver.save(resp, answerOf(output));
        return OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, last.getServedBy())
                .contentType(MediaType.APPLICATION_JSON).<Object>body(resp);
    }

    static final String WEB_SEARCH_FN = "llmate_web_search";

    /** Function tool standing in for {@code web_search} when LLMate runs the search itself. */
    private static final Map<String, Object> WEB_SEARCH_TOOL = Map.of("type", "function", "function", Map.of(
            "name", WEB_SEARCH_FN,
            "description", "Search the web for current information. Use this whenever the answer may depend on recent events or"
                    + " facts you do not know. Call it with a focused search query.",
            "parameters", Map.of("type", "object",
                    "properties", Map.of("query", Map.of("type", "string", "description", "The search query.")),
                    "required", List.of("query"))));

    /** The chat body with the emulated search as a function tool instead of the native {@code web_search_options}. */
    @SuppressWarnings("unchecked")
    private static Map<String, Object> webSearchChatBody(Map<String, Object> chatBody) {
        Map<String, Object> c = new LinkedHashMap<>(chatBody);
        c.remove("web_search_options");
        List<Object> tools = new ArrayList<>(c.get("tools") instanceof List<?> l ? (List<Object>) l : List.of());
        tools.add(WEB_SEARCH_TOOL);
        c.put("tools", tools);
        if (c.get("tool_choice") instanceof Map<?, ?> m && ResponsesForwarder.isWebSearch(m.get("type"))) {
            c.put("tool_choice", Map.of("type", "function", "function", Map.of("name", WEB_SEARCH_FN)));
        }
        return c;
    }

    /** The searches of a web_search: queries run, results found, and the messages of the answer request. */
    private record WsSearch(List<String> queries, List<com.llmate.websearch.WebSearchService.Result> results,
            List<Map<String, Object>> messages) {
    }

    /** The {@code web_search} tool of the request, for its filters, user_location and search_context_size. */
    @SuppressWarnings("unchecked")
    private static Map<String, Object> webSearchTool(Map<String, Object> body) {
        return (Map<String, Object>) ((List<?>) body.get("tools")).stream()
                .filter(t -> t instanceof Map<?, ?> m && ResponsesForwarder.isWebSearch(m.get("type")))
                .findFirst().orElseThrow();
    }

    /** Each call's query runs on the search backend; its results go back as the call's output. */
    @SuppressWarnings("unchecked")
    private WsSearch webSearchAll(List<LlmToolCall> calls, Map<String, Object> wsBody, Map<String, Object> body) {
        Map<String, Object> tool = webSearchTool(body);
        List<String> domains = tool.get("filters") instanceof Map<?, ?> f && f.get("allowed_domains") instanceof List<?> d
                ? d.stream().map(String::valueOf).toList() : List.of();
        String country = tool.get("user_location") instanceof Map<?, ?> u && u.get("country") != null ? String.valueOf(u.get("country")) : null;
        String size = tool.get("search_context_size") instanceof String z ? z : null;
        List<String> queries = new ArrayList<>();
        List<com.llmate.websearch.WebSearchService.Result> results = new ArrayList<>();
        List<Map<String, Object>> messages = new ArrayList<>((List<Map<String, Object>>) wsBody.get("messages"));
        for (LlmToolCall c : calls) {
            String q = "";
            try {
                Object v = MAPPER.readValue(c.arguments() == null ? "{}" : c.arguments(), Map.class).get("query");
                q = v == null ? "" : String.valueOf(v);
            } catch (Exception e) {
                // malformed arguments: the input text is the query
            }
            if (q.isBlank()) {
                q = fallbackQuery(body);
            }
            List<com.llmate.websearch.WebSearchService.Result> hits = webSearch.search(q, domains, country, size);
            queries.add(q);
            results.addAll(hits);
            Map<String, Object> call = new LinkedHashMap<>();
            call.put("type", "function_call");
            call.put("call_id", c.id());
            call.put("name", c.name());
            call.put("arguments", c.arguments());
            addItem(messages, call);
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("type", "function_call_output");
            out.put("call_id", c.id());
            out.put("output", webSearchOutput(hits));
            addItem(messages, out);
        }
        return new WsSearch(queries, results, messages);
    }

    private static String webSearchOutput(List<com.llmate.websearch.WebSearchService.Result> hits) {
        if (hits.isEmpty()) {
            return "No results found.";
        }
        StringBuilder sb = new StringBuilder();
        int i = 1;
        for (var h : hits) {
            if (i > 1) {
                sb.append("\n\n");
            }
            sb.append("[Result ").append(i++).append("] ").append(h.title()).append("\n").append(h.url()).append("\n")
                    .append(h.snippet());
        }
        return sb.toString();
    }

    /** The {@code web_search_call} item of an emulated search: its queries, and the sources only when {@code include} asks. */
    private static Map<String, Object> webSearchCallItem(String id, String status, List<String> queries,
            List<com.llmate.websearch.WebSearchService.Result> results, boolean withSources) {
        Map<String, Object> action = new LinkedHashMap<>();
        action.put("type", "search");
        if (!queries.isEmpty()) {
            action.put("query", queries.get(0));
            action.put("queries", queries);
        }
        if (withSources) {
            Set<String> seen = new java.util.HashSet<>();
            List<Map<String, Object>> sources = new ArrayList<>();
            for (var r : results) {
                if (seen.add(r.url())) {
                    sources.add(Map.of("type", "url", "url", r.url()));
                }
            }
            action.put("sources", sources);
        }
        Map<String, Object> item = new LinkedHashMap<>();
        item.put("id", id);
        item.put("type", "web_search_call");
        item.put("status", status);
        item.put("action", action);
        return item;
    }

    private static boolean withSources(Map<String, Object> body) {
        return body.get("include") instanceof List<?> inc && inc.contains("web_search_call.action.sources");
    }

    /** One {@code url_citation} per distinct URL of the results (the span is set where the text is known). */
    private static List<Map<String, Object>> urlCitations(List<com.llmate.websearch.WebSearchService.Result> results) {
        List<Map<String, Object>> out = new ArrayList<>();
        Set<String> seen = new java.util.HashSet<>();
        for (var r : results) {
            if (seen.add(r.url())) {
                Map<String, Object> a = new LinkedHashMap<>();
                a.put("type", "url_citation");
                a.put("url", r.url());
                a.put("title", r.title() == null ? "" : r.title());
                out.add(a);
            }
        }
        return out;
    }

    /**
     * Emulated {@code web_search} for any model: call 1 with a function tool, each call runs on the search backend, call 2
     * without tools answers from the results. Output = {@code web_search_call} + message with {@code url_citation} annotations;
     * with no search call the answer is the first round's message alone.
     */
    @SuppressWarnings("unchecked")
    private ResponseEntity<Object> webSearchRun(Map<String, Object> body, Map<String, Object> wsBody, LlmChatRequest req,
            Map<String, String> headers, String respId, Saver saver) {
        LlmChatResponse first = gateway.chat(req);
        List<LlmToolCall> calls = namedCalls(first, WEB_SEARCH_FN, body);
        List<Map<String, Object>> output = new ArrayList<>();
        LlmChatResponse last = first;
        List<com.llmate.websearch.WebSearchService.Result> results = List.of();
        if (calls.isEmpty()) {
            output.addAll(outputOf(first, customToolNames(body)));
        } else {
            WsSearch search = webSearchAll(calls, wsBody, body);
            results = search.results();
            last = gateway.chat(OpenAiController.toChatRequest(answerRequest(wsBody, search.messages()), headers));
            String text = answerText(last);
            Map<String, Object> msg = messageItem(newId("msg_"), text, "completed");
            List<Map<String, Object>> cites = new ArrayList<>();
            for (Map<String, Object> c : urlCitations(results)) {
                Map<String, Object> a = new LinkedHashMap<>(c);
                a.put("start_index", 0);
                a.put("end_index", text.length());
                cites.add(a);
            }
            ((Map<String, Object>) ((List<Object>) msg.get("content")).get(0)).put("annotations", cites);
            output.add(webSearchCallItem(newId("ws_"), "completed", search.queries(), results, withSources(body)));
            output.add(msg);
        }
        Map<String, Object> resp = response(body, respId, last.getModel(), seconds(last), "completed", null, output, last.getUsage());
        saver.save(resp, answerOf(output));
        return OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, last.getServedBy())
                .contentType(MediaType.APPLICATION_JSON).<Object>body(resp);
    }

    /** {@code stream} with an emulated web_search: the search events, then the answer streams as the model sends it. */
    private Flux<ServerSentEvent<String>> webSearchStream(Map<String, Object> body, Map<String, Object> wsBody, LlmChatRequest req,
            Map<String, String> headers, String respId, Saver saver) {
        return Flux.create(sink -> reactor.core.scheduler.Schedulers.boundedElastic().schedule(() -> {
            int[] seq = {0};
            try {
                streamWebSearch(sink, seq, body, wsBody, req, headers, respId, saver);
            } catch (Exception e) {
                LlmErrorCode code = e instanceof LlmException le ? le.getErrorCode() : LlmErrorCode.LLM_INTERNAL_ERROR;
                sink.next(ev(seq, "error", fields("code", OpenAiErrors.codeOf(code), "message", String.valueOf(e.getMessage()),
                        "param", null)));
            } finally {
                sink.complete();
            }
        }), reactor.core.publisher.FluxSink.OverflowStrategy.BUFFER);
    }

    private void streamWebSearch(reactor.core.publisher.FluxSink<ServerSentEvent<String>> sink, int[] seq, Map<String, Object> body,
            Map<String, Object> wsBody, LlmChatRequest req, Map<String, String> headers, String respId, Saver saver) {
        String requested = String.valueOf(body.get("model"));
        long created = System.currentTimeMillis() / 1000;
        Map<String, Object> started = response(body, respId, requested, created, "in_progress", null, List.of(), null);
        sink.next(ev(seq, "response.created", Map.of("response", started)));
        sink.next(ev(seq, "response.in_progress", Map.of("response", started)));
        LlmChatResponse first = gateway.chat(req);
        List<LlmToolCall> calls = namedCalls(first, WEB_SEARCH_FN, body);
        if (calls.isEmpty()) {
            // no search ran (no call, or max_tool_calls 0): the first round's text is the answer
            Map<String, Object> msg = messageItem(newId("msg_"), answerText(first), "completed");
            List<ServerSentEvent<String>> items = new ArrayList<>();
            itemEvents(items, seq, msg, 0);
            items.forEach(sink::next);
            List<Map<String, Object>> output = List.of(msg);
            Map<String, Object> resp = response(body, respId, first.getModel(), seconds(first), "completed", null, output,
                    first.getUsage());
            saver.save(resp, answerOf(output));
            sink.next(ev(seq, "response.completed", Map.of("response", resp)));
            return;
        }
        String wsId = newId("ws_");
        Map<String, Object> pending = webSearchCallItem(wsId, "in_progress", List.of(), List.of(), false);
        sink.next(ev(seq, "response.output_item.added", fields("output_index", 0, "item", pending)));
        sink.next(ev(seq, "response.web_search_call.in_progress", fields("item_id", wsId, "output_index", 0)));
        sink.next(ev(seq, "response.web_search_call.searching", fields("item_id", wsId, "output_index", 0)));
        WsSearch search = webSearchAll(calls, wsBody, body);
        Map<String, Object> ws = webSearchCallItem(wsId, "completed", search.queries(), search.results(), withSources(body));
        sink.next(ev(seq, "response.web_search_call.completed", fields("item_id", wsId, "output_index", 0)));
        sink.next(ev(seq, "response.output_item.done", fields("output_index", 0, "item", ws)));
        Flux<LlmStreamChunk> chunks = gateway.chatStreamPlan(
                OpenAiController.toChatRequest(answerRequest(wsBody, search.messages()), headers)).flux();
        for (ServerSentEvent<String> e : sse(chunks, body, requested, respId, saver, seq, 1, List.of(ws), false,
                urlCitations(search.results())).toIterable()) {
            sink.next(e);
        }
    }

    static final String CODE_INTERPRETER = "code_interpreter";
    static final String CODE_INTERPRETER_FN = "llmate_python";

    /** The runner of the emulated {@code programmatic_tool_calling} ({@code llmate.programmatic-tool-calling.enabled}); null when off. */
    private com.llmate.programs.ProgramService programs;

    @org.springframework.beans.factory.annotation.Autowired(required = false)
    public void setPrograms(com.llmate.programs.ProgramService programs) {
        this.programs = programs;
    }

    /** The sandbox of the emulated {@code code_interpreter} ({@code llmate.code-interpreter.enabled}); null when off. */
    private com.llmate.codeinterpreter.CodeInterpreterService codeInterpreter;

    @org.springframework.beans.factory.annotation.Autowired(required = false)
    public void setCodeInterpreter(com.llmate.codeinterpreter.CodeInterpreterService codeInterpreter) {
        this.codeInterpreter = codeInterpreter;
    }

    /** Reads the {@code file_ids} of an emulated {@code code_interpreter} (from {@code /v1/files}); null when off. */
    private OpenAiFileFetcher fileFetcher;

    @org.springframework.beans.factory.annotation.Autowired(required = false)
    public void setFileFetcher(OpenAiFileFetcher fileFetcher) {
        this.fileFetcher = fileFetcher;
    }

    /** A {@code shell} tool run in a container ({@code container_auto} or {@code container_reference}), not by the client. */
    static boolean hostedShell(Object tool) {
        return tool instanceof Map<?, ?> t && "shell".equals(t.get("type")) && t.get("environment") instanceof Map<?, ?> e
                && ("container_auto".equals(e.get("type")) || "container_reference".equals(e.get("type")));
    }

    static boolean hasHostedShell(Map<String, Object> body) {
        return body.get("tools") instanceof List<?> l && l.stream().anyMatch(OpenAiResponsesController::hostedShell);
    }

    /** The request has a tool that runs in a sandbox container: {@code code_interpreter} or a hosted {@code shell}. */
    static boolean hasContainerTool(Map<String, Object> body) {
        return hasCodeInterpreter(body) || hasHostedShell(body);
    }

    /** True for a server-run {@code shell_call} item (container environment): its output item answers it. */
    private static boolean serverShellCall(Map<String, Object> item) {
        return "shell_call".equals(item.get("type")) && item.get("environment") instanceof Map<?, ?> e
                && "container_reference".equals(e.get("type"));
    }

    /** Function tool standing in for a hosted {@code shell}: the commands run in the sandbox container. */
    private static final Map<String, Object> HOSTED_SHELL_TOOL = Map.of("type", "function", "function", Map.of(
            "name", "shell",
            "description", "Run shell commands (sh) in a sandbox container with no network access. Each command runs separately"
                    + " in /mnt/data (the working directory and environment are not kept between commands; files in /mnt/data are,"
                    + " and are shared with the Python tool). Returns stdout, stderr and the exit code of each command.",
            "parameters", Map.of("type", "object",
                    "properties", Map.of(
                            "commands", Map.of("type", "array", "items", Map.of("type", "string"), "description", "Shell commands to run"),
                            "timeout_ms", Map.of("type", "integer", "description", "Optional timeout per command in milliseconds"),
                            "max_output_length", Map.of("type", "integer", "description",
                                    "Optional maximum characters of output per stream and command")),
                    "required", List.of("commands"))));

    static boolean hasCodeInterpreter(Map<String, Object> body) {
        return body.get("tools") instanceof List<?> l && l.stream().anyMatch(t -> t instanceof Map<?, ?> m && CODE_INTERPRETER.equals(m.get("type")));
    }

    /** Function tool standing in for {@code code_interpreter}: the model writes Python, LLMate runs it in the sandbox. */
    private static final Map<String, Object> CODE_INTERPRETER_TOOL = Map.of("type", "function", "function", Map.of(
            "name", CODE_INTERPRETER_FN,
            "description", "Run Python code in a stateful sandbox (variables and files in /mnt/data persist between calls in"
                    + " the same container). There is no network access. Print results to see them; matplotlib figures are shown to"
                    + " the user. Use it for calculations, data analysis and charts. Save files meant for the user in /mnt/data and name"
                    + " their path in the answer.",
            "parameters", Map.of("type", "object",
                    "properties", Map.of("code", Map.of("type", "string", "description", "The Python code to run.")),
                    "required", List.of("code"))));

    /**
     * What the request says about the container: a container id to reuse (String), an auto container spec (Map with type
     * {@code auto}), or null. The {@code code_interpreter} tool's {@code container} wins; a hosted {@code shell}'s
     * {@code environment} ({@code container_reference} / {@code container_auto}) is read the same way.
     */
    private static Object containerSpec(Map<String, Object> body) {
        List<?> tools = (List<?>) body.get("tools");
        for (Object t : tools) {
            if (t instanceof Map<?, ?> m && CODE_INTERPRETER.equals(m.get("type"))) {
                return m.get("container");
            }
        }
        for (Object t : tools) {
            if (hostedShell(t)) {
                Map<?, ?> env = (Map<?, ?>) ((Map<?, ?>) t).get("environment");
                if ("container_reference".equals(env.get("type"))) {
                    return env.get("container_id") instanceof String id && !id.isBlank() ? id : null;
                }
                Map<String, Object> auto = new LinkedHashMap<>();
                env.forEach((k, v) -> auto.put(String.valueOf(k), v));
                auto.put("type", "auto");
                return auto;
            }
        }
        return null;
    }

    /**
     * The container of the {@code code_interpreter} tool: {reused id or null, memory limit or null}. A container id must be a
     * live container of the same owner (404 otherwise). Refuses what the sandbox does not offer: a network allowlist
     * (the sandbox has no egress), or more memory than {@code max-memory}.
     */
    private String[] codeInterpreterContainer(Map<String, Object> body, String owner) {
        Object container = containerSpec(body);
        if (container instanceof String id) {
            try {
                codeInterpreter.reuse(owner, id);
            } catch (com.llmate.codeinterpreter.CodeInterpreterService.ContainerNotFoundException e) {
                throw new OpenAiController.OpenAiNotFound(e.getMessage(), "tools");
            }
            return new String[] {id, codeInterpreter.memoryOf(id)};
        }
        if (!(container instanceof Map<?, ?> c)) {
            return new String[] {null, null};
        }
        if (c.get("type") != null && !"auto".equals(c.get("type"))) {
            throw new OpenAiController.OpenAiBadRequest("code_interpreter container type must be 'auto'", "tools", "invalid_value");
        }
        if (c.get("network_policy") instanceof Map<?, ?> np && !"disabled".equals(np.get("type"))) {
            throw new OpenAiController.OpenAiBadRequest("an emulated 'code_interpreter' has no network access; only"
                    + " network_policy 'disabled' is supported", "tools", "unsupported_parameter");
        }
        if (c.get("skills") instanceof List<?> sk && !sk.isEmpty()) {
            throw new OpenAiController.OpenAiBadRequest("container 'skills' are not supported", "tools", "unsupported_parameter");
        }
        String memory = c.get("memory_limit") instanceof String ml ? ml : null;
        if (!codeInterpreter.allowsMemory(memory)) {
            throw new OpenAiController.OpenAiBadRequest("code_interpreter memory_limit must be one of "
                    + com.llmate.codeinterpreter.CodeInterpreterService.MEMORY_LIMITS + ", at most "
                    + codeInterpreter.config().getMaxMemory() + " on this gateway", "tools", "invalid_value");
        }
        return new String[] {null, memory};
    }

    /**
     * The files ({@code container.file_ids}) to copy into the {@code code_interpreter} container, read before anything
     * runs: an unknown file is a 404, and with no way to read files (no openai-passthrough deployment) a 400.
     */
    private List<OpenAiFileFetcher.Fetched> codeInterpreterFiles(Map<String, Object> body, String owner) {
        if (!(containerSpec(body) instanceof Map<?, ?> c) || !(c.get("file_ids") instanceof List<?> ids) || ids.isEmpty()) {
            return List.of();
        }
        if (fileFetcher == null) {
            throw new OpenAiController.OpenAiBadRequest("an emulated 'code_interpreter' cannot read 'file_ids' here", "tools",
                    "unsupported_parameter");
        }
        List<OpenAiFileFetcher.Fetched> out = new ArrayList<>();
        for (Object id : ids) {
            out.add(fileFetcher.fetch(owner, String.valueOf(id), codeInterpreter.config().getMaxFileBytes(), "tools"));
        }
        return out;
    }

    /** The chat request with the {@code llmate_python} tool telling the model which files the container holds. */
    @SuppressWarnings("unchecked")
    private static Map<String, Object> withContainerFiles(Map<String, Object> chatBody,
            java.util.Collection<com.llmate.codeinterpreter.CodeInterpreterService.ContainerFile> files) {
        if (files.isEmpty() || !(chatBody.get("tools") instanceof List<?> tools)) {
            return chatBody;
        }
        StringBuilder note = new StringBuilder(" Files in the container:");
        files.stream().limit(50).forEach(f -> note.append(' ').append(f.path()).append(" (").append(f.bytes()).append(" bytes)"));
        if (files.size() > 50) {
            note.append(" and ").append(files.size() - 50).append(" more");
        }
        List<Object> out = new ArrayList<>();
        for (Object t : tools) {
            if (t == CODE_INTERPRETER_TOOL || t == HOSTED_SHELL_TOOL) {
                Map<String, Object> fn = new LinkedHashMap<>((Map<String, Object>) ((Map<String, Object>) t).get("function"));
                fn.put("description", fn.get("description") + note.toString() + ".");
                out.add(Map.of("type", "function", "function", fn));
            } else {
                out.add(t);
            }
        }
        Map<String, Object> copy = new LinkedHashMap<>(chatBody);
        copy.put("tools", out);
        return copy;
    }

    /**
     * {@code container_file_citation} annotations of the answer for the files the code wrote in this response, where
     * the answer names them ({@code sandbox:/mnt/data/x}, the path, or the file name), on the first output_text.
     */
    @SuppressWarnings("unchecked")
    private void citeContainerFiles(List<Map<String, Object>> output,
            Map<String, com.llmate.codeinterpreter.CodeInterpreterService.ContainerFile> written) {
        if (written.isEmpty()) {
            return;
        }
        for (Map<String, Object> item : output) {
            if (!"message".equals(item.get("type")) || !(item.get("content") instanceof List<?> content) || content.isEmpty()
                    || !(content.get(0) instanceof Map<?, ?> part) || !"output_text".equals(part.get("type"))
                    || !(part.get("text") instanceof String text)) {
                continue;
            }
            List<Map<String, Object>> annotations = part.get("annotations") instanceof List<?> l
                    ? new ArrayList<>((List<Map<String, Object>>) l) : new ArrayList<>();
            for (var f : written.values()) {
                int start = -1;
                int len = 0;
                for (String mention : List.of("sandbox:" + f.path(), f.path(), f.filename())) {
                    start = text.indexOf(mention);
                    if (start >= 0) {
                        len = mention.length();
                        break;
                    }
                }
                if (start < 0) {
                    continue;
                }
                Map<String, Object> a = new LinkedHashMap<>();
                a.put("type", "container_file_citation");
                a.put("container_id", f.containerId());
                a.put("file_id", f.id());
                a.put("filename", f.filename());
                a.put("start_index", start);
                a.put("end_index", start + len);
                annotations.add(a);
            }
            annotations.sort(java.util.Comparator.comparingInt(a -> a.get("start_index") instanceof Number n ? n.intValue() : 0));
            ((Map<String, Object>) part).put("annotations", annotations);
            return;
        }
    }

    /**
     * Emulated {@code code_interpreter} for models no wire deployment serves: the model gets the {@code llmate_python}
     * function, each call runs in one sandbox container (the reused one, else created at the first call; it outlives the
     * response until it expires, and its price is recorded as spend of the answering deployment), its logs and
     * images go back to the model, and the rounds repeat until the model answers, {@code max_tool_calls} executions were
     * made or {@code max-rounds} is reached (the answer is then asked for without the tool). Output = one
     * {@code code_interpreter_call} item per execution ({@code outputs} only with include
     * {@code code_interpreter_call.outputs}) + the message. Calls for the client's own tools in the same turn end the loop
     * and are returned as {@code function_call} items.
     */
    @SuppressWarnings("unchecked")
    private ResponseEntity<Object> codeInterpreterRun(Map<String, Object> body, Map<String, Object> chatBody,
            Map<String, String> headers, String respId, String owner, String reuse, String memory,
            List<OpenAiFileFetcher.Fetched> uploads, Saver saver) {
        Integer cap = maxToolCalls(body);
        boolean shellOn = hasHostedShell(body);
        int maxRounds = Math.max(1, codeInterpreter.config().getMaxRounds());
        boolean withOutputs = body.get("include") instanceof List<?> inc && inc.contains("code_interpreter_call.outputs");
        List<Map<String, Object>> messages = new ArrayList<>((List<Map<String, Object>>) chatBody.get("messages"));
        List<Map<String, Object>> output = new ArrayList<>();
        Set<String> custom = customToolNames(body);
        String container = reuse;
        List<String> createdHere = new ArrayList<>();
        java.util.Set<String> used = new java.util.LinkedHashSet<>();
        LlmChatResponse last;
        int executed = 0;
        boolean done = false;
        Map<String, com.llmate.codeinterpreter.CodeInterpreterService.ContainerFile> written = new LinkedHashMap<>();
        try {
            if (!uploads.isEmpty() && container == null) {
                container = codeInterpreter.create(owner, memory);
                createdHere.add(container);
            }
            for (OpenAiFileFetcher.Fetched f : uploads) {
                codeInterpreter.addFile(owner, container, f.filename(), f.data());
            }
            if (container != null) {
                chatBody = withContainerFiles(chatBody, codeInterpreter.filesByPath(container).values());
            }
            for (int round = 0; ; round++) {
                boolean toolsLeft = round < maxRounds && (cap == null || executed < cap);
                Map<String, Object> chat;
                if (toolsLeft) {
                    chat = new LinkedHashMap<>(chatBody);
                    chat.put("messages", messages);
                } else {
                    chat = answerRequest(chatBody, messages);
                }
                last = gateway.chat(OpenAiController.toChatRequest(chat, headers));
                LlmMessage m = last.getChoices() == null || last.getChoices().isEmpty() ? null : last.getChoices().get(0).getMessage();
                List<LlmToolCall> all = m == null || !m.hasToolCalls() ? List.of() : m.getToolCalls();
                List<LlmToolCall> code = all.stream().filter(c -> CODE_INTERPRETER_FN.equals(c.name()) || (shellOn && "shell".equals(c.name()))).toList();
                if (!toolsLeft || code.isEmpty() || code.size() != all.size()) {
                    outputOf(last, custom).stream()
                            .filter(i -> !("function_call".equals(i.get("type"))
                                    && (CODE_INTERPRETER_FN.equals(i.get("name")) || (shellOn && "shell".equals(i.get("name"))))))
                            .forEach(output::add);
                    break;
                }
                if (container == null || !codeInterpreter.alive(container)) {
                    // first call, or the container ended (timed-out execution, expiry): a new one
                    container = codeInterpreter.create(owner, memory);
                    createdHere.add(container);
                }
                for (LlmToolCall c : code) {
                    boolean isShell = "shell".equals(c.name());
                    String src = isShell ? "" : pythonOf(c);
                    Map<String, Object> call = new LinkedHashMap<>();
                    call.put("type", "function_call");
                    call.put("call_id", c.id());
                    call.put("name", c.name());
                    call.put("arguments", c.arguments());
                    addItem(messages, call);
                    String feedback;
                    if (cap != null && executed >= cap) {
                        feedback = "Not run: the limit of tool calls for this response was reached.";
                    } else {
                        if (!codeInterpreter.alive(container)) {
                            container = codeInterpreter.create(owner, memory);
                            createdHere.add(container);
                        }
                        if (isShell) {
                            used.add(container);
                            executed++;
                            Object[] ran = shellRun(owner, container, c);
                            ((List<Map<String, Object>>) ran[0]).forEach(output::add);
                            var known = codeInterpreter.filesByPath(container);
                            ((List<com.llmate.codeinterpreter.CodeSandbox.FileInfo>) ran[2]).forEach(f -> {
                                var cf = known.get(f.path());
                                if (cf != null) {
                                    written.put(cf.id(), cf);
                                }
                            });
                            feedback = (String) ran[1];
                            Map<String, Object> out = new LinkedHashMap<>();
                            out.put("type", "function_call_output");
                            out.put("call_id", c.id());
                            out.put("output", feedback);
                            addItem(messages, out);
                            continue;
                        }
                        var r = codeInterpreter.exec(owner, container, src);
                        used.add(container);
                        executed++;
                        if (!r.files().isEmpty()) {
                            var known = codeInterpreter.filesByPath(container);
                            r.files().forEach(f -> {
                                var cf = known.get(f.path());
                                if (cf != null) {
                                    written.put(cf.id(), cf);
                                }
                            });
                        }
                        output.add(codeInterpreterItem(container, src, r, withOutputs));
                        feedback = codeFeedback(r);
                    }
                    Map<String, Object> out = new LinkedHashMap<>();
                    out.put("type", "function_call_output");
                    out.put("call_id", c.id());
                    out.put("output", feedback);
                    addItem(messages, out);
                }
            }
            done = true;
        } finally {
            if (!done) {
                // the caller never learns these ids: do not leave them running
                createdHere.forEach(id -> {
                    try {
                        codeInterpreter.destroy(id);
                    } catch (RuntimeException e) {
                        org.slf4j.LoggerFactory.getLogger(OpenAiResponsesController.class)
                                .warn("could not destroy code_interpreter container {}: {}", id, e.getMessage());
                    }
                });
            }
        }
        citeContainerFiles(output, written);
        // each container is paid once, by the first response that ran code in it (also one made with /v1/containers)
        createdHere.forEach(used::add);
        double price = codeInterpreter.config().getContainerPrice();
        long charged = price > 0 ? used.stream().filter(codeInterpreter::charge).count() : 0;
        if (charged > 0) {
            gateway.recordSpendOfServed(last.getServedBy(), price * charged);
        }
        Map<String, Object> resp = response(body, respId, last.getModel(), seconds(last), "completed", null, output, last.getUsage());
        saver.save(resp, answerOf(output));
        return OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, last.getServedBy())
                .contentType(MediaType.APPLICATION_JSON).<Object>body(resp);
    }

    // ── programmatic_tool_calling: the model's JavaScript calls the request's tools ──

    /** What a program's run left: the output items, whether it waits for the client, and the text the model reads when it ended. */
    private record ProgramStep(List<Map<String, Object>> items, boolean suspended, String feedback) { }

    /** The items of the turn so far: the conversation or the chain of previous responses, then this request's input. */
    private List<Map<String, Object>> turnItems(Map<String, Object> body, String convId, List<Map<String, Object>> inputs) {
        List<Map<String, Object>> items = new ArrayList<>();
        if (convId != null) {
            conversations.load(convId).ifPresent(c -> items.addAll(c.items()));
        } else {
            List<List<Map<String, Object>>> chain = new ArrayList<>();
            Object prev = body.get("previous_response_id");
            for (int depth = 0; prev instanceof String id && depth < 50; depth++) {
                var e = store.load(id);
                if (e.isEmpty()) {
                    break;
                }
                List<Map<String, Object>> one = new ArrayList<>(e.get().inputItems());
                if (e.get().response().get("output") instanceof List<?> out) {
                    out.forEach(o -> one.add((Map<String, Object>) o));
                }
                chain.add(0, one);
                prev = e.get().response().get("previous_response_id");
            }
            chain.forEach(items::addAll);
        }
        items.addAll(inputs);
        return items;
    }

    /**
     * Runs a program (from its start, replaying {@code answered}) and turns the outcome into output items: the calls it waits
     * for ({@code function_call} with a {@code caller}), or its {@code program_output}. A call to a tool the program may not
     * use is answered with an error, so the program sees it as a failed call.
     */
    private ProgramStep programStep(Map<String, Object> program, List<com.llmate.programs.ProgramRunner.Call> answered,
            Set<String> allowed, boolean first, java.util.function.BiFunction<String, String, String> inline,
            Map<String, java.util.function.Function<String, Map<String, Object>>> hosted) {
        String callId = String.valueOf(program.get("call_id"));
        List<com.llmate.programs.ProgramRunner.Call> known = new ArrayList<>(answered);
        List<Map<String, Object>> recorded = new ArrayList<>();
        com.llmate.programs.ProgramRunner.Outcome outcome;
        while (true) {
            outcome = programs.run(String.valueOf(program.get("code")), known, ProgramBridge.CLOCK, inline);
            if (outcome instanceof com.llmate.programs.ProgramRunner.Suspended sus && !sus.pending().isEmpty()
                    && hosted.containsKey(sus.pending().get(0).name())) {
                // a hosted tool that LLMate runs: its item (with the program as caller) is what a resume replays, so it runs once
                var hostedCall = sus.pending().get(0);
                Map<String, Object> item = hosted.get(hostedCall.name()).apply(hostedCall.arguments());
                @SuppressWarnings("unchecked")
                List<Map<String, Object>> after = (List<Map<String, Object>>) item.remove("_after"); // the call's own result items
                item.put("arguments", hostedCall.arguments());
                item.put("caller", ProgramBridge.caller(callId));
                recorded.add(item);
                if (after != null) {
                    after.forEach(a -> a.put("caller", ProgramBridge.caller(callId)));
                    recorded.addAll(after);
                }
                known.add(new com.llmate.programs.ProgramRunner.Call(hostedCall.name(), hostedCall.arguments(),
                        ProgramBridge.hostedResult(item)));
                continue;
            }
            if (outcome instanceof com.llmate.programs.ProgramRunner.Suspended sus && !sus.pending().isEmpty()
                    && !allowed.contains(sus.pending().get(0).name())) {
                var bad = sus.pending().get(0);
                known.add(new com.llmate.programs.ProgramRunner.Call(bad.name(), bad.arguments(),
                        "Error: no tool named '" + bad.name() + "' is available to programs."));
                continue;
            }
            break;
        }
        List<Map<String, Object>> items = new ArrayList<>();
        if (first) {
            items.add(program);
        }
        items.addAll(recorded);
        if (outcome instanceof com.llmate.programs.ProgramRunner.Suspended sus) {
            for (var p : sus.pending()) {
                if (hosted.containsKey(p.name())) {
                    break; // it runs once the calls before it are answered, so the replay log keeps the program's order
                }
                Map<String, Object> call = new LinkedHashMap<>();
                call.put("id", newId("fc_"));
                call.put("type", "function_call");
                call.put("call_id", newId("call_"));
                call.put("name", p.name());
                call.put("arguments", p.arguments());
                call.put("status", "completed");
                call.put("caller", ProgramBridge.caller(callId));
                items.add(call);
            }
            return new ProgramStep(items, true, null);
        }
        String text;
        String status = "completed";
        if (outcome instanceof com.llmate.programs.ProgramRunner.Finished f) {
            text = f.logs().isEmpty() ? f.result() : f.result() + "\n\nconsole output:\n" + f.logs();
        } else {
            var f = (com.llmate.programs.ProgramRunner.Failed) outcome;
            status = "incomplete";
            text = "Program failed (" + f.kind().name().toLowerCase(java.util.Locale.ROOT) + "): " + f.message()
                    + (f.logs().isEmpty() ? "" : "\n\nconsole output:\n" + f.logs());
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("id", newId("pgo_"));
        out.put("type", "program_output");
        out.put("call_id", callId);
        out.put("result", text);
        out.put("status", status);
        items.add(out);
        return new ProgramStep(items, false, text);
    }

    /**
     * Emulates {@code programmatic_tool_calling} (no wire deployment): the model sees {@code run_program(code)}; each call
     * becomes a {@code program} item that LLMate runs in the {@linkplain com.llmate.programs.ProgramRunner isolate}. The calls
     * the program makes to the request's tools are returned as {@code function_call} items with a {@code caller}; the server
     * keeps no program state, so the client's next request (the turn, or {@code previous_response_id}) is what resumes it: the
     * program runs again from its start and the answered calls are replayed. A program that ends gives a
     * {@code program_output} and the model goes on.
     */
    @SuppressWarnings("unchecked")
    private ResponseEntity<Object> programRun(Map<String, Object> body, Map<String, Object> chatBody, List<Map<String, Object>> history,
            Map<String, String> headers, String respId, Saver saver, List<Map<String, Object>> inputs) {
        var cfg = programs.config();
        String convId = conversationId(body);
        Set<String> allowed = new java.util.HashSet<>(ProgramBridge.programTools(body).keySet());
        // hosted web_search: a program calls it as tools.web_search({query}); it runs here, inline, on every run of the program
        boolean searchInline = webSearch != null && hasWebSearch(body);
        java.util.function.BiFunction<String, String, String> inline = null;
        if (searchInline) {
            allowed.add("web_search");
            Map<String, Object> wsTool = webSearchTool(body);
            List<String> domains = wsTool.get("filters") instanceof Map<?, ?> f && f.get("allowed_domains") instanceof List<?> d
                    ? d.stream().map(String::valueOf).toList() : List.of();
            String country = wsTool.get("user_location") instanceof Map<?, ?> u && u.get("country") != null
                    ? String.valueOf(u.get("country")) : null;
            String size = wsTool.get("search_context_size") instanceof String z ? z : null;
            inline = (name, args) -> {
                if (!"web_search".equals(name)) {
                    return null;
                }
                String q = "";
                try {
                    Object v = MAPPER.readValue(args == null || args.equals("null") ? "{}" : args, Map.class).get("query");
                    q = v == null ? "" : String.valueOf(v);
                } catch (Exception e) {
                    // no query
                }
                return q.isBlank() ? "Error: web_search needs a 'query' string."
                        : webSearchOutput(webSearch.search(q, domains, country, size));
            };
        }
        // hosted image_generation: tools.image_generation({prompt}) draws on the images gateway, once (the item is recorded)
        boolean imageInline = hasImageGeneration(body);
        Map<String, java.util.function.Function<String, Map<String, Object>>> hosted = new java.util.HashMap<>();
        if (imageInline) {
            Map<String, Object> imageTool = imageGenerationTool(body);
            hosted.put(ProgramBridge.IMAGE_TOOL, args -> {
                String prompt = "";
                try {
                    Object v = MAPPER.readValue(args == null || args.equals("null") ? "{}" : args, Map.class).get("prompt");
                    prompt = v == null ? "" : String.valueOf(v);
                } catch (Exception e) {
                    // no prompt
                }
                if (prompt.isBlank()) {
                    return failedHosted("image_generation_call", "Error: image_generation needs a 'prompt' string.");
                }
                try {
                    return drawImage(imageTool, prompt);
                } catch (RuntimeException e) {
                    return failedHosted("image_generation_call", "Error: the image could not be generated: " + e.getMessage());
                }
            });
        }
        // hosted code_interpreter: tools.code_interpreter({code}) runs Python in a sandbox container, kept across the calls
        boolean codeInline = codeInterpreter != null && hasCodeInterpreter(body);
        boolean shellInline = codeInterpreter != null && hasHostedShell(body);
        boolean toolSearchInline = hasServerToolSearch(body);
        List<String> usedContainers = new ArrayList<>();
        if (codeInline || shellInline) {
            String owner = com.llmate.codeinterpreter.CodeInterpreterService.ownerOf(headers);
            String[] ci = codeInterpreterContainer(body, owner);
            String memory = ci[1];
            List<OpenAiFileFetcher.Fetched> uploads = codeInterpreterFiles(body, owner);
            boolean withOutputs = body.get("include") instanceof List<?> inc && inc.contains("code_interpreter_call.outputs");
            String[] container = {ci[0]};
            if (container[0] == null) {
                // a resume goes on in the container the program's earlier calls used
                for (Map<String, Object> it : turnItems(body, convId, inputs)) {
                    if (!ProgramBridge.isInnerCall(it)) {
                        continue;
                    }
                    if ("code_interpreter_call".equals(it.get("type")) && it.get("container_id") instanceof String id) {
                        container[0] = id;
                    } else if ("shell_call".equals(it.get("type")) && it.get("environment") instanceof Map<?, ?> env
                            && env.get("container_id") instanceof String id) {
                        container[0] = id;
                    }
                }
            }
            java.util.function.Supplier<String> ensure = () -> {
                if (container[0] == null || !codeInterpreter.alive(container[0])) {
                    container[0] = codeInterpreter.create(owner, memory);
                    for (OpenAiFileFetcher.Fetched f : uploads) {
                        codeInterpreter.addFile(owner, container[0], f.filename(), f.data());
                    }
                }
                return container[0];
            };
            if (shellInline) {
                hosted.put(ProgramBridge.SHELL_TOOL, args -> {
                    try {
                        ensure.get();
                        usedContainers.add(container[0]);
                        Object[] ran = shellRun(owner, container[0], new LlmToolCall(newId("call_"), "shell", args));
                        @SuppressWarnings("unchecked")
                        List<Map<String, Object>> items = new ArrayList<>((List<Map<String, Object>>) ran[0]);
                        Map<String, Object> call = items.get(0);
                        call.put("output_text", ran[1]);
                        call.put("_after", new ArrayList<>(items.subList(1, items.size())));
                        return call;
                    } catch (RuntimeException e) {
                        return failedHosted("shell_call", "Error: the commands could not be run: " + e.getMessage());
                    }
                });
            }
            if (codeInline) hosted.put(ProgramBridge.CODE_TOOL, args -> {
                String src = "";
                try {
                    Object v = MAPPER.readValue(args == null || args.equals("null") ? "{}" : args, Map.class).get("code");
                    src = v == null ? "" : String.valueOf(v);
                } catch (Exception e) {
                    // no code
                }
                if (src.isBlank()) {
                    return failedHosted("code_interpreter_call", "Error: code_interpreter needs a 'code' string.");
                }
                try {
                    ensure.get();
                    var r = codeInterpreter.exec(owner, container[0], src);
                    usedContainers.add(container[0]);
                    Map<String, Object> item = codeInterpreterItem(container[0], src, r, withOutputs);
                    item.put("output_text", codeFeedback(r));
                    return item;
                } catch (RuntimeException e) {
                    return failedHosted("code_interpreter_call", "Error: the code could not be run: " + e.getMessage());
                }
            });
        }
        if (toolSearchInline) {
            // tools.tool_search({query}) finds deferred tools; the program reads their names, and may call those it is allowed to
            hosted.put(ProgramBridge.SEARCH_TOOL, args -> {
                LlmToolCall tc = new LlmToolCall(newId("call_"), TOOL_SEARCH_FN, args == null || args.equals("null") ? "{}" : args);
                List<Map<String, Object>> found = searchDeferredTools(body, searchQueryOf(tc), TOOL_SEARCH_MAX_RESULTS);
                Map<String, Object> searchItem = toolSearchCallItem(tc, "completed");
                searchItem.put("execution", "server");
                Map<String, Object> outItem = new LinkedHashMap<>();
                outItem.put("id", newId("tso_"));
                outItem.put("type", "tool_search_output");
                outItem.put("call_id", tc.id());
                outItem.put("execution", "server");
                outItem.put("tools", found);
                outItem.put("status", "completed");
                searchItem.put("output_text", loadedToolsText(found));
                searchItem.put("_after", new ArrayList<>(List.of(outItem)));
                return searchItem;
            });
        }
        List<Map<String, Object>> output = new ArrayList<>();
        List<Map<String, Object>> resolved = new ArrayList<>();
        boolean suspended = false;
        // 1. programs of the turn the client has answered calls of: run them again
        List<Map<String, Object>> turn = turnItems(body, convId, inputs);
        for (ProgramBridge.OpenProgram op : ProgramBridge.openPrograms(turn)) {
            String code = String.valueOf(op.program().get("code"));
            if (!programs.verify(String.valueOf(op.program().get("call_id")), code,
                    op.program().get("fingerprint") instanceof String f ? f : null)) {
                throw new OpenAiController.OpenAiBadRequest("the fingerprint of program '" + op.program().get("call_id")
                        + "' does not match its code", "input", "invalid_value");
            }
            ProgramStep step = programStep(op.program(), op.answered(), allowed, false, inline, hosted);
            output.addAll(step.items());
            if (step.suspended()) {
                suspended = true;
            } else {
                Map<String, Object> res = new LinkedHashMap<>();
                res.put("type", "function_call_output");
                res.put("call_id", op.program().get("call_id"));
                res.put("output", step.feedback());
                resolved.add(res);
            }
        }
        long created = System.currentTimeMillis() / 1000;
        if (suspended) {
            // the transcript to keep: what came before and this input, without the outputs of the program's own calls
            List<Map<String, Object>> kept = (List<Map<String, Object>>) chatBody.get("messages");
            List<Map<String, Object>> fresh = new ArrayList<>();
            if (Boolean.TRUE.equals(chatBody.get("_instructions"))) {
                fresh.add(kept.get(0));
            }
            fresh.addAll(history);
            ProgramBridge.forChat(inputs, turn).forEach(i -> addItem(fresh, i));
            kept.clear();
            kept.addAll(fresh);
            Map<String, Object> resp = response(body, respId, null, created, "completed", null, output, null);
            saver.save(resp, null);
            return ResponseEntity.ok().contentType(MediaType.APPLICATION_JSON).<Object>body(resp);
        }
        // 2. the model goes on from the input, the programs that ended, and the programs it writes
        Map<String, Object> prepared = new LinkedHashMap<>(body);
        if ((searchInline || imageInline || codeInline || shellInline || toolSearchInline) && body.get("tools") instanceof List<?> all) {
            // the program searches, draws and runs code; the model does not get those tools too
            prepared.put("tools", all.stream().filter(t -> !(t instanceof Map<?, ?> m && (searchInline && ResponsesForwarder.isWebSearch(m.get("type"))
                    || imageInline && IMAGE_GENERATION.equals(m.get("type")) || codeInline && CODE_INTERPRETER.equals(m.get("type"))
                    || shellInline && hostedShell(m) || toolSearchInline && serverToolSearch(m)))).toList());
        }
        List<Map<String, Object>> input = new ArrayList<>(ProgramBridge.forChat(inputs, turn));
        input.addAll(resolved);
        prepared.put("input", input);
        Map<String, Object> chat = toChatBody(prepared, history);
        List<Map<String, Object>> messages = new ArrayList<>((List<Map<String, Object>>) chat.get("messages"));
        Set<String> custom = customToolNames(body);
        Integer cap = maxToolCalls(body);
        int programCount = 0;
        LlmChatResponse last;
        Map<String, Object> answer;
        for (int round = 0; ; round++) {
            boolean toolsLeft = round < cfg.getMaxRounds() && (cap == null || programCount < cap);
            Map<String, Object> req;
            if (toolsLeft) {
                req = new LinkedHashMap<>(chat);
                req.put("messages", messages);
                if (round > 0) {
                    req.remove("tool_choice");
                }
            } else {
                req = answerRequest(chat, messages);
            }
            last = gateway.chat(OpenAiController.toChatRequest(req, headers));
            LlmMessage m = last.getChoices() == null || last.getChoices().isEmpty() ? null : last.getChoices().get(0).getMessage();
            List<LlmToolCall> calls = m == null || !m.hasToolCalls() ? List.of() : m.getToolCalls();
            List<Map<String, Object>> round_ = new ArrayList<>();
            boolean waits = false;
            boolean others = false;
            List<Map<String, Object>> feedback = new ArrayList<>();
            for (Map<String, Object> item : outputOf(last, custom)) {
                if (!"function_call".equals(item.get("type")) || !ProgramBridge.FN.equals(item.get("name"))) {
                    others |= "function_call".equals(item.get("type")) || "custom_tool_call".equals(item.get("type"));
                    round_.add(item);
                    continue;
                }
                programCount++;
                String code = ProgramBridge.codeOf((String) item.get("arguments"));
                String callId = String.valueOf(item.get("call_id"));
                Map<String, Object> program = new LinkedHashMap<>();
                program.put("id", newId("pg_"));
                program.put("type", "program");
                program.put("call_id", callId);
                program.put("code", code == null ? "" : code);
                program.put("fingerprint", programs.fingerprint(callId, code == null ? "" : code));
                ProgramStep step;
                if (code == null || code.length() > cfg.getMaxProgramChars()) {
                    Map<String, Object> out = new LinkedHashMap<>();
                    out.put("id", newId("pgo_"));
                    out.put("type", "program_output");
                    out.put("call_id", callId);
                    out.put("result", code == null ? "Program not run: 'code' must be a string."
                            : "Program not run: longer than " + cfg.getMaxProgramChars() + " characters.");
                    out.put("status", "incomplete");
                    step = new ProgramStep(List.of(program, out), false, String.valueOf(out.get("result")));
                } else {
                    step = programStep(program, List.of(), allowed, true, inline, hosted);
                }
                round_.addAll(step.items());
                waits |= step.suspended();
                if (!step.suspended()) {
                    Map<String, Object> call = new LinkedHashMap<>();
                    call.put("type", "function_call");
                    call.put("call_id", callId);
                    call.put("name", ProgramBridge.FN);
                    call.put("arguments", item.get("arguments"));
                    Map<String, Object> res = new LinkedHashMap<>();
                    res.put("type", "function_call_output");
                    res.put("call_id", callId);
                    res.put("output", step.feedback());
                    feedback.add(call);
                    feedback.add(res);
                }
            }
            output.addAll(round_);
            if (!toolsLeft || calls.stream().noneMatch(c -> ProgramBridge.FN.equals(c.name())) || waits || others) {
                answer = answerOf(round_);
                break;
            }
            feedback.forEach(i -> addItem(messages, i));
        }
        // each container is paid once, by the first response that ran code in it
        double price = codeInline || shellInline ? codeInterpreter.config().getContainerPrice() : 0;
        long charged = price > 0 ? usedContainers.stream().distinct().filter(codeInterpreter::charge).count() : 0;
        if (charged > 0) {
            gateway.recordSpendOfServed(last.getServedBy(), price * charged);
        }
        // the chat transcript to keep holds the rounds the server ran
        List<Map<String, Object>> kept = (List<Map<String, Object>>) chatBody.get("messages");
        kept.clear();
        kept.addAll(messages);
        Map<String, Object> resp = response(body, respId, last.getModel(), seconds(last), "completed", null, output, last.getUsage());
        saver.save(resp, answer);
        return OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, last.getServedBy())
                .contentType(MediaType.APPLICATION_JSON).<Object>body(resp);
    }

    // ── tool_search run by LLMate over the request's deferred tools ──

    private static final int TOOL_SEARCH_MAX_ROUNDS = 6;
    private static final int TOOL_SEARCH_MAX_RESULTS = 5;

    /** A {@code tool_search} that LLMate runs: {@code execution} server or absent. */
    static boolean serverToolSearch(Object tool) {
        return tool instanceof Map<?, ?> t && "tool_search".equals(t.get("type")) && !"client".equals(t.get("execution"));
    }

    static boolean hasServerToolSearch(Map<String, Object> body) {
        return body.get("tools") instanceof List<?> l && l.stream().anyMatch(OpenAiResponsesController::serverToolSearch);
    }

    /** The chat function standing for a server-run {@code tool_search}: the model gives a keyword query. */
    static Map<String, Object> serverToolSearchFunction() {
        Map<String, Object> fn = new LinkedHashMap<>();
        fn.put("name", TOOL_SEARCH_FN);
        fn.put("description", "Search the tools that are available but not loaded yet, by keywords, and load the ones found."
                + " Call it with a short query before using a tool you do not see.");
        fn.put("parameters", Map.of("type", "object", "properties", Map.of("query", Map.of("type", "string",
                "description", "Keywords describing the tool you need.")), "required", List.of("query")));
        return Map.of("type", "function", "function", fn);
    }

    /**
     * The deferred tools of the request ({@code defer_loading} functions, alone or in a namespace) that match the keywords of
     * {@code query} best, at most {@code max}, as tool definitions a {@code tool_search_output} carries: a namespace holds
     * only the functions found. A tool matches by the number of distinct query words its name and description contain.
     */
    @SuppressWarnings("unchecked")
    static List<Map<String, Object>> searchDeferredTools(Map<String, Object> body, String query, int max) {
        record Candidate(Map<String, Object> namespace, Map<String, Object> function, int score) { }
        Set<String> words = new java.util.LinkedHashSet<>();
        for (String w : (query == null ? "" : query).toLowerCase(java.util.Locale.ROOT).split("[^\\p{L}\\p{N}]+")) {
            if (w.length() >= 2) {
                words.add(w);
            }
        }
        List<Candidate> found = new ArrayList<>();
        if (!words.isEmpty() && body.get("tools") instanceof List<?> tools) {
            for (Object o : tools) {
                if (!(o instanceof Map<?, ?> t)) {
                    continue;
                }
                if ("function".equals(t.get("type")) && Boolean.TRUE.equals(t.get("defer_loading"))) {
                    int score = matchScore(words, "", "", t);
                    if (score > 0) {
                        found.add(new Candidate(null, (Map<String, Object>) t, score));
                    }
                } else if ("namespace".equals(t.get("type")) && t.get("tools") instanceof List<?> inner) {
                    for (Object f : inner) {
                        if (f instanceof Map<?, ?> fm && Boolean.TRUE.equals(fm.get("defer_loading"))) {
                            int score = matchScore(words, String.valueOf(t.get("name")),
                                    t.get("description") instanceof String d ? d : "", fm);
                            if (score > 0) {
                                found.add(new Candidate((Map<String, Object>) t, (Map<String, Object>) fm, score));
                            }
                        }
                    }
                }
            }
        }
        found.sort(java.util.Comparator.comparingInt(Candidate::score).reversed());
        List<Map<String, Object>> out = new ArrayList<>();
        Map<Object, Map<String, Object>> namespaces = new LinkedHashMap<>();
        for (Candidate c : found.subList(0, Math.min(max, found.size()))) {
            if (c.namespace() == null) {
                out.add(c.function());
            } else {
                Map<String, Object> ns = namespaces.get(c.namespace().get("name"));
                if (ns == null) {
                    ns = new LinkedHashMap<>(c.namespace());
                    ns.put("tools", new ArrayList<>());
                    namespaces.put(c.namespace().get("name"), ns);
                    out.add(ns);
                }
                ((List<Object>) ns.get("tools")).add(c.function());
            }
        }
        return out;
    }

    private static int matchScore(Set<String> words, String namespace, String namespaceDescription, Map<?, ?> fn) {
        String hay = (namespace + " " + namespaceDescription + " " + fn.get("name") + " "
                + (fn.get("description") instanceof String d ? d : "")).toLowerCase(java.util.Locale.ROOT).replace('_', ' ');
        int score = 0;
        for (String w : words) {
            if (hay.contains(w)) {
                score++;
            }
        }
        return score;
    }

    private static String searchQueryOf(LlmToolCall c) {
        try {
            Object q = MAPPER.readValue(c.arguments() == null ? "{}" : c.arguments(), Map.class).get("query");
            return q == null ? "" : String.valueOf(q);
        } catch (Exception e) {
            return c.arguments() == null ? "" : c.arguments();
        }
    }

    /**
     * Emulates a server-executed {@code tool_search} (no wire deployment): the model sees the request's tools except the
     * deferred ones, plus a {@code tool_search(query)} function. Each call is answered here: LLMate matches the deferred
     * tools, emits a {@code tool_search_call} and a {@code tool_search_output} (execution server), loads the tools found into
     * the next round and tells the model which. The rounds repeat until the model answers or calls the client's own tools,
     * {@code max_tool_calls} searches were made, or six rounds passed (the answer is then asked for without tools).
     */
    @SuppressWarnings("unchecked")
    private ResponseEntity<Object> toolSearchRun(Map<String, Object> body, Map<String, Object> chatBody,
            Map<String, String> headers, String respId, Saver saver) {
        Integer cap = maxToolCalls(body);
        List<Map<String, Object>> messages = new ArrayList<>((List<Map<String, Object>>) chatBody.get("messages"));
        List<Map<String, Object>> output = new ArrayList<>();
        Set<String> custom = customToolNames(body);
        List<Object> loaded = new ArrayList<>();
        LlmChatResponse last;
        int searches = 0;
        for (int round = 0; ; round++) {
            boolean toolsLeft = round < TOOL_SEARCH_MAX_ROUNDS && (cap == null || searches < cap);
            Map<String, Object> chat;
            if (toolsLeft) {
                chat = new LinkedHashMap<>(chatBody);
                Map<String, Object> withLoaded = new LinkedHashMap<>(body);
                List<Object> all = new ArrayList<>();
                if (body.get(LOADED_TOOLS_KEY) instanceof List<?> earlier) {
                    all.addAll(earlier);
                }
                all.addAll(loaded);
                withLoaded.put(LOADED_TOOLS_KEY, all);
                Object tools = toChatBody(withLoaded, List.of()).get("tools");
                if (tools != null) {
                    chat.put("tools", tools);
                }
                chat.put("messages", messages);
            } else {
                chat = answerRequest(chatBody, messages);
            }
            last = gateway.chat(OpenAiController.toChatRequest(chat, headers));
            LlmMessage m = last.getChoices() == null || last.getChoices().isEmpty() ? null : last.getChoices().get(0).getMessage();
            List<LlmToolCall> all = m == null || !m.hasToolCalls() ? List.of() : m.getToolCalls();
            List<LlmToolCall> searchCalls = all.stream().filter(c -> TOOL_SEARCH_FN.equals(c.name())).toList();
            if (!toolsLeft || searchCalls.isEmpty() || searchCalls.size() != all.size()) {
                outputOf(last, custom).stream()
                        .filter(i -> !("function_call".equals(i.get("type")) && TOOL_SEARCH_FN.equals(i.get("name"))))
                        .forEach(output::add);
                break;
            }
            for (LlmToolCall c : searchCalls) {
                Map<String, Object> call = new LinkedHashMap<>();
                call.put("type", "function_call");
                call.put("call_id", c.id());
                call.put("name", c.name());
                call.put("arguments", c.arguments());
                addItem(messages, call);
                String feedback;
                if (cap != null && searches >= cap) {
                    feedback = "Not run: the limit of tool calls for this response was reached.";
                } else {
                    searches++;
                    List<Map<String, Object>> found = searchDeferredTools(body, searchQueryOf(c), TOOL_SEARCH_MAX_RESULTS);
                    Map<String, Object> searchItem = toolSearchCallItem(c, "completed");
                    searchItem.put("execution", "server");
                    output.add(searchItem);
                    Map<String, Object> outItem = new LinkedHashMap<>();
                    outItem.put("id", newId("tso_"));
                    outItem.put("type", "tool_search_output");
                    outItem.put("call_id", c.id());
                    outItem.put("execution", "server");
                    outItem.put("tools", found);
                    outItem.put("status", "completed");
                    output.add(outItem);
                    loaded.addAll(found);
                    feedback = loadedToolsText(found);
                }
                Map<String, Object> result = new LinkedHashMap<>();
                result.put("type", "function_call_output");
                result.put("call_id", c.id());
                result.put("output", feedback);
                addItem(messages, result);
            }
        }
        Map<String, Object> resp = response(body, respId, last.getModel(), seconds(last), "completed", null, output, last.getUsage());
        saver.save(resp, answerOf(output));
        return OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, last.getServedBy())
                .contentType(MediaType.APPLICATION_JSON).<Object>body(resp);
    }

    /**
     * Runs one hosted {@code shell} call in the container: [the {@code shell_call} and {@code shell_call_output} items,
     * the text the model reads, the files the commands wrote]. The commands, timeout and output length are the model's, capped by the gateway.
     */
    private Object[] shellRun(String owner, String container, LlmToolCall c) {
        List<String> commands = new ArrayList<>();
        Integer timeoutMs = null;
        Integer maxLen = null;
        try {
            Map<?, ?> args = MAPPER.readValue(c.arguments() == null || c.arguments().isBlank() ? "{}" : c.arguments(), Map.class);
            if (args.get("commands") instanceof List<?> l) {
                l.forEach(o -> commands.add(String.valueOf(o)));
            } else if (args.get("commands") instanceof String one) {
                commands.add(one);
            }
            timeoutMs = args.get("timeout_ms") instanceof Number n ? n.intValue() : null;
            maxLen = args.get("max_output_length") instanceof Number n ? n.intValue() : null;
        } catch (Exception e) {
            // malformed arguments: no commands, reported to the model below
        }
        var cfg = codeInterpreter.config();
        List<com.llmate.codeinterpreter.CodeSandbox.CommandResult> results = List.of();
        List<com.llmate.codeinterpreter.CodeSandbox.FileInfo> files = List.of();
        String feedback;
        if (commands.isEmpty()) {
            feedback = "Not run: 'commands' must be a non-empty list of strings.";
        } else {
            List<String> run = commands.size() > cfg.getShellMaxCommands() ? commands.subList(0, cfg.getShellMaxCommands()) : commands;
            int timeout = timeoutMs == null ? cfg.getExecTimeoutSeconds() : (int) Math.max(1, (timeoutMs + 999L) / 1000);
            int limit = maxLen == null ? cfg.getShellMaxOutputChars() : Math.max(0, maxLen);
            var shellResult = codeInterpreter.shell(owner, container, run, timeout, limit);
            results = shellResult.commands();
            files = shellResult.files();
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < results.size(); i++) {
                var r = results.get(i);
                sb.append(i == 0 ? "" : "\n").append("$ ").append(run.get(i)).append('\n');
                if (!r.stdout().isEmpty()) {
                    sb.append(r.stdout()).append(r.stdout().endsWith("\n") ? "" : "\n");
                }
                if (!r.stderr().isEmpty()) {
                    sb.append("[stderr]\n").append(r.stderr()).append(r.stderr().endsWith("\n") ? "" : "\n");
                }
                sb.append(r.timedOut() ? "[timed out after " + timeout + " seconds]" : "[exit code " + r.exitCode() + "]");
            }
            if (commands.size() > run.size()) {
                sb.append("\n").append(commands.size() - run.size()).append(" more command(s) not run: at most ")
                        .append(cfg.getShellMaxCommands()).append(" per call.");
            }
            feedback = sb.toString();
        }
        boolean timedOut = results.stream().anyMatch(com.llmate.codeinterpreter.CodeSandbox.CommandResult::timedOut);
        Map<String, Object> action = new LinkedHashMap<>();
        action.put("commands", commands);
        action.put("timeout_ms", timeoutMs);
        action.put("max_output_length", maxLen);
        Map<String, Object> call = new LinkedHashMap<>();
        call.put("id", newId("sh_"));
        call.put("type", "shell_call");
        call.put("call_id", c.id());
        call.put("action", action);
        call.put("status", "completed");
        call.put("environment", Map.of("type", "container_reference", "container_id", container));
        List<Map<String, Object>> chunks = new ArrayList<>();
        for (var r : results) {
            Map<String, Object> outcome = r.timedOut() ? Map.of("type", "timeout") : Map.of("type", "exit", "exit_code", r.exitCode());
            Map<String, Object> chunk = new LinkedHashMap<>();
            chunk.put("stdout", r.stdout());
            chunk.put("stderr", r.stderr());
            chunk.put("outcome", outcome);
            chunks.add(chunk);
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("id", newId("sho_"));
        result.put("type", "shell_call_output");
        result.put("call_id", c.id());
        result.put("status", timedOut || commands.isEmpty() ? "incomplete" : "completed");
        result.put("output", chunks);
        result.put("max_output_length", maxLen);
        return new Object[] {List.of(call, result), feedback, files};
    }

    /** The code of an {@code llmate_python} call: its {@code code} argument, or the raw arguments when they are not JSON. */
    static String pythonOf(LlmToolCall c) {
        String args = c.arguments() == null ? "" : c.arguments();
        try {
            Object code = MAPPER.readValue(args, Map.class).get("code");
            return code == null ? "" : String.valueOf(code);
        } catch (Exception e) {
            return args;
        }
    }

    /** What the model reads after an execution: the logs, the error, the timeout, and how many images the user saw. */
    private String codeFeedback(com.llmate.codeinterpreter.CodeSandbox.ExecResult r) {
        StringBuilder sb = new StringBuilder(r.logs());
        if (r.error() != null && !r.error().isBlank()) {
            sb.append(sb.isEmpty() || sb.charAt(sb.length() - 1) == '\n' ? "" : "\n").append("Error: ").append(r.error());
        }
        if (r.timedOut()) {
            sb.append(sb.isEmpty() ? "" : "\n").append("Execution stopped after ")
                    .append(codeInterpreter.config().getExecTimeoutSeconds()).append(" seconds.");
        }
        if (!r.pngImages().isEmpty()) {
            sb.append(sb.isEmpty() ? "" : "\n").append("[").append(r.pngImages().size()).append(" image(s) displayed to the user]");
        }
        return sb.isEmpty() ? "(no output)" : sb.toString();
    }

    /** One {@code code_interpreter_call} item; a timed-out run is {@code incomplete}. Images as PNG data URLs. */
    private static Map<String, Object> codeInterpreterItem(String container, String code,
            com.llmate.codeinterpreter.CodeSandbox.ExecResult r, boolean withOutputs) {
        Map<String, Object> item = new LinkedHashMap<>();
        item.put("id", newId("ci_"));
        item.put("type", "code_interpreter_call");
        item.put("status", r.timedOut() ? "incomplete" : "completed");
        item.put("container_id", container);
        item.put("code", code);
        if (withOutputs) {
            List<Map<String, Object>> outs = new ArrayList<>();
            String logs = r.error() != null && !r.error().isBlank()
                    ? r.logs() + (r.logs().isEmpty() || r.logs().endsWith("\n") ? "" : "\n") + r.error() : r.logs();
            if (!logs.isEmpty()) {
                outs.add(Map.of("type", "logs", "logs", logs));
            }
            for (String png : r.pngImages()) {
                outs.add(Map.of("type", "image", "url", "data:image/png;base64," + png));
            }
            item.put("outputs", outs);
        } else {
            item.put("outputs", null);
        }
        return item;
    }

    static final String IMAGE_GENERATION = "image_generation";
    static final String IMAGE_GENERATION_FN = "llmate_image_generation";

    static boolean hasImageGeneration(Map<String, Object> body) {
        return body.get("tools") instanceof List<?> l && l.stream().anyMatch(t -> t instanceof Map<?, ?> m && IMAGE_GENERATION.equals(m.get("type")));
    }

    /** Function tool standing in for {@code image_generation}: the model writes the prompt, LLMate draws the image. */
    private static final Map<String, Object> IMAGE_GENERATION_TOOL = Map.of("type", "function", "function", Map.of(
            "name", IMAGE_GENERATION_FN,
            "description", "Generate an image from a text description. The image is shown to the user directly.",
            "parameters", Map.of("type", "object",
                    "properties", Map.of("prompt", Map.of("type", "string", "description", "A detailed description of the image.")),
                    "required", List.of("prompt"))));

    /**
     * Emulated {@code image_generation} for models no wire deployment serves: call 1 with a function tool, each call runs
     * on the images gateway ({@link LlmGateway#generateImageWithMeta}, priced as an image), call 2 without the tool says
     * what was drawn. Output = {@code image_generation_call} items (base64 {@code result}) + message.
     */
    @SuppressWarnings("unchecked")
    private ResponseEntity<Object> imageGeneration(Map<String, Object> body, Map<String, Object> chatBody, LlmChatRequest req,
            Map<String, String> headers, String respId, Saver saver) {
        Map<String, Object> tool = (Map<String, Object>) ((List<?>) body.get("tools")).stream()
                .filter(t -> t instanceof Map<?, ?> m && IMAGE_GENERATION.equals(m.get("type"))).findFirst().orElseThrow();
        LlmChatResponse first = gateway.chat(req);
        LlmMessage m1 = first.getChoices() == null || first.getChoices().isEmpty() ? null : first.getChoices().get(0).getMessage();
        List<LlmToolCall> all = m1 == null || !m1.hasToolCalls() ? List.of() : m1.getToolCalls();
        boolean onlyImages = !all.isEmpty() && all.stream().allMatch(c -> IMAGE_GENERATION_FN.equals(c.name()));
        List<Map<String, Object>> output = new ArrayList<>();
        LlmChatResponse last = first;
        if (!onlyImages) {
            output.addAll(outputOf(first, customToolNames(body)));
        } else {
            Integer cap = maxToolCalls(body);
            List<LlmToolCall> calls = cap != null && all.size() > cap ? all.subList(0, cap) : all;
            List<Map<String, Object>> messages = new ArrayList<>((List<Map<String, Object>>) chatBody.get("messages"));
            for (LlmToolCall c : calls) {
                String prompt = "";
                try {
                    Object p = MAPPER.readValue(c.arguments() == null ? "{}" : c.arguments(), Map.class).get("prompt");
                    prompt = p == null ? "" : String.valueOf(p);
                } catch (Exception e) {
                    // malformed arguments: the input text is the prompt
                }
                if (prompt.isBlank()) {
                    prompt = fallbackQuery(body);
                }
                output.add(drawImage(tool, prompt));
                Map<String, Object> call = new LinkedHashMap<>();
                call.put("type", "function_call");
                call.put("call_id", c.id());
                call.put("name", c.name());
                call.put("arguments", c.arguments());
                addItem(messages, call);
                Map<String, Object> out = new LinkedHashMap<>();
                out.put("type", "function_call_output");
                out.put("call_id", c.id());
                out.put("output", "The image was generated and is shown to the user.");
                addItem(messages, out);
            }
            last = gateway.chat(OpenAiController.toChatRequest(answerRequest(chatBody, messages), headers));
            output.add(messageItem(newId("msg_"), answerText(last), "completed"));
        }
        Map<String, Object> resp = response(body, respId, last.getModel(), seconds(last), "completed", null, output, last.getUsage());
        saver.save(resp, answerOf(output));
        return OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, last.getServedBy())
                .contentType(MediaType.APPLICATION_JSON).<Object>body(resp);
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> imageGenerationTool(Map<String, Object> body) {
        return (Map<String, Object>) ((List<?>) body.get("tools")).stream()
                .filter(t -> t instanceof Map<?, ?> m && IMAGE_GENERATION.equals(m.get("type"))).findFirst().orElseThrow();
    }

    /** A hosted call item of a program that failed; {@code error} is what the program reads. */
    private static Map<String, Object> failedHosted(String type, String error) {
        Map<String, Object> item = new LinkedHashMap<>();
        item.put("id", newId("ig_"));
        item.put("type", type);
        item.put("status", "failed");
        item.put("result", null);
        item.put("error", error);
        return item;
    }

    /** One {@code image_generation_call} item: the tool's settings go to the images gateway, the picture comes back as base64. */
    private Map<String, Object> drawImage(Map<String, Object> tool, String prompt) {
        String model = tool.get("model") instanceof String m ? m : "gpt-image-1";
        Map<String, Object> wire = new LinkedHashMap<>();
        wire.put("model", model);
        wire.put("prompt", prompt);
        wire.put("n", 1);
        Map<String, Object> options = new LinkedHashMap<>();
        for (String k : List.of("size", "quality", "background", "output_format", "output_compression", "moderation")) {
            if (tool.get(k) != null && !"auto".equals(tool.get(k))) {
                wire.put(k, tool.get(k));
                if (!"size".equals(k) && !"quality".equals(k)) {
                    options.put(k, tool.get(k));
                }
            }
        }
        LlmImageRequest ireq = new LlmImageRequest(null, prompt, model, 1,
                wire.get("size") instanceof String z ? z : null, wire.get("quality") instanceof String q ? q : null,
                null, options, wire);
        var meta = gateway.generateImageWithMeta(ireq);
        LlmImageResponse r = meta.value();
        Double byTokens = gateway.tokenImageCostOfServed(meta.servedBy(), r.getWireBody());
        gateway.recordSpendOfServed(meta.servedBy(), byTokens != null ? byTokens
                : gateway.imageCostOfServed(meta.servedBy(), r.getImages().size(), ireq.getSize(), ireq.getQuality()));
        if (r.getImages() == null || r.getImages().isEmpty()) {
            throw new IllegalStateException("the image provider returned no image");
        }
        var img = r.getImages().get(0);
        String b64 = img.getB64Json() != null ? img.getB64Json() : downloadBase64(img.getUrl());
        Map<String, Object> item = new LinkedHashMap<>();
        item.put("id", newId("ig_"));
        item.put("type", "image_generation_call");
        item.put("status", "completed");
        item.put("background", tool.get("background") instanceof String b && !"auto".equals(b) ? b : "opaque");
        item.put("output_format", tool.get("output_format") instanceof String f ? f : "png");
        item.put("quality", tool.get("quality") instanceof String q && !"auto".equals(q) ? q : "medium");
        item.put("size", tool.get("size") instanceof String z && !"auto".equals(z) ? z : "1024x1024");
        item.put("revised_prompt", img.getRevisedPrompt() != null ? img.getRevisedPrompt() : prompt);
        item.put("result", b64);
        return item;
    }

    private static String downloadBase64(String url) {
        if (url == null) {
            throw new IllegalStateException("the image provider returned neither base64 data nor a url");
        }
        try {
            var http = java.net.http.HttpClient.newBuilder().followRedirects(java.net.http.HttpClient.Redirect.NORMAL)
                    .connectTimeout(java.time.Duration.ofSeconds(10)).build();
            var resp = http.send(java.net.http.HttpRequest.newBuilder(java.net.URI.create(url))
                    .timeout(java.time.Duration.ofSeconds(60)).build(), java.net.http.HttpResponse.BodyHandlers.ofByteArray());
            return java.util.Base64.getEncoder().encodeToString(resp.body());
        } catch (java.io.IOException | InterruptedException | IllegalArgumentException e) {
            throw new IllegalStateException("could not download the generated image: " + e.getMessage(), e);
        }
    }

    /**
     * {@code stream} with {@code file_search}: the search events come as the search runs, then call 2 streams through
     * {@link #sse} as the model sends its text. Call 1 is not streamed, as in the blocking loop.
     */
    private Flux<ServerSentEvent<String>> fileSearchStream(Map<String, Object> body, Map<String, Object> chatBody,
            LlmChatRequest req, Map<String, String> headers, String respId, Saver saver) {
        return Flux.create(sink -> reactor.core.scheduler.Schedulers.boundedElastic().schedule(() -> {
            int[] seq = {0};
            try {
                streamFileSearch(sink, seq, body, chatBody, req, headers, respId, saver);
            } catch (Exception e) {
                LlmErrorCode code = e instanceof LlmException le ? le.getErrorCode() : LlmErrorCode.LLM_INTERNAL_ERROR;
                sink.next(ev(seq, "error", fields("code", OpenAiErrors.codeOf(code), "message", String.valueOf(e.getMessage()),
                        "param", null)));
            } finally {
                sink.complete();
            }
        }), reactor.core.publisher.FluxSink.OverflowStrategy.BUFFER);
    }

    private void streamFileSearch(reactor.core.publisher.FluxSink<ServerSentEvent<String>> sink, int[] seq,
            Map<String, Object> body, Map<String, Object> chatBody, LlmChatRequest req, Map<String, String> headers,
            String respId, Saver saver) {
        String requested = String.valueOf(body.get("model"));
        long created = System.currentTimeMillis() / 1000;
        Map<String, Object> started = response(body, respId, requested, created, "in_progress", null, List.of(), null);
        sink.next(ev(seq, "response.created", Map.of("response", started)));
        sink.next(ev(seq, "response.in_progress", Map.of("response", started)));
        LlmChatResponse first = gateway.chat(req);
        List<LlmToolCall> fsCalls = fileSearchCalls(first, body);
        String fsId = newId("fs_");
        Map<String, Object> pending = fileSearchItem(fsId, List.of(), List.of(), false);
        pending.put("status", "in_progress");
        sink.next(ev(seq, "response.output_item.added", fields("output_index", 0, "item", pending)));
        sink.next(ev(seq, "response.file_search_call.in_progress", fields("item_id", fsId, "output_index", 0)));
        sink.next(ev(seq, "response.file_search_call.searching", fields("item_id", fsId, "output_index", 0)));
        List<String> queries = new ArrayList<>();
        List<com.llmate.rag.LlmRagService.Hit> hits = new ArrayList<>();
        Map<String, Object> answerChat = null;
        if (fsCalls.isEmpty()) {
            queries.addAll(fallbackQueries(body));
        } else {
            FsSearch search = searchAll(fsCalls, chatBody, fallbackQuery(body));
            queries.addAll(search.queries());
            hits.addAll(search.hits());
            answerChat = answerRequest(chatBody, search.messages());
        }
        Map<String, Object> fs = fileSearchItem(fsId, queries, hits, withResults(body));
        sink.next(ev(seq, "response.file_search_call.completed", fields("item_id", fsId, "output_index", 0)));
        sink.next(ev(seq, "response.output_item.done", fields("output_index", 0, "item", fs)));
        if (answerChat == null) {
            // no search ran (no file_search call, or max_tool_calls 0): the first round's text is the answer
            Map<String, Object> msg = messageItem(newId("msg_"), answerText(first), "completed");
            List<ServerSentEvent<String>> items = new ArrayList<>();
            itemEvents(items, seq, msg, 1);
            items.forEach(sink::next);
            List<Map<String, Object>> output = List.of(fs, msg);
            Map<String, Object> resp = response(body, respId, first.getModel(), seconds(first), "completed", null, output,
                    first.getUsage());
            saver.save(resp, answerOf(output));
            sink.next(ev(seq, "response.completed", Map.of("response", resp)));
            return;
        }
        Flux<LlmStreamChunk> chunks = gateway.chatStreamPlan(OpenAiController.toChatRequest(answerChat, headers)).flux();
        for (ServerSentEvent<String> e : sse(chunks, body, requested, respId, saver, seq, 1, List.of(fs), false,
                fileCitations(hits, 0)).toIterable()) {
            sink.next(e);
        }
    }

    /** The file_search function calls of the first round, up to max_tool_calls: the further ones are not searched. */
    private List<LlmToolCall> fileSearchCalls(LlmChatResponse first, Map<String, Object> body) {
        return namedCalls(first, FILE_SEARCH_FN, body);
    }

    private List<LlmToolCall> namedCalls(LlmChatResponse first, String fn, Map<String, Object> body) {
        LlmMessage m1 = first.getChoices() == null || first.getChoices().isEmpty() ? null : first.getChoices().get(0).getMessage();
        List<LlmToolCall> calls = m1 == null || !m1.hasToolCalls() ? List.of()
                : m1.getToolCalls().stream().filter(c -> fn.equals(c.name())).toList();
        Integer cap = maxToolCalls(body);
        return cap != null && calls.size() > cap ? calls.subList(0, cap) : calls;
    }

    /** The queries of a file_search that made no call: the input text, unless max_tool_calls is 0 (then none). */
    private List<String> fallbackQueries(Map<String, Object> body) {
        Integer cap = maxToolCalls(body);
        return cap == null || cap > 0 ? List.of(fallbackQuery(body)) : List.of();
    }

    private static String fallbackQuery(Map<String, Object> body) {
        return body.get("input") instanceof String s ? s : "";
    }

    private static boolean withResults(Map<String, Object> body) {
        return body.get("include") instanceof List<?> inc && inc.contains("file_search_call.results");
    }

    /** The text of a round's first choice, or empty. */
    private static String answerText(LlmChatResponse r) {
        return r.getChoices() == null || r.getChoices().isEmpty() || r.getChoices().get(0).getMessage() == null
                || r.getChoices().get(0).getMessage().getContent() == null ? "" : r.getChoices().get(0).getMessage().getContent();
    }

    /** The searches of the calls, in order: each call's queries run on the RAG store and its hits go back as the call's output. */
    @SuppressWarnings("unchecked")
    private FsSearch searchAll(List<LlmToolCall> fsCalls, Map<String, Object> chatBody, String fallbackQuery) {
        List<String> queries = new ArrayList<>();
        List<com.llmate.rag.LlmRagService.Hit> hits = new ArrayList<>();
        List<Map<String, Object>> messages = new ArrayList<>((List<Map<String, Object>>) chatBody.get("messages"));
        for (LlmToolCall c : fsCalls) {
            List<String> qs = new ArrayList<>();
            try {
                Map<String, Object> args = MAPPER.readValue(c.arguments() == null ? "{}" : c.arguments(), Map.class);
                if (args.get("queries") instanceof List<?> l) {
                    l.forEach(q -> qs.add(String.valueOf(q)));
                } else if (args.get("queries") != null) {
                    qs.add(String.valueOf(args.get("queries")));
                } else if (args.get("query") != null) {
                    qs.add(String.valueOf(args.get("query")));
                }
            } catch (Exception e) {
                // malformed arguments: fall back to the input text
            }
            if (qs.isEmpty()) {
                qs.add(fallbackQuery);
            }
            List<com.llmate.rag.LlmRagService.Hit> callHits = new ArrayList<>();
            qs.forEach(q -> callHits.addAll(rag.search(q)));
            queries.addAll(qs);
            hits.addAll(callHits);
            Map<String, Object> call = new LinkedHashMap<>();
            call.put("type", "function_call");
            call.put("call_id", c.id());
            call.put("name", c.name());
            call.put("arguments", c.arguments());
            addItem(messages, call);
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("type", "function_call_output");
            out.put("call_id", c.id());
            out.put("output", searchOutput(callHits));
            addItem(messages, out);
        }
        return new FsSearch(queries, hits, messages);
    }

    /** Call 2 of file_search: the chat body without its tools, with the calls and their search outputs as messages. */
    private static Map<String, Object> answerRequest(Map<String, Object> chatBody, List<Map<String, Object>> messages) {
        Map<String, Object> chat2 = new LinkedHashMap<>(chatBody);
        chat2.remove("tools");
        chat2.remove("tool_choice");
        chat2.put("messages", messages);
        return chat2;
    }

    /** The searches of a file_search: the queries run, the hits found, and the messages of the answer request. */
    private record FsSearch(List<String> queries, List<com.llmate.rag.LlmRagService.Hit> hits, List<Map<String, Object>> messages) {
    }

    /** The {@code file_search_call} item; {@code results} only when asked for. */
    private static Map<String, Object> fileSearchItem(String id, List<String> queries,
            List<com.llmate.rag.LlmRagService.Hit> hits, boolean withResults) {
        Map<String, Object> fs = new LinkedHashMap<>();
        fs.put("id", id);
        fs.put("type", "file_search_call");
        fs.put("status", "completed");
        fs.put("queries", queries);
        fs.put("results", withResults ? hits.stream().map(h -> {
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("file_id", h.chunk().documentId());
            r.put("filename", h.chunk().title() == null ? "" : h.chunk().title());
            r.put("score", h.score());
            r.put("text", h.chunk().content());
            return r;
        }).toList() : null);
        return fs;
    }

    /** One {@code file_citation} per document of the hits, at {@code index} (the end of the answer text). */
    private static List<Map<String, Object>> fileCitations(List<com.llmate.rag.LlmRagService.Hit> hits, int index) {
        List<Map<String, Object>> annotations = new ArrayList<>();
        Set<String> seen = new java.util.HashSet<>();
        for (var h : hits) {
            if (seen.add(h.chunk().documentId())) {
                Map<String, Object> a = new LinkedHashMap<>();
                a.put("type", "file_citation");
                a.put("index", index);
                a.put("file_id", h.chunk().documentId());
                a.put("filename", h.chunk().title() == null ? "" : h.chunk().title());
                annotations.add(a);
            }
        }
        return annotations;
    }

    private record McpBinding(com.llmate.mcp.McpClient client, String tool, String label, boolean approval) {
    }

    /**
     * Whether a tool needs the client's approval, from the {@code require_approval} of its {@code mcp} tool: {@code "always"}
     * (the default when absent) asks for every tool, {@code "never"} for none; the object form {@code {"never":{"tool_names":[..]}}}
     * (optionally with {@code "always"}) exempts the listed tools, every other tool asks as by default.
     */
    static boolean needsApproval(Object requireApproval, String tool) {
        if (requireApproval instanceof String s) {
            return !"never".equals(s);
        }
        if (requireApproval instanceof Map<?, ?> m) {
            return !listedIn(m.get("never"), tool);
        }
        return true;
    }

    private static boolean listedIn(Object rule, String tool) {
        return rule instanceof Map<?, ?> r && r.get("tool_names") instanceof List<?> names && names.contains(tool);
    }

    /** {@code require_approval} values the gateway understands: "always", "never", or an object with those keys only. */
    static boolean validRequireApproval(Object ra) {
        return ra == null || "always".equals(ra) || "never".equals(ra)
                || (ra instanceof Map<?, ?> m && m.keySet().stream().allMatch(k -> "always".equals(k) || "never".equals(k)));
    }

    /** An answer to a pending {@code mcp_approval_request}: the call runs when approved, else the model is told it was refused. */
    private record Decision(LlmToolCall call, boolean approved) {
    }

    /**
     * The {@code mcp_approval_response} input items of the request, answered against the calls the previous turn left pending
     * ({@link #pendingApprovals}). Every pending request must be answered; an answer to anything else is a 400.
     */
    static List<Decision> decisions(Map<String, Object> body, List<Map<String, Object>> history) {
        List<Map<String, Object>> answers = new ArrayList<>();
        if (body.get("input") instanceof List<?> l) {
            for (Object o : l) {
                if (o instanceof Map<?, ?> m && "mcp_approval_response".equals(m.get("type"))) {
                    answers.add(castMap(m));
                }
            }
        }
        if (answers.isEmpty()) {
            if (!pendingApprovals(history).isEmpty()) {
                throw new OpenAiController.OpenAiBadRequest("the previous response waits for mcp_approval_response items for its"
                        + " mcp_approval_request items", "input", "invalid_value");
            }
            return List.of();
        }
        if (!hasMcp(body)) {
            throw new OpenAiController.OpenAiBadRequest("'mcp_approval_response' needs the 'mcp' tools of the request", "input",
                    "unsupported_parameter");
        }
        Map<String, LlmToolCall> pending = pendingApprovals(history);
        List<Decision> out = new ArrayList<>();
        Set<String> answered = new java.util.HashSet<>();
        for (Map<String, Object> a : answers) {
            String id = String.valueOf(a.get("approval_request_id"));
            if (!(a.get("approve") instanceof Boolean approve)) {
                throw new OpenAiController.OpenAiBadRequest("mcp_approval_response needs a boolean 'approve'", "input", "invalid_value");
            }
            if (!pending.containsKey(id) || !answered.add(id)) {
                throw new OpenAiController.OpenAiBadRequest("no pending mcp approval request '" + id + "'", "input", "invalid_value");
            }
            out.add(new Decision(pending.get(id), approve));
        }
        if (answered.size() != pending.size()) {
            throw new OpenAiController.OpenAiBadRequest("every pending mcp approval request needs an mcp_approval_response",
                    "input", "invalid_value");
        }
        return out;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> castMap(Map<?, ?> m) {
        return (Map<String, Object>) m;
    }

    /**
     * The calls the previous turn stopped for approval: the tool calls of its last message whose ids are approval request ids
     * ({@code mcpr_…}). Keyed by that id.
     */
    @SuppressWarnings("unchecked")
    static Map<String, LlmToolCall> pendingApprovals(List<Map<String, Object>> history) {
        Map<String, LlmToolCall> out = new LinkedHashMap<>();
        Map<String, Object> last = history.isEmpty() ? null : history.get(history.size() - 1);
        if (last != null && "assistant".equals(last.get("role")) && last.get("tool_calls") instanceof List<?> tcs) {
            for (Object o : tcs) {
                Map<String, Object> tc = (Map<String, Object>) o;
                String id = String.valueOf(tc.get("id"));
                if (id.startsWith("mcpr_")) {
                    Map<String, Object> fn = (Map<String, Object>) tc.get("function");
                    out.put(id, new LlmToolCall(id, String.valueOf(fn.get("name")), String.valueOf(fn.get("arguments"))));
                }
            }
        }
        return out;
    }

    /** An {@code mcp_approval_request} item: the gateway did not run this call, the client must approve it. */
    private Map<String, Object> approvalRequest(String id, McpBinding b, LlmToolCall c) {
        Map<String, Object> item = new LinkedHashMap<>();
        item.put("id", id);
        item.put("type", "mcp_approval_request");
        item.put("server_label", b.label());
        item.put("name", b.tool());
        item.put("arguments", c.arguments() == null ? "{}" : c.arguments());
        // the name the model called (server name + tool): a conversation replays the pending call under it (LLMate_work-4t4)
        item.put("llmate_call_name", b.client().name() + "__" + b.tool());
        return item;
    }

    /**
     * Answers to the approval requests of the previous turn: approved calls run (their {@code mcp_call} items go to {@code emit}),
     * refused ones are reported as refused. Their tool messages join the chat body, so the stored transcript keeps the exchange.
     */
    private static void applyDecisions(List<Decision> decisions, Map<String, McpBinding> bindings, Map<String, Object> chatBody,
            java.util.function.Consumer<Map<String, Object>> emit) {
        List<Map<String, Object>> sent = new ArrayList<>((List<Map<String, Object>>) chatBody.get("messages"));
        List<LlmToolCall> auto = decisions.isEmpty() ? List.of() : autoPending(sent, bindings);
        for (Decision d : decisions) {
            McpBinding b = bindings.get(d.call().name());
            String result;
            if (!d.approved()) {
                result = "The tool call was refused by the client and was not run.";
            } else if (b == null) {
                result = "Error: the tool is not offered by this request.";
            } else {
                ToolRun run = runTool(b, d.call());
                emit.accept(mcpCallItem(b, d.call(), run));
                result = run.text();
            }
            Map<String, Object> tool = msg("tool", result);
            tool.put("tool_call_id", d.call().id());
            sent.add(tool);
        }
        for (LlmToolCall c : auto) {
            // the auto-approved calls left pending with the approval items: they run now, as the approved ones do
            McpBinding b = bindings.get(c.name());
            ToolRun run = runTool(b, c);
            emit.accept(mcpCallItem(b, c, run));
            Map<String, Object> tool = msg("tool", run.text());
            tool.put("tool_call_id", c.id());
            sent.add(tool);
        }
        chatBody.put("messages", sent);
    }

    /**
     * The auto-approved MCP calls the previous turn left pending with its approval requests: the tool calls of its last message
     * that are neither {@code mcpr_} ids nor the model's own calls (their names are bound to a tool that needs no approval).
     */
    @SuppressWarnings("unchecked")
    private static List<LlmToolCall> autoPending(List<Map<String, Object>> messages, Map<String, McpBinding> bindings) {
        List<LlmToolCall> out = new ArrayList<>();
        Map<String, Object> last = messages.isEmpty() ? null : messages.get(messages.size() - 1);
        if (last != null && "assistant".equals(last.get("role")) && last.get("tool_calls") instanceof List<?> tcs) {
            for (Object o : tcs) {
                Map<String, Object> tc = (Map<String, Object>) o;
                String id = String.valueOf(tc.get("id"));
                Map<String, Object> fn = (Map<String, Object>) tc.get("function");
                String name = String.valueOf(fn.get("name"));
                McpBinding b = bindings.get(name);
                if (!id.startsWith("mcpr_") && b != null && !b.approval()) {
                    out.add(new LlmToolCall(id, name, String.valueOf(fn.get("arguments"))));
                }
            }
        }
        return out;
    }

    /**
     * {@code stream} with {@code mcp} tools: the events come as they happen. Each model round streams through {@link #sse}
     * with its {@code response.completed} held back, since the round may call tools. MCP calls are taken out of the streamed
     * chunks: a round that makes them is not final, so its streamed items stay, the calls run (their items are streamed) and
     * the next round starts. A round without MCP calls, or with the model's own function calls (as in the blocking loop),
     * ends the stream with {@code response.completed}. A gated call ends it with its {@code mcp_approval_request} items.
     */
    private Flux<ServerSentEvent<String>> mcpStream(McpSetup setup, Map<String, Object> body, Map<String, Object> chatBody,
            Map<String, String> headers, String respId, Saver saver, List<Decision> decisions) {
        return Flux.create(sink -> reactor.core.scheduler.Schedulers.boundedElastic().schedule(() -> {
            int[] seq = {0};
            try {
                streamRounds(sink, seq, setup, body, chatBody, headers, respId, saver, decisions);
            } catch (Exception e) {
                LlmErrorCode code = e instanceof LlmException le ? le.getErrorCode() : LlmErrorCode.LLM_INTERNAL_ERROR;
                sink.next(ev(seq, "error", fields("code", OpenAiErrors.codeOf(code), "message", String.valueOf(e.getMessage()),
                        "param", null)));
            } finally {
                sink.complete();
            }
        }), reactor.core.publisher.FluxSink.OverflowStrategy.BUFFER);
    }

    @SuppressWarnings("unchecked")
    private void streamRounds(reactor.core.publisher.FluxSink<ServerSentEvent<String>> sink, int[] seq, McpSetup setup,
            Map<String, Object> body, Map<String, Object> chatBody, Map<String, String> headers, String respId, Saver saver,
            List<Decision> decisions) {
        String requested = String.valueOf(body.get("model"));
        long created = System.currentTimeMillis() / 1000;
        Map<String, Object> started = response(body, respId, requested, created, "in_progress", null, List.of(), null);
        sink.next(ev(seq, "response.created", Map.of("response", started)));
        sink.next(ev(seq, "response.in_progress", Map.of("response", started)));
        List<Map<String, Object>> output = new ArrayList<>();
        java.util.function.Consumer<Map<String, Object>> emit = item -> {
            List<ServerSentEvent<String>> evs = new ArrayList<>();
            itemEvents(evs, seq, item, output.size());
            output.add(item);
            evs.forEach(sink::next);
        };
        setup.listed().forEach(emit);
        applyDecisions(decisions, setup.bindings(), chatBody, emit);
        Map<String, Object> chat = new LinkedHashMap<>(chatBody);
        chat.put("tools", setup.fnTools());
        List<Map<String, Object>> messages = new ArrayList<>((List<Map<String, Object>>) chatBody.get("messages"));
        int max = Math.max(1, mcp.maxRounds());
        Integer cap = maxToolCalls(body);
        int executed = 0;
        for (int round = 1; round <= max; round++) {
            chat.put("messages", messages);
            if (round == max) {
                chat.remove("tools");
                chat.remove("tool_choice");
            }
            LlmChatRequest req = OpenAiController.toChatRequest(chat, headers);
            List<LlmToolCall> mcpCalls = new ArrayList<>();
            Flux<LlmStreamChunk> chunks = gateway.chatStreamPlan(req).flux()
                    .map(c -> {
                        takeMcpCalls(c, setup.bindings(), mcpCalls);
                        return c;
                    });
            int before = output.size();
            Map<String, Object>[] fin = new Map[1];
            Saver capture = (resp, answer) -> fin[0] = resp;
            boolean failed = false;
            for (ServerSentEvent<String> e : sse(chunks, body, requested, respId, capture, seq, before, output, false, List.of()).toIterable()) {
                if ("response.completed".equals(e.event()) || "response.incomplete".equals(e.event())) {
                    continue;
                }
                failed |= "error".equals(e.event());
                sink.next(e);
            }
            if (failed || fin[0] == null) {
                return;
            }
            List<Map<String, Object>> roundOutput = new ArrayList<>((List<Map<String, Object>>) fin[0].get("output"));
            List<Map<String, Object>> roundItems = roundOutput.subList(before, roundOutput.size());
            boolean ownCalls = roundItems.stream()
                    .anyMatch(i -> "function_call".equals(i.get("type")) || "custom_tool_call".equals(i.get("type")) || isShellCall(i)
                            || "tool_search_call".equals(i.get("type")));
            // a gated call wins over the model's own calls of the round, as in the blocking loop (it must not be dropped)
            boolean gated = mcpCalls.stream().anyMatch(c -> setup.bindings().get(c.name()).approval());
            if (mcpCalls.isEmpty() || (!gated && (ownCalls || (cap != null && executed >= cap)))) {
                Map<String, Object> done = fin[0];
                if (!gated && !mcpCalls.isEmpty()) {
                    // the model's own calls end the round for the client; the auto-approved MCP calls of the round run now (as
                    // in the blocking loop), so they are not dropped. Their mcp_call items are streamed after the round's items.
                    output.clear();
                    output.addAll(roundOutput); // the emitted items get the output indexes of the round
                    for (LlmToolCall c : mcpCalls) {
                        if (cap != null && executed >= cap) {
                            break;
                        }
                        executed++;
                        McpBinding b = setup.bindings().get(c.name());
                        emit.accept(mcpCallItem(b, c, runTool(b, c)));
                    }
                    done = new LinkedHashMap<>(fin[0]);
                    done.put("output", new ArrayList<>(output));
                }
                sink.next(finalEvent(seq, done));
                saver.save(done, answerOf(roundOutput));
                return;
            }
            List<LlmToolCall> own = callsOf(roundItems); // before the placeholder removal below shifts roundItems
            String said = String.valueOf(answerOf(roundItems).get("content"));
            if (roundItems.size() == 1 && "message".equals(roundItems.get(0).get("type")) && said.isEmpty()) {
                // the empty placeholder of a round without text: nothing was streamed for it, so it is not kept
                roundOutput.remove(before);
            }
            output.clear();
            output.addAll(roundOutput);
            if (gated) {
                // require_approval: the gated calls wait for the client, as in the blocking loop; the model's own calls of the
                // round are answered by the client too, so the stored pending answer keeps them with the approval requests
                List<LlmToolCall> asked = new ArrayList<>(own);
                for (LlmToolCall c : mcpCalls) {
                    McpBinding b = setup.bindings().get(c.name());
                    if (b.approval()) {
                        String rid = newId("mcpr_");
                        emit.accept(approvalRequest(rid, b, c));
                        asked.add(new LlmToolCall(rid, c.name(), c.arguments()));
                    } else {
                        asked.add(c); // auto-approved: left pending with the approval items, runs with the answer
                    }
                }
                Map<String, Object> resp = new LinkedHashMap<>(fin[0]);
                resp.put("output", new ArrayList<>(output));
                sink.next(ev(seq, "response.completed", Map.of("response", resp)));
                saver.save(resp, assistantMessage(said, asked));
                return;
            }
            for (LlmToolCall c : mcpCalls) {
                if (cap != null && executed >= cap) {
                    break;
                }
                executed++;
                McpBinding b = setup.bindings().get(c.name());
                ToolRun run = runTool(b, c);
                emit.accept(mcpCallItem(b, c, run));
                Map<String, Object> fc = new LinkedHashMap<>();
                fc.put("type", "function_call");
                fc.put("call_id", c.id());
                fc.put("name", c.name());
                fc.put("arguments", c.arguments());
                addItem(messages, fc);
                Map<String, Object> out = new LinkedHashMap<>();
                out.put("type", "function_call_output");
                out.put("call_id", c.id());
                out.put("output", run.text());
                addItem(messages, out);
            }
        }
        // not reached: the last round has no tools, so it cannot call one
        Map<String, Object> resp = response(body, respId, requested, created, "completed", null, output, null);
        sink.next(ev(seq, "response.completed", Map.of("response", resp)));
        saver.save(resp, answerOf(output));
    }

    /** Takes the MCP tool calls out of a streamed chunk into {@code into}; the other calls stay on the chunk. */
    private static void takeMcpCalls(LlmStreamChunk c, Map<String, McpBinding> bindings, List<LlmToolCall> into) {
        if (c.getToolCalls() == null) {
            return;
        }
        List<LlmToolCall> rest = new ArrayList<>();
        for (LlmToolCall t : c.getToolCalls()) {
            if (bindings.containsKey(t.name())) {
                into.add(t);
            } else {
                rest.add(t);
            }
        }
        c.setToolCalls(rest.isEmpty() ? null : rest);
    }

    /** The outcome of one MCP tool call: the text the model gets, and the error text when the call failed. */
    private record ToolRun(String text, String error) {
    }

    private static ToolRun runTool(McpBinding b, LlmToolCall c) {
        try {
            Map<String, Object> args = c.arguments() == null || c.arguments().isBlank() ? Map.of()
                    : MAPPER.readValue(c.arguments(), Map.class);
            var res = b.client().callTool(b.tool(), args);
            return new ToolRun(res.text(), res.error() ? res.text() : null);
        } catch (Exception e) {
            String error = String.valueOf(e.getMessage());
            return new ToolRun("Error: " + error, error);
        }
    }

    /** The {@code mcp_call} output item of a call that ran. */
    private static Map<String, Object> mcpCallItem(McpBinding b, LlmToolCall c, ToolRun run) {
        Map<String, Object> item = new LinkedHashMap<>();
        item.put("id", newId("mcp_"));
        item.put("type", "mcp_call");
        item.put("server_label", b.label());
        item.put("name", b.tool());
        item.put("arguments", c.arguments() == null ? "{}" : c.arguments());
        item.put("output", run.error() == null ? run.text() : null);
        item.put("error", run.error());
        return item;
    }

    /** One request's {@code mcp} tools: the bindings by function name, the function tools offered, the list_tools items. */
    private record McpSetup(Map<String, McpBinding> bindings, List<Map<String, Object>> fnTools, List<Map<String, Object>> listed) {
    }

    @SuppressWarnings("unchecked")
    private McpSetup mcpSetup(Map<String, Object> body, Map<String, Object> chatBody) {
        List<Map<String, Object>> output = new ArrayList<>();
        Map<String, McpBinding> bindings = new LinkedHashMap<>();
        List<Map<String, Object>> fnTools = new ArrayList<>();
        if (chatBody.get("tools") instanceof List<?> l) {
            l.forEach(t -> fnTools.add((Map<String, Object>) t));
        }
        for (Object o : (List<?>) body.get("tools")) {
            Map<String, Object> t = (Map<String, Object>) o;
            if (!"mcp".equals(t.get("type"))) {
                continue;
            }
            Object ra = t.get("require_approval");
            if (!validRequireApproval(ra)) {
                throw new OpenAiController.OpenAiBadRequest("mcp require_approval must be 'always', 'never' or an object with 'always' / 'never'",
                        "tools", "unsupported_value");
            }
            String url = String.valueOf(t.get("server_url"));
            List<com.llmate.mcp.McpClient> targets = new ArrayList<>();
            if (url.equals("llmate_mcp")) {
                targets.addAll(mcp.servers().values());
            } else if (url.startsWith("llmate_mcp/") && mcp.servers().containsKey(url.substring("llmate_mcp/".length()))) {
                targets.add(mcp.servers().get(url.substring("llmate_mcp/".length())));
            } else {
                throw new OpenAiController.OpenAiBadRequest("mcp server_url must be 'llmate_mcp' or 'llmate_mcp/<name>' of a configured server",
                        "tools", "invalid_value");
            }
            Object at = t.get("allowed_tools");
            if (at instanceof Map<?, ?> am) {
                at = am.get("tool_names");
            }
            Set<String> allowed = at instanceof List<?> al ? new java.util.HashSet<>(al.stream().map(String::valueOf).toList()) : null;
            Map<String, String> extra = toolHeaders(t);
            for (var target : targets) {
                var client = extra.isEmpty() ? target : target.withExtraHeaders(extra);
                String label = t.get("server_label") instanceof String s && targets.size() == 1 ? s : client.name();
                List<Map<String, Object>> listed = new ArrayList<>();
                for (var tool : client.listTools()) {
                    if (allowed != null && !allowed.contains(tool.name())) {
                        continue;
                    }
                    String fn = client.name() + "__" + tool.name();
                    bindings.put(fn, new McpBinding(client, tool.name(), label, needsApproval(ra, tool.name())));
                    Map<String, Object> f = new LinkedHashMap<>();
                    f.put("name", fn);
                    if (tool.description() != null) {
                        f.put("description", tool.description());
                    }
                    f.put("parameters", tool.inputSchema());
                    fnTools.add(Map.of("type", "function", "function", f));
                    Map<String, Object> d = new LinkedHashMap<>();
                    d.put("name", tool.name());
                    d.put("description", tool.description());
                    d.put("input_schema", tool.inputSchema());
                    listed.add(d);
                }
                Map<String, Object> li = new LinkedHashMap<>();
                li.put("id", newId("mcpl_"));
                li.put("type", "mcp_list_tools");
                li.put("server_label", label);
                li.put("tools", listed);
                output.add(li);
            }
        }
        return new McpSetup(bindings, fnTools, output);
    }

    /**
     * Gateway-executed {@code mcp} tools (LiteLLM {@code litellm_proxy_mcp_handler}): the tools of the selected servers are offered
     * as functions {@code <server>__<tool>}; calls to them are run here and fed back until the model answers (at most
     * {@code llmate.mcp.max-rounds} model calls). Output: {@code mcp_list_tools} per server, {@code mcp_call} per call, then the
     * answer. A call to a tool whose {@code require_approval} asks for approval is not run: the round ends the response with
     * {@code mcp_approval_request} items (the model's own function calls of that round are returned too). The next request
     * answers them with {@code mcp_approval_response} items: approved calls run first (their {@code mcp_call} items come
     * first in the output), refused ones are reported to the model as refused, then the model is called. Usage is that of
     * the last model call.
     */
    @SuppressWarnings("unchecked")
    private ResponseEntity<Object> mcpLoop(Map<String, Object> body, Map<String, Object> chatBody, Map<String, String> headers,
            String respId, Saver saver, List<Decision> decisions) {
        McpSetup setup = mcpSetup(body, chatBody);
        List<Map<String, Object>> output = setup.listed();
        Map<String, McpBinding> bindings = setup.bindings();
        Map<String, Object> chat = new LinkedHashMap<>(chatBody);
        chat.put("tools", setup.fnTools());
        applyDecisions(decisions, bindings, chatBody, output::add);
        List<Map<String, Object>> messages = new ArrayList<>((List<Map<String, Object>>) chatBody.get("messages"));
        LlmChatResponse r = null;
        Map<String, Object> answer = null;
        int max = Math.max(1, mcp.maxRounds());
        Integer cap = maxToolCalls(body);
        int executed = 0;
        for (int round = 1; round <= max; round++) {
            chat.put("messages", messages);
            if (round == max) {
                chat.remove("tools");
                chat.remove("tool_choice");
            }
            r = gateway.chat(OpenAiController.toChatRequest(chat, headers));
            LlmMessage m = r.getChoices() == null || r.getChoices().isEmpty() ? null : r.getChoices().get(0).getMessage();
            List<LlmToolCall> calls = m == null || !m.hasToolCalls() ? List.of() : m.getToolCalls();
            List<LlmToolCall> gated = calls.stream().filter(c -> bindings.containsKey(c.name()) && bindings.get(c.name()).approval())
                    .toList();
            if (!gated.isEmpty()) {
                // require_approval: none of this round's calls runs; the approval requests end the response. The stored turn
                // keeps the calls as pending tool calls named by their request ids, which the next request answers.
                String said = m == null || m.getContent() == null ? "" : m.getContent();
                List<LlmToolCall> own = calls.stream().filter(c -> !bindings.containsKey(c.name())).toList();
                if (!own.isEmpty()) {
                    output.addAll(items(said, own, customToolNames(body)));
                }
                List<LlmToolCall> asked = new ArrayList<>(own);
                for (LlmToolCall c : calls) {
                    McpBinding b = bindings.get(c.name());
                    if (b == null) {
                        continue; // the model's own calls are in asked already
                    }
                    if (b.approval()) {
                        String rid = newId("mcpr_");
                        output.add(approvalRequest(rid, b, c));
                        asked.add(new LlmToolCall(rid, c.name(), c.arguments()));
                    } else {
                        asked.add(c); // auto-approved: left pending with the approval items, runs with the answer
                    }
                }
                answer = assistantMessage(said, asked);
                break;
            }
            if (calls.isEmpty() || calls.stream().anyMatch(c -> !bindings.containsKey(c.name()))) {
                // the model's own calls end the round for the client; the auto-approved MCP calls of the same round run now
                // (as on the approval path), so they are not silently dropped
                for (LlmToolCall c : calls) {
                    McpBinding b = bindings.get(c.name());
                    if (b == null || (cap != null && executed >= cap)) {
                        continue;
                    }
                    executed++;
                    output.add(mcpCallItem(b, c, runTool(b, c)));
                }
                List<LlmToolCall> own = calls.stream().filter(c -> !bindings.containsKey(c.name())).toList();
                output.addAll(items(m == null || m.getContent() == null ? "" : m.getContent(), own, customToolNames(body)));
                break;
            }
            if (cap != null && executed >= cap) {
                // max_tool_calls reached: the further calls the model asks for are ignored and the answer ends here
                output.addAll(items(m == null || m.getContent() == null ? "" : m.getContent(), List.of(), customToolNames(body)));
                break;
            }
            for (LlmToolCall c : calls) {
                if (cap != null && executed >= cap) {
                    break;
                }
                executed++;
                McpBinding b = bindings.get(c.name());
                ToolRun run = runTool(b, c);
                output.add(mcpCallItem(b, c, run));
                Map<String, Object> fc = new LinkedHashMap<>();
                fc.put("type", "function_call");
                fc.put("call_id", c.id());
                fc.put("name", c.name());
                fc.put("arguments", c.arguments());
                addItem(messages, fc);
                Map<String, Object> out = new LinkedHashMap<>();
                out.put("type", "function_call_output");
                out.put("call_id", c.id());
                out.put("output", run.text());
                addItem(messages, out);
            }
        }
        Map<String, Object> resp = response(body, respId, r.getModel(), seconds(r), "completed", null, output, r.getUsage());
        saver.save(resp, answer != null ? answer : answerOf(output));
        return OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, r.getServedBy())
                .contentType(MediaType.APPLICATION_JSON).<Object>body(resp);
    }

    /**
     * Blocking chat call. With {@code truncation:"auto"}, a CONTEXT_WINDOW_EXCEEDED refusal drops the oldest non-system item
     * and retries, until the prompt fits or nothing older is left to drop (then the refusal is raised, as with "disabled").
     */
    private LlmChatResponse chatFitting(LlmChatRequest req, boolean truncate) {
        while (true) {
            try {
                return gateway.chat(req);
            } catch (LlmException e) {
                if (!truncate || e.failureKind() != com.llmate.exception.LlmFailureKind.CONTEXT_WINDOW_EXCEEDED || !dropOldest(req)) {
                    throw e;
                }
            }
        }
    }

    /** Streaming counterpart of {@link #chatFitting}: the refusal comes out of the stream plan, before any token is sent. */
    private Mono<LlmGateway.StreamPlan> planFitting(LlmChatRequest req, boolean truncate) {
        return Mono.defer(() -> gateway.chatStreamPlanAsync(req)).onErrorResume(LlmException.class, e ->
                truncate && e.failureKind() == com.llmate.exception.LlmFailureKind.CONTEXT_WINDOW_EXCEEDED && dropOldest(req)
                        ? planFitting(req, true) : Mono.error(e));
    }

    /**
     * Drops the oldest non-system message of {@code req}, with the tool results of a dropped call; the newest message is kept.
     * @return false when there is nothing older to drop
     */
    private static boolean dropOldest(LlmChatRequest req) {
        List<LlmMessage> msgs = new ArrayList<>(req.getMessages());
        for (int i = 0; i < msgs.size() - 1; i++) {
            LlmMessage m = msgs.get(i);
            if (m.getRole() == MessageRole.SYSTEM) {
                continue;
            }
            int end = i + 1;
            if (m.hasToolCalls()) {
                while (end < msgs.size() - 1 && msgs.get(end).getRole() == MessageRole.TOOL) {
                    end++;
                }
            }
            msgs.subList(i, end).clear();
            req.setMessages(msgs);
            return true;
        }
        return false;
    }

    /** {@code max_tool_calls}: the cap on built-in tool calls executed in one response, or null when absent. */
    static Integer maxToolCalls(Map<String, Object> body) {
        Object v = body.get("max_tool_calls");
        if (v == null) {
            return null;
        }
        if (v instanceof Number n && n.longValue() >= 0 && n.doubleValue() == n.longValue()) {
            return (int) Math.min(n.longValue(), Integer.MAX_VALUE);
        }
        throw new OpenAiController.OpenAiBadRequest("'max_tool_calls' must be a non-negative integer", "max_tool_calls", "invalid_value");
    }

    private static String searchOutput(List<com.llmate.rag.LlmRagService.Hit> hits) {
        if (hits.isEmpty()) {
            return "No results found in the vector store.";
        }
        StringBuilder sb = new StringBuilder();
        int i = 1;
        for (var h : hits) {
            if (i > 1) {
                sb.append("\n\n");
            }
            sb.append("[Result ").append(i++).append(" | ").append(h.chunk().title()).append(" | file_id=")
                    .append(h.chunk().documentId()).append(" | score=").append(h.score()).append("]\n")
                    .append(h.chunk().content());
        }
        return sb.toString();
    }

    /** Background responses being computed on this instance, by id (cancel disposes the call). */
    private final Map<String, reactor.core.Disposable> running = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * A background run of a gateway-run tool loop (mcp, file_search): queued at once, run on the background executor, and
     * stored as {@code completed} (or {@code failed}) with its events, like a plain background call.
     */
    private Mono<ResponseEntity<Object>> backgroundTool(Map<String, Object> body, List<Map<String, Object>> inputs, String respId,
            java.util.function.Supplier<ResponseEntity<Object>> work) {
        long now = System.currentTimeMillis() / 1000;
        Map<String, Object> queued = response(body, respId, null, now, "queued", null, List.of(), null);
        queued.put("background", true);
        store.save(respId, new ResponseStore.Entry(queued, inputs, List.of()));
        running.put(respId, Mono.fromCallable(work::get)
                .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic())
                .doFinally(sig -> running.remove(respId))
                .subscribe(r -> { }, err -> failBackground(body, respId, err, inputs, now)));
        return Mono.just(ResponseEntity.ok().contentType(MediaType.APPLICATION_JSON).<Object>body(queued));
    }

    /**
     * The plain model call of a background + stream request, run on the background executor: each event is stored as it is
     * produced (numbered from 1, {@code response.queued} being 0), so a reader sees the run progress. The final response is
     * saved only after its last event, so a terminal status always finds every event stored.
     */
    private reactor.core.Disposable liveBackground(Map<String, Object> body, String respId, LlmChatRequest req, boolean truncate,
            Saver saver, List<Map<String, Object>> inputs, long created) {
        int[] seq = {1};
        Object[] final_ = new Object[2];
        Saver deferred = (resp, answer) -> {
            final_[0] = resp;
            final_[1] = answer;
        };
        java.util.function.Supplier<Boolean> cancelled = () -> store.load(respId)
                .map(e -> "cancelled".equals(e.response().get("status"))).orElse(true);
        String[] streamError = {null};
        // the failed event ends the stored events, then the failed response is saved (a reader sees the status last)
        java.util.function.Consumer<String> fail = message -> {
            Map<String, Object> failed = response(body, respId, null, created, "failed", null, List.of(), null);
            failed.put("background", true);
            failed.put("error", Map.of("code", "server_error", "message", message));
            ServerSentEvent<String> e = ev(seq, "response.failed", Map.of("response", failed));
            store.appendEvent(respId, new ResponseStore.Event(e.event(), e.data()));
            store.save(respId, new ResponseStore.Entry(failed, inputs, List.of()));
        };
        return planFitting(req, truncate)
                .flatMapMany(plan -> webSearchSse(plan.flux(), body, req.getModel(), respId, deferred, seq))
                .subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic())
                .doFinally(sig -> running.remove(respId))
                .subscribe(e -> {
                    if (cancelled.get()) {
                        return;
                    }
                    if ("error".equals(e.event())) {
                        // the stream turns a failed model call into an error event, then ends without a final response
                        try {
                            streamError[0] = MAPPER.readTree(e.data()).path("message").asText("the model call failed");
                        } catch (JsonProcessingException ex) {
                            streamError[0] = "the model call failed";
                        }
                        return;
                    }
                    store.appendEvent(respId, new ResponseStore.Event(e.event(), e.data()));
                }, err -> {
                    if (!cancelled.get()) {
                        fail.accept(String.valueOf(err.getMessage()));
                    }
                }, () -> {
                    if (cancelled.get()) {
                        return;
                    }
                    if (final_[0] == null) {
                        fail.accept(streamError[0] != null ? streamError[0] : "the model call ended without an answer");
                        return;
                    }
                    @SuppressWarnings("unchecked")
                    Map<String, Object> resp = (Map<String, Object>) final_[0];
                    resp.put("background", true);
                    @SuppressWarnings("unchecked")
                    Map<String, Object> answer = (Map<String, Object>) final_[1];
                    saver.save(resp, answer);
                });
    }

    /** The saver of a background tool loop: skipped once cancelled, else marks the response background and stores its events. */
    private Saver backgroundSaver(String respId, Saver saver) {
        return (resp, answer) -> {
            boolean cancelled = store.load(respId).map(e -> "cancelled".equals(e.response().get("status"))).orElse(true);
            if (cancelled) {
                return;
            }
            resp.put("background", true);
            // events first: a reader that sees the terminal status must find every event already stored
            store.saveEvents(respId, toStored(replayEvents(resp)));
            saver.save(resp, answer);
        };
    }

    private void finishBackground(Map<String, Object> body, String respId, LlmChatResponse r, Saver saver, long created) {
        boolean cancelled = store.load(respId).map(e -> "cancelled".equals(e.response().get("status"))).orElse(true);
        if (cancelled) {
            return;
        }
        boolean cut = r.getChoices() != null && !r.getChoices().isEmpty() && r.getChoices().get(0).getFinishReason() != null
                && Set.of("length", "max_tokens").contains(r.getChoices().get(0).getFinishReason().toLowerCase(Locale.ROOT));
        List<Map<String, Object>> output = new ArrayList<>(webSearchItems(body, r));
        output.addAll(outputOf(r, customToolNames(body)));
        Map<String, Object> resp = response(body, respId, r.getModel(), created,
                cut ? "incomplete" : "completed", cut ? "max_output_tokens" : null, output, r.getUsage());
        resp.put("background", true);
        // events first: a reader that sees the terminal status must find every event already stored
        store.saveEvents(respId, toStored(replayEvents(resp)));
        saver.save(resp, answerOf(output));
    }

    private void failBackground(Map<String, Object> body, String respId, Throwable err, List<Map<String, Object>> inputs, long created) {
        boolean cancelled = store.load(respId).map(e -> "cancelled".equals(e.response().get("status"))).orElse(true);
        if (cancelled) {
            return;
        }
        Map<String, Object> resp = response(body, respId, null, created, "failed", null, List.of(), null);
        resp.put("background", true);
        resp.put("error", Map.of("code", "server_error", "message", String.valueOf(err.getMessage())));
        int[] seq = {0};
        Map<String, Object> started = response(body, respId, null, created, "in_progress", null, List.of(), null);
        started.put("background", true);
        List<ServerSentEvent<String>> events = List.of(
                ev(seq, "response.created", Map.of("response", started)),
                ev(seq, "response.in_progress", Map.of("response", started)),
                ev(seq, "response.failed", Map.of("response", resp)));
        store.saveEvents(respId, toStored(events));
        store.save(respId, new ResponseStore.Entry(resp, inputs, List.of()));
    }

    /** The SSE events in the form the store keeps them: event name and JSON data, in emission order. */
    private static List<ResponseStore.Event> toStored(List<ServerSentEvent<String>> events) {
        return events.stream().map(e -> new ResponseStore.Event(e.event(), e.data())).toList();
    }

    /** Called with the final response and the assistant chat message once an answer is complete. */
    @FunctionalInterface
    interface Saver {
        void save(Map<String, Object> response, Map<String, Object> assistantMessage);
    }

    /** True when a wire deployment created the response {@code id} (a forwarded built-in tool call). */
    private boolean forwardedId(String id) {
        return forwarder.byIdKnown(id);
    }

    /** The answer of the wire deployment that created {@code id}, when LLMate's store does not hold it. */
    private java.util.Optional<ResponseEntity<Object>> upstream(String method, String id, String suffix, String query) {
        return store.load(id).isPresent() ? java.util.Optional.empty() : forwarder.byId(method, id, suffix, query);
    }

    @GetMapping("/responses/{id}")
    public ResponseEntity<Object> get(@PathVariable String id,
            @RequestParam(required = false) Boolean stream,
            @RequestParam(name = "starting_after", required = false) Long startingAfter,
            @RequestParam(name = "include_obfuscation", required = false) Boolean includeObfuscation,
            jakarta.servlet.http.HttpServletRequest http) {
        var up = upstream("GET", id, null, http.getQueryString());
        if (up.isPresent()) {
            return up.get();
        }
        // include values are checked as on the item endpoints; the stored response is returned in full, so a value
        // adds only what was stored at creation (nothing is generated on retrieve)
        OpenAiConversationsController.checkInclude(http);
        ResponseStore.Entry e = entry(id);
        if (Boolean.TRUE.equals(stream)) {
            Map<String, Object> opts = includeObfuscation == null ? Map.of()
                    : Map.of("stream_options", Map.of("include_obfuscation", includeObfuscation));
            return ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM)
                    .<Object>body(OpenAiController.withObfuscation(resume(id, startingAfter == null ? -1 : startingAfter), opts));
        }
        return ResponseEntity.ok(e.response());
    }

    /** Statuses after which a response no longer changes. */
    private static final Set<String> TERMINAL = Set.of("completed", "failed", "incomplete", "cancelled");
    /** How long a stream waits for a background run that never ends. */
    private static final java.time.Duration RESUME_MAX_WAIT = java.time.Duration.ofMinutes(10);

    /**
     * Stored events of {@code id} with {@code sequence_number} above {@code after}, in order. While the response is still
     * queued or running the stream keeps polling the store and ends when the response is terminal. A terminal response
     * without stored events (a non-background answer) is replayed from the response itself.
     */
    private Flux<ServerSentEvent<String>> resume(String id, long after) {
        long[] cursor = {after};
        boolean[] finished = {false};
        long deadline = System.currentTimeMillis() + RESUME_MAX_WAIT.toMillis();
        return Flux.interval(java.time.Duration.ZERO, java.time.Duration.ofMillis(100), reactor.core.scheduler.Schedulers.boundedElastic())
                .onBackpressureDrop() // a slow reader skips ticks: each poll reads everything stored since the cursor
                .takeWhile(t -> !finished[0])
                .concatMap(t -> {
                    ResponseStore.Entry e = store.load(id).orElse(null);
                    if (e == null) {
                        finished[0] = true;
                        return Flux.empty();
                    }
                    // read the status after the events: a terminal status means its events are already stored
                    boolean terminal = TERMINAL.contains(String.valueOf(e.response().get("status")));
                    List<ResponseStore.Event> stored = store.events(id);
                    if (stored.isEmpty() && terminal) {
                        stored = toStored(replayEvents(e.response()));
                    }
                    List<ServerSentEvent<String>> batch = new ArrayList<>();
                    for (ResponseStore.Event ev : stored) {
                        long seq = sequenceNumber(ev.data());
                        if (seq > cursor[0]) {
                            batch.add(ServerSentEvent.<String>builder(ev.data()).event(ev.event()).build());
                            cursor[0] = seq;
                        }
                    }
                    if (terminal || System.currentTimeMillis() > deadline) {
                        finished[0] = true;
                    }
                    return Flux.fromIterable(batch);
                });
    }

    private static long sequenceNumber(String data) {
        try {
            return MAPPER.readTree(data).path("sequence_number").asLong(-1);
        } catch (JsonProcessingException ex) {
            return -1;
        }
    }

    @DeleteMapping("/responses/{id}")
    public ResponseEntity<Object> delete(@PathVariable String id) {
        var up = upstream("DELETE", id, null, null);
        if (up.isPresent()) {
            return up.get();
        }
        entry(id);
        store.delete(id);
        return ResponseEntity.ok(Map.of("id", id, "object", "response", "deleted", true));
    }

    @PostMapping("/responses/{id}/cancel")
    public ResponseEntity<Object> cancel(@PathVariable String id) {
        var up = upstream("POST", id, "/cancel", null);
        return up.orElseGet(() -> ResponseEntity.ok(cancelLocal(id)));
    }

    private Map<String, Object> cancelLocal(String id) {
        ResponseStore.Entry e = entry(id);
        if (!Boolean.TRUE.equals(e.response().get("background"))) {
            throw new OpenAiController.OpenAiBadRequest("Only responses created with the background parameter set to true can be cancelled.",
                    null, "invalid_request_error");
        }
        String status = String.valueOf(e.response().get("status"));
        if (!"queued".equals(status) && !"in_progress".equals(status)) {
            return e.response();
        }
        reactor.core.Disposable d = running.remove(id);
        if (d != null) {
            d.dispose();
        }
        Map<String, Object> resp = new LinkedHashMap<>(e.response());
        resp.put("status", "cancelled");
        store.save(id, new ResponseStore.Entry(resp, e.inputItems(), e.history()));
        return resp;
    }

    @GetMapping("/responses/{id}/input_items")
    public ResponseEntity<Object> inputItems(@PathVariable String id, @RequestParam(defaultValue = "20") int limit,
            @RequestParam(defaultValue = "desc") String order, @RequestParam(required = false) String after,
            @RequestParam(required = false) String before, jakarta.servlet.http.HttpServletRequest http) {
        return upstream("GET", id, "/input_items", http.getQueryString())
                .orElseGet(() -> ResponseEntity.ok(localInputItems(id, limit, order, after, before)));
    }

    private Map<String, Object> localInputItems(String id, int limit, String order, String after, String before) {
        return OpenAiListPagination.page(entry(id).inputItems(), limit, order, after, before);
    }

    /** Prompt size of the request that {@code POST /responses} would send (estimate, like the context-window check). */
    @PostMapping("/responses/input_tokens")
    public Map<String, Object> inputTokens(@RequestBody Map<String, Object> body, @RequestHeader Map<String, String> headers) {
        LlmChatRequest req = OpenAiController.toChatRequest(toChatBody(body, historyOf(body)), headers);
        int n = com.llmate.routing.ContextWindowCheck.estimateTokens(req, req.getModel());
        return Map.of("object", "response.input_tokens", "input_tokens", n);
    }

    /** Instruction of the summariser call behind {@code POST /responses/compact}. */
    static final String COMPACT_PROMPT = "Summarize the conversation so far so that it can replace it as context for the next"
            + " turn. Keep the user's goals, decisions, facts, names, identifiers and open tasks. Reply with the summary only.";

    /**
     * Compacts a conversation: the model summarises the input (and the history of {@code previous_response_id}); the answer is
     * the user messages kept as they were plus one {@code compaction} item whose {@code encrypted_content} is the summary
     * (the chat side reads it back as a summary message, see {@code toChatBody}).
     */
    @PostMapping("/responses/compact")
    public Map<String, Object> compact(@RequestBody Map<String, Object> body, @RequestHeader Map<String, String> headers) {
        if (!(body.get("model") instanceof String model) || model.isBlank()) {
            throw new OpenAiController.OpenAiBadRequest("'model' is required", "model", "missing_required_parameter");
        }
        Map<String, Object> source = new LinkedHashMap<>();
        source.put("model", model);
        if (body.get("input") != null) {
            source.put("input", body.get("input"));
        }
        if (body.get("previous_response_id") != null) {
            source.put("previous_response_id", body.get("previous_response_id"));
        }
        LlmUsage[] used = new LlmUsage[1];
        List<Map<String, Object>> output = compactItems(source, body.get("instructions") instanceof String i ? i : null, headers, used);
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("id", newId("resp_"));
        out.put("object", "response.compaction");
        out.put("created_at", java.time.Instant.now().getEpochSecond());
        out.put("output", output);
        out.put("usage", usage(used[0] != null ? used[0] : new LlmUsage()));
        return out;
    }

    /** The user messages of {@code source} (model, input, previous_response_id) plus a summary {@code compaction} item. */
    private List<Map<String, Object>> compactItems(Map<String, Object> source, String instructions, Map<String, String> headers,
            LlmUsage[] usageOut) {
        Map<String, Object> chat = toChatBody(source, historyOf(source));
        List<Map<String, Object>> messages = new ArrayList<>();
        if (chat.get("messages") instanceof List<?> l) {
            for (Object o : l) {
                @SuppressWarnings("unchecked")
                Map<String, Object> m = (Map<String, Object>) o;
                messages.add(m);
            }
        }
        List<Map<String, Object>> kept = new ArrayList<>();
        for (Map<String, Object> m : messages) {
            if ("user".equals(m.get("role"))) {
                Map<String, Object> item = new LinkedHashMap<>();
                item.put("type", "message");
                item.put("id", newId("msg_"));
                item.put("status", "completed");
                item.put("role", "user");
                item.put("content", List.of(Map.of("type", "input_text", "text", String.valueOf(m.get("content")))));
                kept.add(item);
            }
        }
        messages.add(msg("user", instructions != null && !instructions.isBlank() ? instructions + "\n\n" + COMPACT_PROMPT : COMPACT_PROMPT));
        Map<String, Object> ask = new LinkedHashMap<>(chat);
        ask.put("messages", messages);
        ask.remove("tools");
        ask.remove("tool_choice");
        LlmChatResponse r = gateway.chat(OpenAiController.toChatRequest(ask, headers));
        usageOut[0] = r.getUsage();
        String summary = r.getChoices() == null || r.getChoices().isEmpty() || r.getChoices().get(0).getMessage() == null
                || r.getChoices().get(0).getMessage().getContent() == null ? "" : r.getChoices().get(0).getMessage().getContent();
        List<Map<String, Object>> output = new ArrayList<>(kept);
        Map<String, Object> compaction = new LinkedHashMap<>();
        compaction.put("type", "compaction");
        compaction.put("id", newId("cmp_"));
        compaction.put("encrypted_content", summary);
        output.add(compaction);
        return output;
    }

    /** {@code compact_threshold} of a {@code context_management} compaction entry, or null. */
    private static Integer compactThreshold(Map<String, Object> body) {
        if (body.get("context_management") instanceof List<?> l) {
            for (Object o : l) {
                if (o instanceof Map<?, ?> m && "compaction".equals(m.get("type")) && m.get("compact_threshold") instanceof Number n) {
                    return n.intValue();
                }
            }
        }
        return null;
    }

    /**
     * Server-side compaction: when the prompt is past {@code compact_threshold} tokens, the context is summarised first, the
     * request runs on the compacted input and the {@code compaction} item leads the output. Streamed, background and
     * conversation requests are handled (a conversation is compacted in place).
     */
    private Mono<ResponseEntity<Object>> withCompaction(Map<String, Object> body, Map<String, String> headers, int threshold) {
        String convId = conversationId(body);
        if (convId != null && body.get("previous_response_id") != null) {
            throw new OpenAiController.OpenAiBadRequest("use either 'previous_response_id' or 'conversation'", "conversation", null);
        }
        boolean background = Boolean.TRUE.equals(body.get("background"));
        // a streamed call runs as a plain one and its answer is replayed as events (as the image_generation emulation does);
        // a background + stream call keeps its stream: the background path replays the stored events
        boolean stream = Boolean.TRUE.equals(body.get("stream")) && !background;
        Map<String, Object> rest = new LinkedHashMap<>(body);
        rest.remove("context_management");
        if (stream) {
            rest.put("stream", false);
        }
        List<Map<String, Object>> convHistory = convId != null ? conversationHistory(convId) : null;
        LlmChatRequest req = OpenAiController.toChatRequest(toChatBody(rest, convHistory != null ? convHistory : historyOf(rest)), headers);
        if (com.llmate.routing.ContextWindowCheck.estimateTokens(req, req.getModel()) <= threshold) {
            return responses(rest, headers, false, false).map(entity -> asEvents(entity, stream, body));
        }
        Map<String, Object> source = new LinkedHashMap<>();
        source.put("model", body.get("model"));
        if (convHistory != null) {
            // the conversation is what gets compacted; the request's own input stays as it is
            source.put("input", convHistory);
        } else {
            if (body.get("input") != null) {
                source.put("input", body.get("input"));
            }
            if (body.get("previous_response_id") != null) {
                source.put("previous_response_id", body.get("previous_response_id"));
            }
        }
        return Mono.fromCallable(() -> {
            List<Map<String, Object>> compacted = compactItems(source, null, headers, new LlmUsage[1]);
            Map<String, Object> next = new LinkedHashMap<>(rest);
            if (convId != null) {
                // the conversation now holds the compacted items; the run reads them as its history
                var c = conversations.load(convId);
                if (c.isPresent()) {
                    c.get().items().clear();
                    c.get().items().addAll(compacted);
                    conversations.save(c.get());
                }
            } else {
                next.put("input", compacted);
                next.remove("previous_response_id");
            }
            if (background) {
                // the stored response carries the item (the answer is built later, by the background run)
                next.put(COMPACTION_KEY, compacted.get(compacted.size() - 1));
            }
            return Map.entry(next, compacted.get(compacted.size() - 1));
        }).subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic()).flatMap(e -> responses(e.getKey(), headers, false, false)
                .map(entity -> {
                    if (!background && entity.getBody() instanceof Map<?, ?> resp && resp.get("output") instanceof List<?> out) {
                        Map<String, Object> copy = new LinkedHashMap<>();
                        resp.forEach((k, v) -> copy.put(String.valueOf(k), v));
                        List<Object> items = new ArrayList<>();
                        items.add(e.getValue());
                        items.addAll(out);
                        copy.put("output", items);
                        return asEvents(ResponseEntity.status(entity.getStatusCode()).headers(entity.getHeaders()).<Object>body(copy),
                                stream, body);
                    }
                    return entity;
                }));
    }

    /** Private request key: the compaction item a background response leads its output with. */
    static final String COMPACTION_KEY = "x_llmate_compaction";

    @SuppressWarnings("unchecked")
    private static ResponseEntity<Object> asEvents(ResponseEntity<Object> entity, boolean stream, Map<String, Object> request) {
        if (!stream || !(entity.getBody() instanceof Map<?, ?> resp) || !entity.getStatusCode().is2xxSuccessful()) {
            return entity;
        }
        Map<String, Object> echoed = new LinkedHashMap<>((Map<String, Object>) resp);
        echoed.put("stream", true);
        return ResponseEntity.ok().contentType(MediaType.TEXT_EVENT_STREAM)
                .<Object>body(OpenAiController.withObfuscation(replay(echoed), request));
    }

    private ResponseStore.Entry entry(String id) {
        return entry(id, "response_id");
    }

    private ResponseStore.Entry entry(String id, String param) {
        return store.load(id).orElseThrow(() -> new OpenAiController.OpenAiNotFound("Response with id '" + id + "' not found.", param));
    }

    private static String conversationId(Map<String, Object> body) {
        Object c = body.get("conversation");
        if (c instanceof String s) {
            return s;
        }
        return c instanceof Map<?, ?> m && m.get("id") != null ? m.get("id").toString() : null;
    }

    /** Stored item types {@link #addItem} turns into chat messages. */
    private static final Set<String> REPLAYED_TYPES = Set.of("message", "function_call", "custom_tool_call",
            "function_call_output", "custom_tool_call_output", "compaction", "shell_call", "shell_call_output",
            "local_shell_call", "local_shell_call_output", "apply_patch_call", "apply_patch_call_output",
            "computer_call", "computer_call_output");

    /** Appends the request's input items and the answer's output items to a conversation (forwarded calls). */
    private void appendItems(String convId, List<Map<String, Object>> inputs, List<Map<String, Object>> output) {
        var c = conversations.load(convId);
        if (c.isPresent()) {
            c.get().items().addAll(inputs);
            c.get().items().addAll(output);
            conversations.save(c.get());
        }
    }

    /** Conversation items as chat messages. */
    private List<Map<String, Object>> conversationHistory(String id) {
        var c = conversations.load(id).orElseThrow(
                () -> new OpenAiController.OpenAiNotFound("Conversation with id '" + id + "' not found.", "conversation"));
        // approval requests the conversation has not answered yet: they replay as the calls they ask for, so the
        // answer (mcp_approval_response) can be matched as it is through previous_response_id (LLMate_work-4t4)
        Set<String> answered = new java.util.HashSet<>();
        for (Map<String, Object> item : c.items()) {
            if ("mcp_approval_response".equals(item.get("type"))) {
                answered.add(String.valueOf(item.get("approval_request_id")));
            }
        }
        List<Map<String, Object>> out = new ArrayList<>();
        for (Map<String, Object> item : ProgramBridge.forChat(c.items())) {
            if ("mcp_approval_request".equals(item.get("type"))) {
                if (!answered.contains(String.valueOf(item.get("id")))) {
                    Map<String, Object> call = new LinkedHashMap<>();
                    call.put("type", "function_call");
                    call.put("call_id", item.get("id"));
                    call.put("name", item.get("llmate_call_name") instanceof String n ? n : item.get("name"));
                    call.put("arguments", item.get("arguments"));
                    addItem(out, call);
                }
            } else if (REPLAYED_TYPES.contains(item.get("type"))) {
                // stored items of other types (reasoning, mcp_call, ...) are kept for the client, not replayed to the model
                addItem(out, item);
            }
        }
        return out;
    }

    private List<Map<String, Object>> historyOf(Map<String, Object> body) {
        if (body.get("previous_response_id") instanceof String prev) {
            return entry(prev, "previous_response_id").history();
        }
        return List.of();
    }

    /** Chat transcript to keep: everything sent except the {@code instructions} system message, plus the answer. */
    private static List<Map<String, Object>> transcript(Map<String, Object> chatBody, Map<String, Object> answer) {
        List<Map<String, Object>> out = new ArrayList<>();
        @SuppressWarnings("unchecked")
        List<Map<String, Object>> sent = (List<Map<String, Object>>) chatBody.get("messages");
        boolean skipFirst = Boolean.TRUE.equals(chatBody.get("_instructions"));
        for (int i = skipFirst ? 1 : 0; i < sent.size(); i++) {
            out.add(sent.get(i));
        }
        if (answer != null) {
            out.add(answer);
        }
        return out;
    }

    /** The model's own function and custom tool calls among output items, as the tool calls {@link #answerOf} keeps. */
    private static List<LlmToolCall> callsOf(List<Map<String, Object>> items) {
        List<LlmToolCall> calls = new ArrayList<>();
        for (Map<String, Object> it : items) {
            if ("function_call".equals(it.get("type"))) {
                calls.add(new LlmToolCall((String) it.get("call_id"), chatNameOf(it), (String) it.get("arguments")));
            } else if ("custom_tool_call".equals(it.get("type"))) {
                calls.add(new LlmToolCall((String) it.get("call_id"), (String) it.get("name"), wrapCustomInput(it.get("input"))));
            } else if (isShellCall(it) && !serverShellCall(it)) {
                calls.add(shellCallOf(it));
            } else if ("tool_search_call".equals(it.get("type")) && clientToolSearchItem(it)) {
                calls.add(new LlmToolCall((String) it.get("call_id"), TOOL_SEARCH_FN, toolSearchArguments(it)));
            }
        }
        return calls;
    }

    /**
     * The assistant chat message equivalent to the output items. Signed reasoning items (see {@link #thinkingItems}) become
     * its {@code thinking_blocks}, so the stored turn replays the thinking block to Anthropic.
     */
    static Map<String, Object> answerOf(List<Map<String, Object>> output) {
        StringBuilder text = new StringBuilder();
        List<LlmToolCall> calls = new ArrayList<>();
        List<Map<String, Object>> thinking = new ArrayList<>();
        for (Map<String, Object> it : output) {
            if ("reasoning".equals(it.get("type")) && it.get("encrypted_content") instanceof String sig && !sig.isEmpty()) {
                thinking.add(Map.of("type", "thinking", "thinking", summaryText(it), "signature", sig));
            } else if ("message".equals(it.get("type")) && it.get("content") instanceof List<?> parts) {
                for (Object p : parts) {
                    if (p instanceof Map<?, ?> pm && pm.get("text") != null) {
                        text.append(pm.get("text"));
                    }
                }
            } else if ("program".equals(it.get("type"))) {
                // a program that ended in this output is the server's business; one still waiting is the model's open call
                if (output.stream().noneMatch(o -> "program_output".equals(o.get("type")) && java.util.Objects.equals(o.get("call_id"), it.get("call_id")))) {
                    calls.add(new LlmToolCall((String) it.get("call_id"), ProgramBridge.FN, ProgramBridge.argumentsOf(String.valueOf(it.get("code")))));
                }
            } else if ("function_call".equals(it.get("type")) && !ProgramBridge.isInnerCall(it)) {
                calls.add(new LlmToolCall((String) it.get("call_id"), chatNameOf(it), (String) it.get("arguments")));
            } else if ("custom_tool_call".equals(it.get("type"))) {
                calls.add(new LlmToolCall((String) it.get("call_id"), (String) it.get("name"), wrapCustomInput(it.get("input"))));
            } else if (isShellCall(it) && !serverShellCall(it)) {
                calls.add(shellCallOf(it));
            } else if ("tool_search_call".equals(it.get("type")) && clientToolSearchItem(it)) {
                calls.add(new LlmToolCall((String) it.get("call_id"), TOOL_SEARCH_FN, toolSearchArguments(it)));
            }
        }
        Map<String, Object> m = assistantMessage(text.toString(), calls);
        if (!thinking.isEmpty()) {
            m.put("thinking_blocks", thinking);
        }
        return m;
    }

    /**
     * Signed Anthropic thinking blocks as {@code reasoning} output items: the thinking text as the summary and the signature
     * as {@code encrypted_content}, which the input side replays as a thinking block (LiteLLM's convention). Null-safe.
     */
    static List<Map<String, Object>> thinkingItems(List<Map<String, Object>> blocks) {
        List<Map<String, Object>> out = new ArrayList<>();
        if (blocks == null) {
            return out;
        }
        for (Map<String, Object> b : blocks) {
            if ("thinking".equals(b.get("type")) && b.get("signature") instanceof String sig && !sig.isEmpty()) {
                Map<String, Object> item = reasoningItem(newId("rs_"), b.get("thinking") == null ? "" : b.get("thinking").toString(),
                        "completed");
                item.put("encrypted_content", sig);
                out.add(item);
            }
        }
        return out;
    }

    private static Map<String, Object> assistantMessage(String text, List<LlmToolCall> calls) {
        Map<String, Object> m = msg("assistant", text);
        if (!calls.isEmpty()) {
            List<Map<String, Object>> tcs = new ArrayList<>();
            for (LlmToolCall t : calls) {
                tcs.add(Map.of("id", String.valueOf(t.id()), "type", "function",
                        "function", Map.of("name", t.name(), "arguments", t.arguments() == null ? "{}" : t.arguments())));
            }
            m.put("tool_calls", tcs);
        }
        return m;
    }

    /** The request {@code input} as items with ids (what {@code GET .../input_items} lists). */
    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> inputItems(Map<String, Object> body) {
        List<Map<String, Object>> out = new ArrayList<>();
        if (body.get("input") instanceof String s) {
            out.add(Map.of("id", newId("msg_"), "type", "message", "role", "user",
                    "content", List.of(Map.of("type", "input_text", "text", s))));
        } else if (body.get("input") instanceof List<?> l) {
            for (Object o : l) {
                Map<String, Object> m = new LinkedHashMap<>((Map<String, Object>) o);
                String type = m.get("type") instanceof String t ? t : "message";
                m.putIfAbsent("type", type);
                if (!(m.get("id") instanceof String)) {
                    m.put("id", newId(switch (type) {
                        case "message" -> "msg_";
                        case "function_call" -> "fc_";
                        case "custom_tool_call" -> "ctc_";
                        case "custom_tool_call_output" -> "ctco_";
                        case "compaction" -> "cmp_";
                        case "shell_call" -> "sh_";
                        case "shell_call_output" -> "sho_";
                        case "local_shell_call" -> "lsh_";
                        case "local_shell_call_output" -> "lsho_";
                        case "apply_patch_call" -> "apc_";
                        case "apply_patch_call_output" -> "apco_";
                        case "computer_call" -> "cu_";
                        case "computer_call_output" -> "cuo_";
                        default -> "fco_";
                    }));
                }
                if ("message".equals(type) && m.get("content") instanceof String text) {
                    m.put("content", List.of(Map.of("type", "input_text", "text", text)));
                }
                out.add(m);
            }
        }
        return out;
    }

    // ── request translation ──────────────────────────────────────────

    static final String FILE_SEARCH_FN = "llmate_file_search";
    /**
     * {@code include} values accepted without error (as LiteLLM does). They are ignored, except that
     * {@code message.output_text.logprobs} is honoured once an adapter returns logprobs.
     */
    static final Set<String> HARMLESS_INCLUDE = Set.of("reasoning.encrypted_content", "message.output_text.logprobs",
            "web_search_call.action.sources", "message.input_image.image_url", "computer_call_output.output.image_url",
            "code_interpreter_call.outputs");

    /** Function tool standing in for {@code file_search} (LiteLLM's emulation: one function, queries array). */
    private static final Map<String, Object> FILE_SEARCH_TOOL = Map.of("type", "function", "function", Map.of(
            "name", FILE_SEARCH_FN,
            "description", "Search the knowledge base for information relevant to the query. Use this whenever you need to"
                    + " look up specific facts, documents, or content. You can provide multiple queries.",
            "parameters", Map.of("type", "object",
                    "properties", Map.of("queries", Map.of("type", "array", "items", Map.of("type", "string"),
                            "description", "One or more search queries.")),
                    "required", List.of("queries"))));

    static boolean hasFileSearch(Map<String, Object> body) {
        return body.get("tools") instanceof List<?> l && l.stream().anyMatch(t -> t instanceof Map<?, ?> m && "file_search".equals(m.get("type")));
    }

    static boolean hasWebSearch(Map<String, Object> body) {
        return body.get("tools") instanceof List<?> l && l.stream().anyMatch(t -> t instanceof Map<?, ?> m
                && ResponsesForwarder.isWebSearch(m.get("type")));
    }

    /**
     * The {@code web_search_call} item of a bridged web_search: the search runs upstream (web_search_options), so the item
     * has no query. Its sources are the {@code url_citation} URLs, and only when {@code include} asks for them.
     */
    static Map<String, Object> webSearchItem(String id, String status, List<Map<String, Object>> annotations, boolean withSources) {
        Map<String, Object> action = new LinkedHashMap<>();
        action.put("type", "search");
        if (withSources) {
            List<Map<String, Object>> sources = new ArrayList<>();
            Set<String> seen = new java.util.HashSet<>();
            for (Map<String, Object> a : annotations) {
                if ("url_citation".equals(a.get("type")) && a.get("url_citation") instanceof Map<?, ?> u
                        && u.get("url") instanceof String url && seen.add(url)) {
                    sources.add(Map.of("type", "url", "url", url));
                }
            }
            action.put("sources", sources);
        }
        Map<String, Object> item = new LinkedHashMap<>();
        item.put("id", id);
        item.put("type", "web_search_call");
        item.put("status", status);
        item.put("action", action);
        return item;
    }

    /** The web_search_call items that come before the answer of a request with web_search; none without the tool. */
    static List<Map<String, Object>> webSearchItems(Map<String, Object> body, LlmChatResponse r) {
        if (!hasWebSearch(body)) {
            return List.of();
        }
        boolean withSources = body.get("include") instanceof List<?> inc && inc.contains("web_search_call.action.sources");
        return List.of(webSearchItem(newId("ws_"), "completed", chatAnnotations(r), withSources));
    }

    /** The annotations of the first choice's message of a blocking answer (none when absent). */
    static List<Map<String, Object>> chatAnnotations(LlmChatResponse r) {
        if (r.getChoices() == null || r.getChoices().isEmpty() || r.getChoices().get(0).getMessage() == null
                || r.getChoices().get(0).getMessage().getAnnotations() == null) {
            return List.of();
        }
        return r.getChoices().get(0).getMessage().getAnnotations();
    }

    private com.llmate.rag.LlmRagService rag;
    private com.llmate.mcp.McpRegistry mcp;
    private com.llmate.websearch.WebSearchService webSearch;

    /** With a search backend ({@code llmate.websearch.backend}) the {@code web_search} tool is run by LLMate instead of the model's own search. */
    @org.springframework.beans.factory.annotation.Autowired(required = false)
    void setWebSearch(com.llmate.websearch.WebSearchService webSearch) {
        this.webSearch = webSearch;
    }

    @org.springframework.beans.factory.annotation.Autowired(required = false)
    void setMcp(com.llmate.mcp.McpRegistry mcp) {
        this.mcp = mcp;
    }

    static boolean hasMcp(Map<String, Object> body) {
        return body.get("tools") instanceof List<?> l && l.stream().anyMatch(t -> t instanceof Map<?, ?> m && "mcp".equals(m.get("type")));
    }

    /** Headers of an {@code mcp} tool entry: its {@code headers} map, and {@code authorization} sent as the Authorization header. */
    static Map<String, String> toolHeaders(Map<String, Object> tool) {
        Map<String, String> out = new LinkedHashMap<>();
        if (tool.get("headers") instanceof Map<?, ?> hm) {
            hm.forEach((k, v) -> out.put(String.valueOf(k), String.valueOf(v)));
        }
        if (tool.get("authorization") instanceof String a && !a.isBlank()) {
            out.put("Authorization", a.contains(" ") ? a : "Bearer " + a);
        }
        return out;
    }

    @org.springframework.beans.factory.annotation.Autowired(required = false)
    void setRag(com.llmate.rag.LlmRagService rag) {
        this.rag = rag;
    }

    /**
     * True when the request asks for an audio answer: LLMate's extension of {@code /responses} with the Chat Completions
     * fields {@code modalities} (containing {@code audio}) and {@code audio} ({@code voice}, {@code format}).
     */
    static boolean audioOutputRequested(Map<String, Object> b) {
        return b.get("audio") != null
                || (b.get("modalities") instanceof List<?> l && l.stream().anyMatch(v -> "audio".equals(String.valueOf(v))));
    }

    /**
     * An audio answer is streamed only ({@code response.audio.*} events): a response object has no place for audio, so a
     * non-streamed or background request asking for one is refused rather than answered without it.
     */
    static void checkAudioOutput(Map<String, Object> b) {
        if (b.get("modalities") != null && !(b.get("modalities") instanceof List<?>)) {
            throw new OpenAiController.OpenAiBadRequest("'modalities' must be an array", "modalities", "invalid_type");
        }
        if (audioOutputRequested(b) && (!Boolean.TRUE.equals(b.get("stream")) || Boolean.TRUE.equals(b.get("background")))) {
            throw new OpenAiController.OpenAiBadRequest("audio output ('modalities' with 'audio') is streamed only: set 'stream'"
                    + " to true, without 'background'", Boolean.TRUE.equals(b.get("background")) ? "background" : "stream",
                    "unsupported_parameter");
        }
    }

    /** Responses request body to a chat-completions body (OpenAI shape), consumed by {@code toChatRequest}. */
    @SuppressWarnings("unchecked")
    static Map<String, Object> toChatBody(Map<String, Object> b, List<Map<String, Object>> history) {
        if (b.get("previous_response_id") != null && b.get("conversation") != null) {
            throw new OpenAiController.OpenAiBadRequest("use either 'previous_response_id' or 'conversation'", "conversation", null);
        }
        if (Boolean.TRUE.equals(b.get("background")) && Boolean.FALSE.equals(b.get("store"))) {
            throw new OpenAiController.OpenAiBadRequest("'background' requires 'store' to be true", "background", null);
        }
        Map<String, Object> c = new LinkedHashMap<>();
        for (String k : List.of("model", "temperature", "top_p", "user", "seed", "x_llmate", "stream")) {
            if (b.get(k) != null) {
                c.put(k, b.get(k));
            }
        }
        // modalities / audio: LLMate's audio-answer extension (checkAudioOutput), passed on as the chat fields
        for (String k : List.of("parallel_tool_calls", "service_tier", "top_logprobs", "prompt_cache_key",
                "prompt_cache_retention", "safety_identifier", "metadata", "modalities", "audio")) {
            if (b.get(k) != null) {
                c.put(k, b.get(k));
            }
        }
        if (b.get("context_management") != null) {
            // server-side compaction is not run by the bridge; a wire deployment gets the field raw (the forwarder)
            throw new OpenAiController.OpenAiBadRequest("'context_management' (server-side compaction) is not supported without a"
                    + " wire deployment", "context_management", "unsupported_parameter");
        }
        if (b.get("access_programs") != null) {
            // account access programs select the upstream's processing; the bridge cannot apply them
            throw new OpenAiController.OpenAiBadRequest("'access_programs' is not supported without a wire deployment",
                    "access_programs", "unsupported_parameter");
        }
        if (b.get("personality") != null) {
            // a model-owned style preset changes the answer; the bridge cannot apply it
            throw new OpenAiController.OpenAiBadRequest("'personality' is not supported without a wire deployment",
                    "personality", "unsupported_parameter");
        }
        // accepted and ignored (documented, not rejected): background_options (its completion window is not run by the
        // bridge's own background executor), prompt_cache_options and storage_routing (hints the bridge does not act on)
        if (b.get("image") != null) {
            // request-level image options change generated images; the bridge generates none
            throw new OpenAiController.OpenAiBadRequest("'image' options are not supported without a wire deployment",
                    "image", "unsupported_parameter");
        }
        if (b.get("prompt") != null) {
            // only reached without a wire deployment: the forwarder sends templates raw when one exists
            throw new OpenAiController.OpenAiBadRequest("stored 'prompt' templates are not supported", "prompt", "unsupported_parameter");
        }
        if (b.get("include") instanceof List<?> inc) {
            for (Object o : inc) {
                if (HARMLESS_INCLUDE.contains(o)) {
                    continue;
                }
                if (!"file_search_call.results".equals(o) || !hasFileSearch(b)) {
                    throw new OpenAiController.OpenAiBadRequest("'include' value '" + o + "' is not supported", "include", "unsupported_parameter");
                }
            }
        }
        if (b.get("max_output_tokens") != null) {
            c.put("max_completion_tokens", b.get("max_output_tokens"));
        }
        List<Map<String, Object>> messages = new ArrayList<>();
        if (b.get("instructions") instanceof String s && !s.isBlank()) {
            messages.add(msg("system", s));
            c.put("_instructions", true);
        }
        messages.addAll(history);
        Object input = b.get("input");
        if (input instanceof String s) {
            messages.add(msg("user", s));
        } else if (input instanceof List<?> items) {
            for (Object o : items) {
                if (!(o instanceof Map<?, ?> raw)) {
                    throw new OpenAiController.OpenAiBadRequest("'input' items must be objects", "input", null);
                }
                addItem(messages, (Map<String, Object>) raw);
            }
        } else {
            throw new OpenAiController.OpenAiBadRequest("'input' is a required property", "input", "missing_required_parameter");
        }
        // an input of mcp_approval_response items alone is an answer to the pending calls, not an empty input
        boolean answersOnly = input instanceof List<?> items && items.stream()
                .anyMatch(o -> o instanceof Map<?, ?> m && "mcp_approval_response".equals(m.get("type")));
        if (!answersOnly && messages.size() == history.size() + (c.containsKey("_instructions") ? 1 : 0)) {
            throw new OpenAiController.OpenAiBadRequest("'input' is empty", "input", null);
        }
        c.put("messages", messages);
        List<Object> effective = effectiveTools(b);
        if (!effective.isEmpty()) {
            List<Map<String, Object>> out = new ArrayList<>();
            boolean fsAdded = false;
            for (Object t : effective) {
                Map<String, Object> tm = (Map<String, Object>) t;
                if ("mcp".equals(tm.get("type"))) {
                    continue; // resolved by the gateway (mcpLoop)
                }
                if (ProgramBridge.TOOL.equals(tm.get("type"))) {
                    out.add(ProgramBridge.function(b));
                    continue;
                }
                if ("function".equals(tm.get("type")) && !ProgramBridge.allowsCaller(tm, "direct")) {
                    continue; // only a program calls it
                }
                if ("function".equals(tm.get("type")) && Boolean.TRUE.equals(tm.get("defer_loading"))) {
                    continue; // discovered through tool_search: the chat model sees it once a tool_search_output loads it
                }
                if ("file_search".equals(tm.get("type"))) {
                    if (!fsAdded) {
                        out.add(FILE_SEARCH_TOOL);
                        fsAdded = true;
                    }
                    continue;
                }
                if (ResponsesForwarder.isWebSearch(tm.get("type"))) {
                    // LiteLLM: the tool becomes the chat param web_search_options (search_context_size, user_location)
                    Map<String, Object> wso = new LinkedHashMap<>();
                    for (String k : List.of("search_context_size", "user_location")) {
                        if (tm.get(k) != null) {
                            wso.put(k, tm.get(k));
                        }
                    }
                    c.put("web_search_options", wso);
                    continue;
                }
                if (IMAGE_GENERATION.equals(tm.get("type"))) {
                    out.add(IMAGE_GENERATION_TOOL);
                    continue;
                }
                if (CODE_INTERPRETER.equals(tm.get("type"))) {
                    out.add(CODE_INTERPRETER_TOOL);
                    continue;
                }
                if ("custom".equals(tm.get("type"))) {
                    out.add(customAsFunction(tm));
                    continue;
                }
                if (hostedShell(tm)) {
                    out.add(HOSTED_SHELL_TOOL);
                    continue;
                }
                if (SHELL_TOOL_TYPES.contains(tm.get("type"))) {
                    out.add(shellAsFunction((String) tm.get("type")));
                    continue;
                }
                if ("namespace".equals(tm.get("type"))) {
                    out.addAll(namespaceAsFunctions(tm));
                    continue;
                }
                if (clientToolSearch(tm)) {
                    out.add(toolSearchAsFunction(tm));
                    continue;
                }
                if (serverToolSearch(tm)) {
                    out.add(serverToolSearchFunction());
                    continue;
                }
                if (!"function".equals(tm.get("type"))) {
                    throw new OpenAiController.OpenAiBadRequest("tool type '" + tm.get("type") + "' is not supported (function tools only)",
                            "tools", "unsupported_parameter");
                }
                Map<String, Object> fn = new LinkedHashMap<>();
                for (String k : List.of("name", "description", "parameters", "strict")) {
                    if (tm.get(k) != null) {
                        fn.put(k, tm.get(k));
                    }
                }
                out.add(Map.of("type", "function", "function", fn));
            }
            // a tool listed twice (a namespace function loaded by tool_search, say) is one chat function
            Set<String> names = new java.util.HashSet<>();
            out.removeIf(t -> t.get("function") instanceof Map<?, ?> fn && fn.get("name") != null && !names.add(String.valueOf(fn.get("name"))));
            if (!out.isEmpty()) {
                c.put("tools", out);
            }
        }
        Object tc = b.get("tool_choice");
        if (tc instanceof Map<?, ?> m && ("function".equals(m.get("type")) || "custom".equals(m.get("type"))) && m.get("name") != null) {
            c.put("tool_choice", Map.of("type", "function", "function", Map.of("name", chatToolName(b, String.valueOf(m.get("name"))))));
        } else if (tc instanceof Map<?, ?> m && ProgramBridge.TOOL.equals(m.get("type"))) {
            c.put("tool_choice", Map.of("type", "function", "function", Map.of("name", ProgramBridge.FN)));
        } else if (tc instanceof Map<?, ?> m && CODE_INTERPRETER.equals(m.get("type"))) {
            c.put("tool_choice", Map.of("type", "function", "function", Map.of("name", CODE_INTERPRETER_FN)));
        } else if (tc instanceof Map<?, ?> m && SHELL_TOOL_TYPES.contains(m.get("type"))) {
            c.put("tool_choice", Map.of("type", "function", "function", Map.of("name", m.get("type"))));
        } else if (tc != null) {
            c.put("tool_choice", tc);
        }
        if (b.get("reasoning") instanceof Map<?, ?> r && r.get("effort") != null) {
            c.put("reasoning_effort", r.get("effort"));
        }
        if (b.get("text") instanceof Map<?, ?> t && t.get("format") instanceof Map<?, ?> f && f.get("type") instanceof String type) {
            if ("json_schema".equals(type)) {
                Map<String, Object> js = new LinkedHashMap<>();
                js.put("name", f.get("name"));
                js.put("schema", f.get("schema"));
                c.put("response_format", Map.of("type", "json_schema", "json_schema", js));
            } else if ("json_object".equals(type)) {
                c.put("response_format", Map.of("type", "json_object"));
            }
        }
        return c;
    }

    private static Map<String, Object> msg(String role, Object content) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("role", role);
        m.put("content", content);
        return m;
    }

    @SuppressWarnings("unchecked")
    private static void addItem(List<Map<String, Object>> messages, Map<String, Object> item) {
        String type = item.get("type") instanceof String s ? s : "message";
        switch (type) {
            case "message" -> {
                String role = String.valueOf(item.getOrDefault("role", "user"));
                Map<String, Object> last = messages.isEmpty() ? null : messages.get(messages.size() - 1);
                if ("assistant".equals(role) && pendingThinking(last)) {
                    last.put("content", partsOf(item.get("content")));
                } else {
                    messages.add(msg(role, partsOf(item.get("content"))));
                }
            }
            case "function_call", "custom_tool_call" -> {
                Map<String, Object> fn = new LinkedHashMap<>();
                fn.put("name", chatNameOf(item));
                fn.put("arguments", "custom_tool_call".equals(type) ? wrapCustomInput(item.get("input"))
                        : item.get("arguments") == null ? "{}" : item.get("arguments"));
                Map<String, Object> call = new LinkedHashMap<>();
                call.put("id", item.get("call_id"));
                call.put("type", "function");
                call.put("function", fn);
                Map<String, Object> last = messages.isEmpty() ? null : messages.get(messages.size() - 1);
                if (last != null && "assistant".equals(last.get("role")) && last.get("tool_calls") instanceof List<?> l) {
                    ((List<Object>) l).add(call);
                } else if (pendingThinking(last)) {
                    last.put("tool_calls", new ArrayList<>(List.of(call)));
                } else {
                    Map<String, Object> m = msg("assistant", "");
                    m.put("tool_calls", new ArrayList<>(List.of(call)));
                    messages.add(m);
                }
            }
            case "shell_call", "local_shell_call", "apply_patch_call", "computer_call" -> addItem(messages, shellAsFunctionCall(item));
            case "shell_call_output", "local_shell_call_output", "apply_patch_call_output" -> {
                Map<String, Object> m = msg("tool", shellOutputText(item));
                m.put("tool_call_id", item.get("call_id") != null ? item.get("call_id") : item.get("id"));
                messages.add(m);
            }
            case "computer_call_output" -> {
                // a tool message cannot carry an image: the screenshot follows as a user message
                Map<String, Object> m = msg("tool", "Action performed. The screenshot follows.");
                m.put("tool_call_id", item.get("call_id"));
                messages.add(m);
                if (item.get("output") instanceof Map<?, ?> o && o.get("image_url") instanceof String url) {
                    messages.add(msg("user", List.of(Map.of("type", "image_url", "image_url", Map.of("url", url)))));
                }
            }
            case "function_call_output", "custom_tool_call_output" -> {
                Map<String, Object> m = msg("tool", item.get("output") == null ? "" : item.get("output").toString());
                m.put("tool_call_id", item.get("call_id"));
                messages.add(m);
            }
            case "reasoning" -> {
                // as LiteLLM: a signed reasoning item (encrypted_content = the thinking signature) replays as a thinking block
                // of an assistant turn; an unsigned one is dropped, since Anthropic rejects unsigned thinking blocks
                if (item.get("encrypted_content") instanceof String sig && !sig.isEmpty()) {
                    Map<String, Object> block = new LinkedHashMap<>();
                    block.put("type", "thinking");
                    block.put("thinking", summaryText(item));
                    block.put("signature", sig);
                    Map<String, Object> m = msg("assistant", "");
                    m.put("thinking_blocks", new ArrayList<>(List.of(block)));
                    messages.add(m);
                }
            }
            case "item_reference" -> {
                // referenced items carry nothing a chat provider can use
            }
            case "mcp_approval_response" -> {
                // answered by the mcp loop (see decisions): the tool message it adds replaces the item
            }
            case "compaction" -> {
                // as LiteLLM: the compacted context reaches the chat model as a summary message (the encrypted_content
                // is the summary text on the chat side); an empty item carries nothing and is dropped
                if (item.get("encrypted_content") instanceof String summary && !summary.isEmpty()) {
                    messages.add(msg("user", summary));
                }
            }
            case "tool_search_call" -> {
                // a search the client ran: the model's call to the tool_search function (a server-run one is a record, dropped)
                if (clientToolSearchItem(item)) {
                    Map<String, Object> call = new LinkedHashMap<>();
                    call.put("type", "function_call");
                    call.put("call_id", item.get("call_id"));
                    call.put("name", TOOL_SEARCH_FN);
                    call.put("arguments", toolSearchArguments(item));
                    addItem(messages, call);
                }
            }
            case "tool_search_output" -> {
                // its tools reach the chat request through effectiveTools; the model reads which ones were loaded
                if (clientToolSearchItem(item)) {
                    Map<String, Object> result = new LinkedHashMap<>();
                    result.put("type", "function_call_output");
                    result.put("call_id", item.get("call_id"));
                    result.put("output", loadedToolsText(item.get("tools")));
                    addItem(messages, result);
                }
            }
            case "code_interpreter_call", "web_search_call", "file_search_call", "image_generation_call", "mcp_call",
                    "mcp_list_tools", "mcp_approval_request", "program",
                    "program_output", "additional_tools", "configuration_update", "compaction_trigger" -> {
                // records of hosted-tool work a previous response produced: a client replaying that output as input is
                // accepted; a chat model has no turn to give them (the answer message carries their result), so they drop
            }
            default -> throw new OpenAiController.OpenAiBadRequest("input item type '" + type + "' is not supported",
                    "input", "unsupported_parameter");
        }
    }

    /** An assistant message holding only thinking blocks, still open to the text or tool calls of the same turn. */
    private static boolean pendingThinking(Map<String, Object> last) {
        return last != null && "assistant".equals(last.get("role")) && last.get("thinking_blocks") instanceof List<?>
                && !last.containsKey("tool_calls") && "".equals(last.get("content"));
    }

    /**
     * A Responses {@code input_file} part as a chat {@code file} object (LiteLLM {@code _responses_file_part}):
     * {@code file_data}, {@code filename}, {@code file_id} (else {@code file_url}) and {@code format}, read from the
     * part or its nested {@code file} object.
     */
    static Map<String, Object> filePart(Map<?, ?> p) {
        Map<String, Object> fields = new java.util.LinkedHashMap<>();
        if (p.get("file") instanceof Map<?, ?> nested) {
            nested.forEach((k, v) -> fields.put(String.valueOf(k), v));
        }
        p.forEach((k, v) -> {
            if (!"file".equals(k) && v != null) {
                fields.put(String.valueOf(k), v);
            }
        });
        Map<String, Object> file = new java.util.LinkedHashMap<>();
        for (String k : List.of("file_data", "filename")) {
            if (fields.get(k) instanceof String v && !v.isEmpty()) {
                file.put(k, v);
            }
        }
        Object id = fields.get("file_id") instanceof String v && !v.isEmpty() ? v : fields.get("file_url");
        if (id instanceof String v && !v.isEmpty()) {
            file.put("file_id", v);
        }
        Object format = fields.get("format") != null ? fields.get("format")
                : fields.get("mime_type") != null ? fields.get("mime_type") : fields.get("content_type");
        if (format != null) {
            file.put("format", format);
        }
        if (!file.containsKey("file_data") && !file.containsKey("file_id")) {
            throw new OpenAiController.OpenAiBadRequest("input_file needs file_data, file_id or file_url", "input",
                    "missing_required_parameter");
        }
        return file;
    }

    /** Responses content (string or {@code input_text|output_text|input_image|input_file|input_audio} parts) as chat content. */
    static Object partsOf(Object content) {
        if (!(content instanceof List<?> parts)) {
            return content == null ? "" : content;
        }
        List<Map<String, Object>> out = new ArrayList<>();
        for (Object o : parts) {
            if (!(o instanceof Map<?, ?> p)) {
                continue;
            }
            String t = String.valueOf(p.get("type"));
            if (("input_text".equals(t) || "output_text".equals(t) || "text".equals(t)) && p.get("text") != null) {
                out.add(Map.of("type", "text", "text", p.get("text")));
            } else if ("input_image".equals(t) && p.get("image_url") != null) {
                out.add(Map.of("type", "image_url", "image_url", p.get("detail") == null
                        ? Map.of("url", p.get("image_url")) : Map.of("url", p.get("image_url"), "detail", p.get("detail"))));
            } else if ("input_file".equals(t)) {
                out.add(Map.of("type", "file", "file", filePart(p)));
            } else if ("input_audio".equals(t)) {
                if (!(p.get("input_audio") instanceof Map<?, ?> a) || a.get("data") == null) {
                    throw new OpenAiController.OpenAiBadRequest("input_audio needs input_audio.data", "input",
                            "missing_required_parameter");
                }
                out.add(Map.of("type", "input_audio", "input_audio", a));
            }
        }
        return out;
    }

    // ── response translation ─────────────────────────────────────────

    private static String newId(String prefix) {
        return prefix + UUID.randomUUID().toString().replace("-", "");
    }

    private static long seconds(LlmChatResponse r) {
        return r.getCreatedAt() != null ? r.getCreatedAt().getEpochSecond() : System.currentTimeMillis() / 1000;
    }

    /** Output items of a blocking answer, plus the {@code incomplete} marker when the answer was cut by length. */
    static List<Map<String, Object>> outputOf(LlmChatResponse r, Set<String> custom) {
        String text = "";
        List<LlmToolCall> calls = List.of();
        List<Map<String, Object>> annotations = null;
        String reasoning = null;
        String refusal = null;
        List<Map<String, Object>> thinkingBlocks = null;
        if (r.getChoices() != null && !r.getChoices().isEmpty() && r.getChoices().get(0).getMessage() != null) {
            LlmMessage m = r.getChoices().get(0).getMessage();
            refusal = m.getRefusal() == null || m.getRefusal().isBlank() ? null : m.getRefusal();
            text = m.getContent() == null ? "" : m.getContent();
            reasoning = m.getReasoningContent();
            thinkingBlocks = m.getThinkingBlocks();
            calls = m.hasToolCalls() ? m.getToolCalls() : List.of();
            annotations = m.getAnnotations();
        }
        List<Map<String, Object>> out = items(text, calls, custom);
        if (refusal != null && !out.isEmpty() && "message".equals(out.get(0).get("type"))) {
            // the refusal is a content part next to the text (none when the model only refused)
            List<Object> content = new ArrayList<>();
            if (!text.isEmpty()) {
                content.addAll((List<?>) out.get(0).get("content"));
            }
            content.add(refusalPart(refusal));
            out.get(0).put("content", content);
        }
        if (annotations != null && !out.isEmpty() && "message".equals(out.get(0).get("type"))) {
            @SuppressWarnings("unchecked")
            List<Map<String, Object>> content = (List<Map<String, Object>>) out.get(0).get("content");
            if (!content.isEmpty() && "output_text".equals(content.get(0).get("type"))) {
                content.get(0).put("annotations", outputAnnotations(annotations));
            }
        }
        List<Map<String, Object>> signed = thinkingItems(thinkingBlocks);
        if (!signed.isEmpty()) {
            out.addAll(0, signed); // the signed thinking blocks carry the same text as reasoning, so they replace it
        } else if (reasoning != null && !reasoning.isEmpty()) {
            out.add(0, reasoningTextItem(newId("rs_"), reasoning, "completed"));
        }
        return out;
    }

    /**
     * Chat {@code url_citation} annotations as Responses {@code output_text} annotations (LiteLLM
     * {@code transform_chat_completion_annotations_to_response_output_annotations}); other types are skipped.
     */
    static List<Map<String, Object>> outputAnnotations(List<Map<String, Object>> annotations) {
        List<Map<String, Object>> out = new ArrayList<>();
        for (Map<String, Object> a : annotations) {
            if ("url_citation".equals(a.get("type")) && a.get("url_citation") instanceof Map<?, ?> u) {
                Map<String, Object> o = new LinkedHashMap<>();
                o.put("type", "url_citation");
                o.put("start_index", u.get("start_index"));
                o.put("end_index", u.get("end_index"));
                o.put("url", u.get("url"));
                o.put("title", u.get("title"));
                out.add(o);
            }
        }
        return out;
    }

    private static List<Map<String, Object>> items(String text, List<LlmToolCall> calls, Set<String> custom) {
        List<Map<String, Object>> out = new ArrayList<>();
        if (!text.isEmpty() || calls.isEmpty()) {
            out.add(messageItem(newId("msg_"), text, "completed"));
        }
        for (LlmToolCall t : calls) {
            out.add(toolCallItem(t, "completed", custom));
        }
        return out;
    }

    // ── custom (freeform) tools, LiteLLM responses/litellm_completion_transformation/custom_tools.py ──

    /** Names of the request's {@code custom} tools: their calls come back as {@code custom_tool_call} items. */
    static Set<String> customToolNames(Map<String, Object> body) {
        Set<String> out = new java.util.HashSet<>();
        {
            for (Object o : effectiveTools(body)) {
                if (clientToolSearch(o)) {
                    out.add(TOOL_SEARCH_MARK);
                }
                if (o instanceof Map<?, ?> t && "custom".equals(t.get("type")) && t.get("name") instanceof String n && !n.isEmpty()) {
                    out.add(n);
                } else if (hostedShell(o)) {
                    continue; // run by LLMate in the sandbox: its calls are not the client's
                } else if (o instanceof Map<?, ?> t && SHELL_TOOL_TYPES.contains(t.get("type"))) {
                    out.add((String) t.get("type")); // the shell function carries the tool type as its name
                    out.add(BUILTIN_MARK + t.get("type")); // told apart from a custom tool of the same name
                } else if (o instanceof Map<?, ?> t && "namespace".equals(t.get("type")) && t.get("tools") instanceof List<?> inner) {
                    for (Object f : inner) {
                        if (f instanceof Map<?, ?> fm && fm.get("name") instanceof String n) {
                            out.add(NAMESPACE_MARK + t.get("name") + NAMESPACE_SEP + n);
                        }
                    }
                }
            }
        }
        return out;
    }

    // ── namespace tools: each function of a namespace is a chat function named <namespace>__<name> ──

    /** Marks a chat tool name in the names set ({@link #customToolNames}) as a function of a namespace. */
    static final String NAMESPACE_MARK = "namespace:";
    static final String NAMESPACE_SEP = "__";

    /**
     * The functions of a {@code namespace} tool as chat function tools named {@code <namespace>__<name>}, the namespace
     * description prefixing each one's. Only function tools (custom tools in a namespace are refused), and the chat name
     * must fit the 64 characters and the {@code [a-zA-Z0-9_-]} alphabet chat providers accept.
     */
    static List<Map<String, Object>> namespaceAsFunctions(Map<String, Object> tool) {
        String ns = tool.get("name") instanceof String s ? s : "";
        if (ns.isEmpty() || ns.contains(NAMESPACE_SEP) || !ns.matches("[a-zA-Z0-9_-]+")) {
            throw new OpenAiController.OpenAiBadRequest("namespace name '" + ns + "' must be [a-zA-Z0-9_-]+ without '__'", "tools",
                    "invalid_value");
        }
        String nsDescription = tool.get("description") instanceof String s ? s : "";
        List<Map<String, Object>> out = new ArrayList<>();
        if (!(tool.get("tools") instanceof List<?> inner)) {
            return out;
        }
        for (Object o : inner) {
            if (!(o instanceof Map<?, ?> f) || f.get("type") != null && !"function".equals(f.get("type"))) {
                throw new OpenAiController.OpenAiBadRequest("namespace '" + ns + "' holds function tools only", "tools",
                        "unsupported_parameter");
            }
            if (Boolean.TRUE.equals(f.get("defer_loading"))) {
                continue; // discovered through tool_search
            }
            if (!(f.get("name") instanceof String bare) || bare.isEmpty()) {
                throw new OpenAiController.OpenAiBadRequest("namespace '" + ns + "': every function needs a name", "tools",
                        "missing_required_parameter");
            }
            String chat = ns + NAMESPACE_SEP + bare;
            if (chat.length() > 64 || !chat.matches("[a-zA-Z0-9_-]+")) {
                throw new OpenAiController.OpenAiBadRequest("namespaced function '" + chat + "' must be at most 64 characters of"
                        + " [a-zA-Z0-9_-]", "tools", "invalid_value");
            }
            String description = f.get("description") instanceof String d ? d : "";
            Map<String, Object> fn = new LinkedHashMap<>();
            fn.put("name", chat);
            fn.put("description", nsDescription.isEmpty() ? description : nsDescription + "\n\n" + description);
            if (f.get("parameters") != null) {
                fn.put("parameters", f.get("parameters"));
            }
            if (f.get("strict") != null) {
                fn.put("strict", f.get("strict"));
            }
            out.add(Map.of("type", "function", "function", fn));
        }
        return out;
    }

    /** The chat name of a tool a request names by its bare name: a namespaced function when only one namespace holds it. */
    static String chatToolName(Map<String, Object> body, String name) {
        if (!(body.get("tools") instanceof List<?> tools)) {
            return name;
        }
        for (Object o : tools) {
            if (o instanceof Map<?, ?> t && "function".equals(t.get("type")) && name.equals(t.get("name"))) {
                return name;
            }
        }
        String found = null;
        for (Object o : tools) {
            if (o instanceof Map<?, ?> t && "namespace".equals(t.get("type")) && t.get("tools") instanceof List<?> inner) {
                for (Object f : inner) {
                    if (f instanceof Map<?, ?> fm && name.equals(fm.get("name")) && found == null) {
                        found = t.get("name") + NAMESPACE_SEP + name;
                    }
                }
            }
        }
        return found == null ? name : found;
    }

    /** The name a function_call item is replayed under: {@code <namespace>__<name>} for a namespaced function. */
    static String chatNameOf(Map<?, ?> item) {
        String name = String.valueOf(item.get("name"));
        return item.get("namespace") instanceof String ns && !ns.isEmpty() ? ns + NAMESPACE_SEP + name : name;
    }

    // ── tool_search run by the client, and tools loaded after the request (defer_loading) ──

    static final String TOOL_SEARCH_FN = "tool_search";
    /** Marks, in the names set ({@link #customToolNames}), that the request has a client-executed tool_search. */
    static final String TOOL_SEARCH_MARK = "tool_search:client";

    /** A {@code tool_search} tool the client runs ({@code execution: client}); the server-run one is not bridged yet. */
    static boolean clientToolSearch(Object tool) {
        return tool instanceof Map<?, ?> t && "tool_search".equals(t.get("type")) && "client".equals(t.get("execution"));
    }

    /**
     * The chat function standing for a client-executed {@code tool_search}: the model calls it with the arguments its
     * {@code parameters} schema describes, and the answer is a {@code tool_search_call} item the client runs.
     */
    static Map<String, Object> toolSearchAsFunction(Map<String, Object> tool) {
        Map<String, Object> fn = new LinkedHashMap<>();
        fn.put("name", TOOL_SEARCH_FN);
        String description = tool.get("description") instanceof String s ? s : "";
        fn.put("description", description.isEmpty()
                ? "Search for additional tools to use. The client runs the search and loads the tools it finds." : description);
        fn.put("parameters", tool.get("parameters") instanceof Map<?, ?> p ? p : Map.of("type", "object", "properties", Map.of()));
        return Map.of("type", "function", "function", fn);
    }

    /**
     * The request's tools plus the tools its input loaded ({@code tool_search_output} and {@code additional_tools} items),
     * which a chat model sees whether or not they were deferred. A loaded tool the request already lists is not added twice.
     * Tools loaded by earlier turns (previous_response_id, conversation) are not known here.
     */
    @SuppressWarnings("unchecked")
    static List<Object> effectiveTools(Map<String, Object> body) {
        List<Object> out = new ArrayList<>();
        Set<String> seen = new java.util.HashSet<>();
        if (body.get("tools") instanceof List<?> l) {
            for (Object o : l) {
                out.add(o);
                if (o instanceof Map<?, ?> t && !Boolean.TRUE.equals(t.get("defer_loading"))) {
                    seen.add(toolKey(t));
                }
            }
        }
        List<Object> loaded = new ArrayList<>();
        if (body.get(LOADED_TOOLS_KEY) instanceof List<?> earlier) {
            loaded.addAll(earlier);
        }
        loadedToolsIn(body.get("input"), loaded);
        for (Object lt : loaded) {
            if (lt instanceof Map<?, ?> t) {
                Map<String, Object> undeferred = withoutDeferral((Map<String, Object>) t);
                if (seen.add(toolKey(undeferred))) {
                    out.add(undeferred);
                }
            }
        }
        return out;
    }

    /** Private request key: the tools earlier turns of the chain or conversation loaded (see {@link #withLoadedTools}). */
    static final String LOADED_TOOLS_KEY = "x_llmate_loaded_tools";

    /** The tools of the {@code tool_search_output} and {@code additional_tools} items of {@code items}, added to {@code into}. */
    private static void loadedToolsIn(Object items, List<Object> into) {
        if (!(items instanceof List<?> l)) {
            return;
        }
        for (Object o : l) {
            if (o instanceof Map<?, ?> it && ("tool_search_output".equals(it.get("type")) || "additional_tools".equals(it.get("type")))
                    && it.get("tools") instanceof List<?> tools) {
                into.addAll(tools);
            }
        }
    }

    /**
     * The request with the tools earlier turns loaded: a client continuing with {@code previous_response_id} or a
     * {@code conversation} sends only the new input, so the {@code tool_search_output} / {@code additional_tools} items of the
     * stored inputs of the chain (or the items of the conversation) are read back. The body itself is not changed.
     */
    private Map<String, Object> withLoadedTools(Map<String, Object> body) {
        List<Object> loaded = new ArrayList<>();
        if (body.get("previous_response_id") instanceof String prev) {
            List<List<Map<String, Object>>> chain = new ArrayList<>();
            Set<String> visited = new java.util.HashSet<>();
            for (int hops = 0; prev != null && hops < 100 && visited.add(prev); hops++) {
                var e = store.load(prev);
                if (e.isEmpty()) {
                    break;
                }
                List<Map<String, Object>> held = new ArrayList<>(e.get().inputItems());
                if (e.get().response() != null && e.get().response().get("output") instanceof List<?> out) {
                    out.forEach(o -> { if (o instanceof Map<?, ?> om) { held.add((Map<String, Object>) om); } });
                }
                chain.add(held);
                prev = e.get().response() != null && e.get().response().get("previous_response_id") instanceof String p ? p : null;
            }
            for (int i = chain.size() - 1; i >= 0; i--) { // oldest first
                loadedToolsIn(chain.get(i), loaded);
            }
        } else if (conversationId(body) != null) {
            conversations.load(conversationId(body)).ifPresent(c -> loadedToolsIn(c.items(), loaded));
        }
        if (loaded.isEmpty()) {
            return body;
        }
        Map<String, Object> m = new LinkedHashMap<>(body);
        m.put(LOADED_TOOLS_KEY, loaded);
        return m;
    }

    /** Identifies a tool: type and name; a namespace also by the (not deferred) functions it holds. */
    private static String toolKey(Map<?, ?> tool) {
        String key = tool.get("type") + ":" + tool.get("name");
        if ("namespace".equals(tool.get("type")) && tool.get("tools") instanceof List<?> inner) {
            key += inner.stream().filter(f -> f instanceof Map<?, ?> fm && !Boolean.TRUE.equals(fm.get("defer_loading")))
                    .map(f -> String.valueOf(((Map<?, ?>) f).get("name"))).sorted().toList();
        }
        return key;
    }

    /** The tool as loaded: no {@code defer_loading}, its functions neither. */
    @SuppressWarnings("unchecked")
    private static Map<String, Object> withoutDeferral(Map<String, Object> tool) {
        Map<String, Object> m = new LinkedHashMap<>(tool);
        m.remove("defer_loading");
        if (m.get("tools") instanceof List<?> inner) {
            List<Object> kept = new ArrayList<>();
            for (Object o : inner) {
                kept.add(o instanceof Map<?, ?> f ? withoutDeferral((Map<String, Object>) f) : o);
            }
            m.put("tools", kept);
        }
        return m;
    }

    /** The {@code tool_search_call} item of a model call to the client's tool_search function. */
    private static Map<String, Object> toolSearchCallItem(LlmToolCall t, String status) {
        Map<String, Object> args = Map.of();
        try {
            if (t.arguments() != null && !t.arguments().isBlank()) {
                args = MAPPER.readValue(t.arguments(), new com.fasterxml.jackson.core.type.TypeReference<Map<String, Object>>() { });
            }
        } catch (JsonProcessingException e) {
            // malformed arguments: an empty search, as the model gave nothing usable
        }
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", newId("tsc_"));
        m.put("type", "tool_search_call");
        m.put("call_id", t.id());
        m.put("execution", "client");
        m.put("arguments", args);
        m.put("status", status);
        return m;
    }

    private static String toolSearchArguments(Map<String, Object> item) {
        try {
            return MAPPER.writeValueAsString(item.get("arguments") == null ? Map.of() : item.get("arguments"));
        } catch (JsonProcessingException e) {
            return "{}";
        }
    }

    /** True for a tool_search item the client ran (or, with no {@code execution}, one that has a call id). */
    private static boolean clientToolSearchItem(Map<String, Object> item) {
        return "client".equals(item.get("execution")) || item.get("execution") == null && item.get("call_id") != null;
    }

    /** What a chat model reads for the tools a client's tool_search loaded. */
    private static String loadedToolsText(Object tools) {
        List<String> names = new ArrayList<>();
        if (tools instanceof List<?> l) {
            for (Object o : l) {
                if (o instanceof Map<?, ?> t) {
                    Object name = t.get("name");
                    if ("namespace".equals(t.get("type")) && t.get("tools") instanceof List<?> inner) {
                        for (Object f : inner) {
                            if (f instanceof Map<?, ?> fm && fm.get("name") != null) {
                                names.add(name + NAMESPACE_SEP + fm.get("name"));
                            }
                        }
                    } else if (name != null) {
                        names.add(String.valueOf(name));
                    }
                }
            }
        }
        return names.isEmpty() ? "No tools found." : "Loaded tools: " + String.join(", ", names) + ".";
    }

    /**
     * LiteLLM {@code convert_custom_tool_to_function_tool}: a function tool with one string parameter {@code content};
     * the grammar of {@code format} is appended to the description.
     */
    static Map<String, Object> customAsFunction(Map<String, Object> tool) {
        String name = tool.get("name") instanceof String s ? s : "";
        String description = tool.get("description") instanceof String s ? s : "";
        if (tool.get("format") instanceof Map<?, ?> f && f.get("definition") instanceof String def && !def.isEmpty()) {
            description += "\n\nFormat:\n```" + (f.get("syntax") instanceof String syn ? syn : "") + "\n" + def + "\n```";
        }
        Map<String, Object> fn = new LinkedHashMap<>();
        fn.put("name", name);
        fn.put("description", description);
        fn.put("parameters", Map.of("type", "object",
                "properties", Map.of("content", Map.of("type", "string", "description", "The " + name + " content following the specified format")),
                "required", List.of("content")));
        return Map.of("type", "function", "function", fn);
    }

    /** LiteLLM: a {@code custom_tool_call} input replayed as function arguments {@code {"content": input}}. */
    private static String wrapCustomInput(Object input) {
        String s = input == null ? "" : input.toString();
        if (s.isEmpty()) {
            return "";
        }
        try {
            return MAPPER.writeValueAsString(Map.of("content", s));
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    /** LiteLLM {@code unwrap_custom_tool_arguments}: the {@code content} string, else the arguments unchanged. */
    static String unwrapCustomArguments(String arguments) {
        if (arguments == null || arguments.isEmpty()) {
            return "";
        }
        try {
            if (MAPPER.readValue(arguments, Object.class) instanceof Map<?, ?> m && m.containsKey("content")) {
                return String.valueOf(m.get("content"));
            }
        } catch (Exception e) {
            // not JSON: returned as is
        }
        return arguments;
    }

    /** LiteLLM {@code build_tool_call_item_kwargs}: a {@code custom_tool_call} for a custom tool, else a {@code function_call}. */
    static Map<String, Object> toolCallItem(LlmToolCall t, String status, Set<String> custom) {
        if (TOOL_SEARCH_FN.equals(t.name()) && custom.contains(TOOL_SEARCH_MARK)) {
            return toolSearchCallItem(t, status);
        }
        if (custom.contains(NAMESPACE_MARK + t.name())) {
            Map<String, Object> m = functionCallItem(newId("fc_"), t, status);
            int sep = t.name().indexOf(NAMESPACE_SEP);
            m.put("name", t.name().substring(sep + NAMESPACE_SEP.length()));
            m.put("namespace", t.name().substring(0, sep));
            return m;
        }
        if (!custom.contains(t.name())) {
            return functionCallItem(newId("fc_"), t, status);
        }
        if (isBuiltinShell(t.name(), custom)) {
            return shellCallItem(t, status);
        }
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", newId("ctc_"));
        m.put("type", "custom_tool_call");
        m.put("status", status);
        m.put("call_id", t.id());
        m.put("name", t.name());
        m.put("input", "completed".equals(status) ? unwrapCustomArguments(t.arguments()) : "");
        return m;
    }

    // ── client-executed shell tools (shell with a local environment, local_shell) as function calls ──

    private static final Set<String> SHELL_TOOL_TYPES = Set.of("shell", "local_shell", "apply_patch", "computer", "computer_use_preview");

    private static final String BUILTIN_MARK = "builtin:";

    private static boolean isBuiltinShell(String name, Set<String> custom) {
        return SHELL_TOOL_TYPES.contains(name) && custom.contains(BUILTIN_MARK + name);
    }

    private static boolean isShellCall(Map<String, Object> item) {
        return "shell_call".equals(item.get("type")) || "local_shell_call".equals(item.get("type"))
                || "apply_patch_call".equals(item.get("type")) || "computer_call".equals(item.get("type"));
    }

    private static boolean isComputerTool(String name) {
        return "computer".equals(name) || "computer_use_preview".equals(name);
    }

    /** The function a chat model sees for a shell tool; its name is the tool type. */
    static Map<String, Object> shellAsFunction(String type) {
        Map<String, Object> props = new LinkedHashMap<>();
        Map<String, Object> params = new LinkedHashMap<>();
        String description;
        if (isComputerTool(type)) {
            Map<String, Object> act = new LinkedHashMap<>();
            act.put("type", "object");
            act.put("properties", Map.of(
                    "type", Map.of("type", "string", "enum", List.of("click", "double_click", "drag", "keypress", "move",
                            "screenshot", "scroll", "type", "wait")),
                    "x", Map.of("type", "integer"), "y", Map.of("type", "integer"),
                    "button", Map.of("type", "string", "enum", List.of("left", "right", "wheel", "back", "forward")),
                    "text", Map.of("type", "string", "description", "Text to type"),
                    "keys", Map.of("type", "array", "items", Map.of("type", "string")),
                    "scroll_x", Map.of("type", "integer"), "scroll_y", Map.of("type", "integer"),
                    "path", Map.of("type", "array", "items", Map.of("type", "object",
                            "properties", Map.of("x", Map.of("type", "integer"), "y", Map.of("type", "integer"))))));
            act.put("required", List.of("type"));
            props.put("action", act);
            params.put("required", List.of("action"));
            description = "Control the user's computer: one action (click, type, scroll, ...) per call. The client performs it and"
                    + " answers with a screenshot.";
        } else if ("apply_patch".equals(type)) {
            Map<String, Object> op = new LinkedHashMap<>();
            op.put("type", "object");
            op.put("properties", Map.of(
                    "type", Map.of("type", "string", "enum", List.of("create_file", "update_file", "delete_file")),
                    "path", Map.of("type", "string", "description", "File path relative to the workspace root"),
                    "diff", Map.of("type", "string", "description", "Diff to apply (omitted for delete_file)")));
            op.put("required", List.of("type", "path"));
            props.put("operation", op);
            params.put("required", List.of("operation"));
            description = "Create, update or delete a file with a diff. The client applies it and reports the outcome.";
        } else if ("shell".equals(type)) {
            props.put("commands", Map.of("type", "array", "items", Map.of("type", "string"), "description", "Shell commands to run"));
            props.put("timeout_ms", Map.of("type", "integer", "description", "Optional timeout in milliseconds"));
            props.put("max_output_length", Map.of("type", "integer", "description", "Optional maximum characters of output per command"));
            params.put("required", List.of("commands"));
            description = "Run shell commands on the user's machine. The client executes them and returns stdout, stderr and the exit code.";
        } else {
            props.put("command", Map.of("type", "array", "items", Map.of("type", "string"), "description", "Command and arguments (argv)"));
            props.put("env", Map.of("type", "object", "additionalProperties", Map.of("type", "string"), "description", "Environment variables"));
            props.put("timeout_ms", Map.of("type", "integer", "description", "Optional timeout in milliseconds"));
            props.put("working_directory", Map.of("type", "string", "description", "Optional working directory"));
            props.put("user", Map.of("type", "string", "description", "Optional user to run as"));
            params.put("required", List.of("command"));
            description = "Run a command on the user's machine. The client executes it and returns its output.";
        }
        params.put("type", "object");
        params.put("properties", props);
        Map<String, Object> fn = new LinkedHashMap<>();
        fn.put("name", type);
        fn.put("description", description);
        fn.put("parameters", params);
        return Map.of("type", "function", "function", fn);
    }

    /** {@code shell_call} / {@code local_shell_call} item of a function call to the shell function. */
    private static Map<String, Object> shellCallItem(LlmToolCall t, String status) {
        Map<String, Object> args = new LinkedHashMap<>();
        if ("completed".equals(status)) {
            try {
                if (t.arguments() != null && !t.arguments().isEmpty() && MAPPER.readValue(t.arguments(), Object.class) instanceof Map<?, ?> m) {
                    m.forEach((k, v) -> args.put(String.valueOf(k), v));
                }
            } catch (Exception e) {
                // malformed arguments: an empty action
            }
        }
        if (isComputerTool(t.name())) {
            Map<String, Object> cu = new LinkedHashMap<>();
            cu.put("id", newId("cu_"));
            cu.put("type", "computer_call");
            cu.put("call_id", t.id());
            cu.put("action", args.getOrDefault("action", Map.of()));
            cu.put("pending_safety_checks", List.of());
            cu.put("status", status);
            return cu;
        }
        if ("apply_patch".equals(t.name())) {
            Map<String, Object> ap = new LinkedHashMap<>();
            ap.put("id", newId("apc_"));
            ap.put("type", "apply_patch_call");
            ap.put("call_id", t.id());
            ap.put("status", status);
            ap.put("operation", args.getOrDefault("operation", Map.of()));
            return ap;
        }
        boolean local = "local_shell".equals(t.name());
        Map<String, Object> action = new LinkedHashMap<>();
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", newId(local ? "lsh_" : "sh_"));
        m.put("type", local ? "local_shell_call" : "shell_call");
        m.put("call_id", t.id());
        if (local) {
            action.put("type", "exec");
            action.put("command", args.getOrDefault("command", List.of()));
            action.put("env", args.getOrDefault("env", Map.of()));
            action.put("timeout_ms", args.get("timeout_ms"));
            action.put("user", args.get("user"));
            action.put("working_directory", args.get("working_directory"));
        } else {
            action.put("commands", args.getOrDefault("commands", List.of()));
            action.put("timeout_ms", args.get("timeout_ms"));
            action.put("max_output_length", args.get("max_output_length"));
            m.put("environment", Map.of("type", "local"));
        }
        m.put("action", action);
        m.put("status", status);
        return m;
    }

    /** The chat tool call a shell call item stands for. */
    private static LlmToolCall shellCallOf(Map<String, Object> item) {
        Map<String, Object> call = shellAsFunctionCall(item);
        @SuppressWarnings("unchecked")
        Map<String, Object> fn = (Map<String, Object>) call.get("function");
        return new LlmToolCall((String) call.get("call_id"), (String) fn.get("name"), (String) fn.get("arguments"));
    }

    /** A shell call item as the {@code function_call} item replayed to the chat model. */
    private static Map<String, Object> shellAsFunctionCall(Map<String, Object> item) {
        boolean local = "local_shell_call".equals(item.get("type"));
        boolean patch = "apply_patch_call".equals(item.get("type"));
        boolean computer = "computer_call".equals(item.get("type"));
        Map<String, Object> args = new LinkedHashMap<>();
        if (computer) {
            args.put("action", item.get("action") == null ? Map.of() : item.get("action"));
        } else if (patch) {
            args.put("operation", item.get("operation") == null ? Map.of() : item.get("operation"));
        } else if (item.get("action") instanceof Map<?, ?> a) {
            a.forEach((k, v) -> {
                if (v != null && !"type".equals(k)) {
                    args.put(String.valueOf(k), v);
                }
            });
        }
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("type", "function_call");
        m.put("call_id", item.get("call_id") != null ? item.get("call_id") : item.get("id"));
        m.put("name", computer ? "computer" : patch ? "apply_patch" : local ? "local_shell" : "shell");
        try {
            m.put("arguments", MAPPER.writeValueAsString(args));
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
        Map<String, Object> fn = new LinkedHashMap<>();
        fn.put("name", m.get("name"));
        fn.put("arguments", m.get("arguments"));
        m.put("function", fn);
        return m;
    }

    /** The text a chat model reads for a shell output item. */
    private static String shellOutputText(Map<String, Object> item) {
        if ("apply_patch_call_output".equals(item.get("type"))) {
            return "status: " + item.get("status") + (item.get("output") == null ? "" : "\n" + item.get("output"));
        }
        if (item.get("output") instanceof String s) {
            return s; // local_shell_call_output
        }
        StringBuilder sb = new StringBuilder();
        if (item.get("output") instanceof List<?> chunks) {
            for (Object o : chunks) {
                if (!(o instanceof Map<?, ?> c)) {
                    continue;
                }
                if (sb.length() > 0) {
                    sb.append('\n');
                }
                sb.append("stdout:\n").append(c.get("stdout") == null ? "" : c.get("stdout"))
                        .append("\nstderr:\n").append(c.get("stderr") == null ? "" : c.get("stderr")).append('\n');
                if (c.get("outcome") instanceof Map<?, ?> oc && "timeout".equals(oc.get("type"))) {
                    sb.append("timed out");
                } else if (c.get("outcome") instanceof Map<?, ?> oc) {
                    sb.append("exit code: ").append(oc.get("exit_code"));
                }
            }
        }
        return sb.toString();
    }

    /** {@code response.incomplete} for a response cut short, else {@code response.completed}. */
    private static ServerSentEvent<String> finalEvent(int[] seq, Map<String, Object> resp) {
        return ev(seq, "incomplete".equals(resp.get("status")) ? "response.incomplete" : "response.completed", Map.of("response", resp));
    }

    private static Map<String, Object> messageItem(String id, String text, String status) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id);
        m.put("type", "message");
        m.put("status", status);
        m.put("role", "assistant");
        m.put("content", "completed".equals(status) || !text.isEmpty() ? List.of(textPart(text)) : List.of());
        return m;
    }

    private static Map<String, Object> refusalPart(String refusal) {
        Map<String, Object> p = new LinkedHashMap<>();
        p.put("type", "refusal");
        p.put("refusal", refusal);
        return p;
    }

    private static Map<String, Object> textPart(String text) {
        Map<String, Object> p = new LinkedHashMap<>();
        p.put("type", "output_text");
        p.put("text", text);
        p.put("annotations", List.of());
        p.put("logprobs", List.of()); // required by the spec; no adapter returns logprobs yet
        return p;
    }

    private static Map<String, Object> functionCallItem(String id, LlmToolCall t, String status) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id);
        m.put("type", "function_call");
        m.put("status", status);
        m.put("call_id", t.id());
        m.put("name", t.name());
        m.put("arguments", t.arguments());
        return m;
    }

    static Map<String, Object> usage(LlmUsage u) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("input_tokens", u.getPromptTokens());
        m.put("input_tokens_details", Map.of("cached_tokens", u.getCachedTokens(), "cache_write_tokens", u.getCacheCreationTokens()));
        m.put("output_tokens", u.getCompletionTokens());
        m.put("output_tokens_details", Map.of("reasoning_tokens", u.getReasoningTokens()));
        m.put("total_tokens", u.getTotalTokens());
        return m;
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> withLead(Map<?, ?> lead, List<Map<String, Object>> output) {
        List<Map<String, Object>> all = new ArrayList<>();
        all.add((Map<String, Object>) lead);
        all.addAll(output);
        return all;
    }

    /** The {@code response} object: request echo plus {@code output} and {@code usage}. */
    static Map<String, Object> response(Map<String, Object> req, String id, String model, long created, String status,
            String incompleteReason, List<Map<String, Object>> output, LlmUsage usage) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id);
        m.put("object", "response");
        m.put("access_programs", null);
        m.put("created_at", created);
        m.put("status", status);
        m.put("error", null);
        m.put("incomplete_details", incompleteReason == null ? null : Map.of("reason", incompleteReason));
        m.put("instructions", req.get("instructions"));
        m.put("max_output_tokens", req.get("max_output_tokens"));
        m.put("max_tool_calls", req.get("max_tool_calls"));
        m.put("model", model != null ? model : req.get("model"));
        m.put("output", req.get(COMPACTION_KEY) instanceof Map<?, ?> cmp && output != null && !output.isEmpty()
                ? withLead(cmp, output) : output);
        m.put("parallel_tool_calls", req.getOrDefault("parallel_tool_calls", true));
        m.put("previous_response_id", req.get("previous_response_id"));
        m.put("conversation", conversationId(req) == null ? null : Map.of("id", conversationId(req)));
        m.put("store", !Boolean.FALSE.equals(req.get("store")));
        m.put("temperature", req.get("temperature"));
        m.put("text", req.getOrDefault("text", Map.of("format", Map.of("type", "text"))));
        m.put("tool_choice", req.getOrDefault("tool_choice", "auto"));
        m.put("tools", req.getOrDefault("tools", List.of()));
        m.put("top_p", req.get("top_p"));
        m.put("truncation", req.get("truncation") == null ? "disabled" : req.get("truncation"));
        m.put("usage", usage == null ? null : usage(usage));
        m.put("user", req.get("user"));
        m.put("metadata", req.getOrDefault("metadata", Map.of()));
        return m;
    }

    // ── streaming ────────────────────────────────────────────────────

    static Flux<ServerSentEvent<String>> replay(Map<String, Object> resp) {
        return Flux.fromIterable(replayEvents(resp));
    }

    @SuppressWarnings("unchecked")
    /** The events of one output item at {@code idx}: its added, in-progress, delta and done events, as a replay sends them. */
    static void itemEvents(List<ServerSentEvent<String>> out, int[] seq, Map<String, Object> item, int idx) {
        String type = String.valueOf(item.get("type"));
        String id = String.valueOf(item.get("id"));
        Map<String, Object> pending = new LinkedHashMap<>(item);
        switch (type) {
            case "message" -> {
                pending.put("status", "in_progress");
                pending.put("content", List.of());
                out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                int ci = 0;
                for (Map<String, Object> part : (List<Map<String, Object>>) item.get("content")) {
                    if ("refusal".equals(part.get("type"))) {
                        out.add(ev(seq, "response.content_part.added", fields("item_id", id, "output_index", idx, "content_index", ci,
                                "part", refusalPart(""))));
                        out.add(ev(seq, "response.refusal.delta", fields("item_id", id, "output_index", idx, "content_index", ci, "delta", part.get("refusal"))));
                        out.add(ev(seq, "response.refusal.done", fields("item_id", id, "output_index", idx, "content_index", ci, "refusal", part.get("refusal"))));
                        out.add(ev(seq, "response.content_part.done", fields("item_id", id, "output_index", idx, "content_index", ci, "part", part)));
                        ci++;
                        continue;
                    }
                    String text = String.valueOf(part.get("text"));
                    out.add(ev(seq, "response.content_part.added", fields("item_id", id, "output_index", idx, "content_index", ci,
                            "part", textPart(""))));
                    out.add(ev(seq, "response.output_text.delta", fields("item_id", id, "output_index", idx, "content_index", ci, "delta", text, "logprobs", List.of())));
                    out.add(ev(seq, "response.output_text.done", fields("item_id", id, "output_index", idx, "content_index", ci, "text", text, "logprobs", List.of())));
                    out.add(ev(seq, "response.content_part.done", fields("item_id", id, "output_index", idx, "content_index", ci, "part", part)));
                    ci++;
                }
            }
            case "reasoning" -> {
                pending.put("status", "in_progress");
                if (isRawReasoning(item)) {
                    String raw = String.valueOf(((Map<String, Object>) ((List<?>) item.get("content")).get(0)).get("text"));
                    pending.put("content", List.of());
                    out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                    out.add(ev(seq, "response.reasoning_text.delta", fields("item_id", id, "output_index", idx, "content_index", 0, "delta", raw)));
                    out.add(ev(seq, "response.reasoning_text.done", fields("item_id", id, "output_index", idx, "content_index", 0, "text", raw)));
                    break;
                }
                pending.put("summary", List.of());
                String text = summaryText(item);
                out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                out.add(ev(seq, "response.reasoning_summary_part.added", fields("item_id", id, "output_index", idx, "summary_index", 0,
                        "part", summaryPart(""))));
                out.add(ev(seq, "response.reasoning_summary_text.delta", fields("item_id", id, "output_index", idx, "summary_index", 0, "delta", text)));
                out.add(ev(seq, "response.reasoning_summary_text.done", fields("item_id", id, "output_index", idx, "summary_index", 0, "text", text)));
                out.add(ev(seq, "response.reasoning_summary_part.done", fields("item_id", id, "output_index", idx, "summary_index", 0,
                        "part", summaryPart(text))));
            }
            case "function_call" -> {
                pending.put("status", "in_progress");
                pending.put("arguments", "");
                out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                out.add(ev(seq, "response.function_call_arguments.delta", fields("item_id", id, "output_index", idx, "delta", item.get("arguments"))));
                out.add(ev(seq, "response.function_call_arguments.done", fields("item_id", id, "output_index", idx, "arguments", item.get("arguments"))));
            }
            case "mcp_call" -> {
                pending.put("status", "in_progress");
                pending.put("arguments", "");
                pending.put("output", null);
                pending.put("error", null);
                out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                out.add(ev(seq, "response.mcp_call_arguments.delta", fields("item_id", id, "output_index", idx, "delta", item.get("arguments"))));
                out.add(ev(seq, "response.mcp_call_arguments.done", fields("item_id", id, "output_index", idx, "arguments", item.get("arguments"))));
                out.add(ev(seq, item.get("error") == null ? "response.mcp_call.completed" : "response.mcp_call.failed",
                        fields("item_id", id, "output_index", idx)));
            }
            case "mcp_list_tools" -> {
                pending.put("tools", List.of());
                out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                out.add(ev(seq, "response.mcp_list_tools.in_progress", fields("item_id", id, "output_index", idx)));
                out.add(ev(seq, "response.mcp_list_tools.completed", fields("item_id", id, "output_index", idx)));
            }
            case "file_search_call" -> {
                pending.put("status", "in_progress");
                out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                out.add(ev(seq, "response.file_search_call.in_progress", fields("item_id", id, "output_index", idx)));
                out.add(ev(seq, "response.file_search_call.searching", fields("item_id", id, "output_index", idx)));
                out.add(ev(seq, "response.file_search_call.completed", fields("item_id", id, "output_index", idx)));
            }
            case "web_search_call" -> {
                pending.put("status", "in_progress");
                out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                out.add(ev(seq, "response.web_search_call.in_progress", fields("item_id", id, "output_index", idx)));
                out.add(ev(seq, "response.web_search_call.searching", fields("item_id", id, "output_index", idx)));
                out.add(ev(seq, "response.web_search_call.completed", fields("item_id", id, "output_index", idx)));
            }
            case "code_interpreter_call" -> {
                String code = item.get("code") == null ? "" : String.valueOf(item.get("code"));
                pending.put("status", "in_progress");
                pending.put("code", "");
                pending.put("outputs", null);
                out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                out.add(ev(seq, "response.code_interpreter_call.in_progress", fields("item_id", id, "output_index", idx)));
                out.add(ev(seq, "response.code_interpreter_call_code.delta", fields("item_id", id, "output_index", idx, "delta", code)));
                out.add(ev(seq, "response.code_interpreter_call_code.done", fields("item_id", id, "output_index", idx, "code", code)));
                out.add(ev(seq, "response.code_interpreter_call.interpreting", fields("item_id", id, "output_index", idx)));
                out.add(ev(seq, "response.code_interpreter_call.completed", fields("item_id", id, "output_index", idx)));
            }
            case "image_generation_call" -> {
                pending.put("status", "in_progress");
                pending.put("result", null);
                out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
                out.add(ev(seq, "response.image_generation_call.in_progress", fields("item_id", id, "output_index", idx)));
                out.add(ev(seq, "response.image_generation_call.generating", fields("item_id", id, "output_index", idx)));
                out.add(ev(seq, "response.image_generation_call.completed", fields("item_id", id, "output_index", idx)));
            }
            default -> out.add(ev(seq, "response.output_item.added", fields("output_index", idx, "item", pending)));
        }
        out.add(ev(seq, "response.output_item.done", fields("output_index", idx, "item", item)));
    }

    static List<ServerSentEvent<String>> replayEvents(Map<String, Object> resp) {
        int[] seq = {0};
        List<ServerSentEvent<String>> out = new ArrayList<>();
        Map<String, Object> started = new LinkedHashMap<>(resp);
        started.put("status", "in_progress");
        started.put("output", List.of());
        started.put("usage", null);
        out.add(ev(seq, "response.created", Map.of("response", started)));
        out.add(ev(seq, "response.in_progress", Map.of("response", started)));
        List<Map<String, Object>> output = (List<Map<String, Object>>) resp.get("output");
        int idx = 0;
        for (Map<String, Object> item : output) {
            itemEvents(out, seq, item, idx);
            idx++;
        }
        out.add(ev(seq, "response.completed", Map.of("response", resp)));
        return out;
    }

    /**
     * A streamed answer; with a bridged web_search, the web_search_call item is opened first (its events, then the answer
     * at the next index). Its sources are not known yet, so they are left out of the streamed item.
     */
    static Flux<ServerSentEvent<String>> webSearchSse(Flux<LlmStreamChunk> chunks, Map<String, Object> req, String requestedModel,
            String respId, Saver saver) {
        return webSearchSse(chunks, req, requestedModel, respId, saver, new int[] {0});
    }

    /** As above, numbering the events from the shared {@code seq} counter. */
    static Flux<ServerSentEvent<String>> webSearchSse(Flux<LlmStreamChunk> chunks, Map<String, Object> req, String requestedModel,
            String respId, Saver saver, int[] seq) {
        if (!hasWebSearch(req)) {
            return sse(chunks, req, requestedModel, respId, saver, seq, 0, List.of(), true, List.of());
        }
        long created = System.currentTimeMillis() / 1000;
        List<ServerSentEvent<String>> lead = new ArrayList<>();
        lead.add(ev(seq, "response.created", Map.of("response", response(req, respId, requestedModel, created, "in_progress", null, List.of(), null))));
        lead.add(ev(seq, "response.in_progress", Map.of("response", response(req, respId, requestedModel, created, "in_progress", null, List.of(), null))));
        Map<String, Object> ws = webSearchItem(newId("ws_"), "completed", List.of(), false);
        itemEvents(lead, seq, ws, 0);
        return Flux.fromIterable(lead).concatWith(sse(chunks, req, requestedModel, respId, saver, seq, 1, List.of(ws), false, List.of()));
    }

    /**
     * Chunks as typed Responses events, each with a {@code sequence_number}; no {@code [DONE]} terminator. Reasoning text
     * opens a {@code reasoning} output item (summary events) that is closed when the answer text starts or the stream ends.
     */
    static Flux<ServerSentEvent<String>> sse(Flux<LlmStreamChunk> chunks, Map<String, Object> req, String requestedModel,
            String respId, Saver saver) {
        return sse(chunks, req, requestedModel, respId, saver, new int[] {0}, 0, List.of(), true, List.of());
    }

    /**
     * As {@link #sse(Flux, Map, String, String, Saver)} for one model round of a longer answer: the sequence counter is shared
     * with the caller, output indices start at {@code firstIndex} after the {@code prior} output items, and the opening events
     * are sent only when {@code withHead}. The completed output is {@code prior} followed by this round's items. The
     * {@code citations} are annotations added when the text ends (their index is set to the text's end).
     */
    static Flux<ServerSentEvent<String>> sse(Flux<LlmStreamChunk> chunks, Map<String, Object> req, String requestedModel,
            String respId, Saver saver, int[] seq, int firstIndex, List<Map<String, Object>> prior, boolean withHead,
            List<Map<String, Object>> citations) {
        long created = System.currentTimeMillis() / 1000;
        String msgId = newId("msg_");
        String[] model = {requestedModel};
        StringBuilder text = new StringBuilder();
        StringBuilder reasoning = new StringBuilder();
        String[] reasoningId = {null};
        int[] reasoningIdx = {-1};
        boolean[] reasoningOpen = {false};
        List<LlmToolCall> calls = new ArrayList<>();
        boolean[] started = {false};
        int[] msgIdx = {-1};
        int[] nextIdx = {firstIndex};
        List<Map<String, Object>> annots = new ArrayList<>();
        // completed items by output_index (reasoning and message may be interleaved, so the order is kept explicitly)
        java.util.TreeMap<Integer, Map<String, Object>> done = new java.util.TreeMap<>();
        Set<String> custom = customToolNames(req);
        String[] finish = {null};
        // the message item is opened by a text or a refusal delta; the text part (started) and the refusal part are separate
        boolean[] itemOpen = {false};
        boolean[] refusalOpen = {false};
        boolean[] audioSeen = {false};
        boolean[] transcriptSeen = {false};
        int[] refusalCi = {0};
        int[] textCi = {0};
        int[] partCount = {0}; // each content part of the message gets the next content_index, in the order it opens
        StringBuilder refusal = new StringBuilder();
        java.util.function.Consumer<List<ServerSentEvent<String>>> openItem = o -> {
            if (!itemOpen[0]) {
                itemOpen[0] = true;
                msgIdx[0] = nextIdx[0]++;
                o.add(ev(seq, "response.output_item.added", Map.of("output_index", msgIdx[0], "item", messageItem(msgId, "", "in_progress"))));
            }
        };
        java.util.function.Consumer<List<ServerSentEvent<String>>> openText = o -> {
            openItem.accept(o);
            if (!started[0]) {
                started[0] = true;
                textCi[0] = partCount[0]++;
                o.add(ev(seq, "response.content_part.added", fields("item_id", msgId, "output_index", msgIdx[0], "content_index", textCi[0],
                        "part", textPart(""))));
            }
        };

        Flux<ServerSentEvent<String>> head = Flux.defer(() -> Flux.just(
                ev(seq, "response.created", Map.of("response", response(req, respId, model[0], created, "in_progress", null, List.of(), null))),
                ev(seq, "response.in_progress", Map.of("response", response(req, respId, model[0], created, "in_progress", null, List.of(), null)))));

        Flux<ServerSentEvent<String>> body = chunks.concatMap(c -> {
            if (c.getModel() != null) {
                model[0] = c.getModel();
            }
            if (c.getFinishReason() != null) {
                finish[0] = c.getFinishReason().toLowerCase(Locale.ROOT);
            }
            List<ServerSentEvent<String>> out = new ArrayList<>();
            String r = c.getReasoningDelta();
            if (r != null && !r.isEmpty()) {
                if (!reasoningOpen[0]) {
                    reasoningOpen[0] = true;
                    reasoningId[0] = newId("rs_");
                    reasoningIdx[0] = nextIdx[0]++;
                    reasoning.setLength(0);
                    out.add(ev(seq, "response.output_item.added", Map.of("output_index", reasoningIdx[0],
                            "item", reasoningTextItem(reasoningId[0], "", "in_progress"))));
                }
                reasoning.append(r);
                out.add(ev(seq, "response.reasoning_text.delta", fields("item_id", reasoningId[0],
                        "output_index", reasoningIdx[0], "content_index", 0, "delta", r)));
            }
            String rf = c.getRefusalDelta();
            if (rf != null && !rf.isEmpty()) {
                if (reasoningOpen[0]) {
                    done.put(reasoningIdx[0], closeReasoning(out, seq, reasoningId[0], reasoningIdx[0], reasoning.toString()));
                    reasoningOpen[0] = false;
                }
                openItem.accept(out);
                if (!refusalOpen[0]) {
                    refusalOpen[0] = true;
                    refusalCi[0] = partCount[0]++;
                    out.add(ev(seq, "response.content_part.added", fields("item_id", msgId, "output_index", msgIdx[0],
                            "content_index", refusalCi[0], "part", refusalPart(""))));
                }
                refusal.append(rf);
                out.add(ev(seq, "response.refusal.delta", fields("item_id", msgId, "output_index", msgIdx[0],
                        "content_index", refusalCi[0], "delta", rf)));
            }
            Map<String, Object> audio = c.getAudioDelta();
            if (audio != null && audio.get("data") instanceof String data && !data.isEmpty()) {
                audioSeen[0] = true;
                out.add(ev(seq, "response.audio.delta", fields("response_id", respId, "delta", data)));
            }
            String transcript = audio != null && audio.get("transcript") instanceof String t ? t : null;
            String d = c.getDeltaContent();
            if (transcript != null && !transcript.isEmpty()) {
                // the transcript is the text of an audio answer: its own events, and the message text (spec-valid output)
                transcriptSeen[0] = true;
                out.add(ev(seq, "response.audio.transcript.delta", fields("response_id", respId, "delta", transcript)));
                d = d == null || d.isEmpty() ? transcript : d + transcript;
            }
            if (d != null && !d.isEmpty()) {
                if (reasoningOpen[0]) {
                    done.put(reasoningIdx[0], closeReasoning(out, seq, reasoningId[0], reasoningIdx[0], reasoning.toString()));
                    reasoningOpen[0] = false;
                }
                openText.accept(out);
                text.append(d);
                out.add(ev(seq, "response.output_text.delta", fields("item_id", msgId, "output_index", msgIdx[0], "content_index", textCi[0], "delta", d, "logprobs", List.of())));
            }
            if (c.getAnnotations() != null && !c.getAnnotations().isEmpty()) {
                List<Map<String, Object>> converted = outputAnnotations(c.getAnnotations());
                if (!converted.isEmpty() && reasoningOpen[0]) {
                    done.put(reasoningIdx[0], closeReasoning(out, seq, reasoningId[0], reasoningIdx[0], reasoning.toString()));
                    reasoningOpen[0] = false;
                }
                for (Map<String, Object> a : converted) {
                    openText.accept(out);
                    annots.add(a);
                    out.add(ev(seq, "response.output_text.annotation.added", fields("item_id", msgId, "output_index", msgIdx[0],
                            "content_index", textCi[0], "annotation_index", annots.size() - 1, "annotation", a)));
                }
            }
            if (c.getToolCalls() != null) {
                calls.addAll(c.getToolCalls());
            }
            if (c.isFinished()) {
                if (reasoningOpen[0]) {
                    done.put(reasoningIdx[0], closeReasoning(out, seq, reasoningId[0], reasoningIdx[0], reasoning.toString()));
                    reasoningOpen[0] = false;
                }
                if (transcriptSeen[0]) {
                    out.add(ev(seq, "response.audio.transcript.done", fields("response_id", respId)));
                }
                if (audioSeen[0]) {
                    out.add(ev(seq, "response.audio.done", fields("response_id", respId)));
                }
                for (Map<String, Object> cit : citations) {
                    openText.accept(out);
                    Map<String, Object> a = new LinkedHashMap<>(cit);
                    if ("url_citation".equals(cit.get("type"))) {
                        a.put("start_index", 0);
                        a.put("end_index", text.length());
                    } else {
                        a.put("index", text.length());
                    }
                    annots.add(a);
                    out.add(ev(seq, "response.output_text.annotation.added", fields("item_id", msgId, "output_index", msgIdx[0],
                            "content_index", textCi[0], "annotation_index", annots.size() - 1, "annotation", a)));
                }
                if (itemOpen[0]) {
                    List<Object> parts = new ArrayList<>();
                    if (started[0]) {
                        String full = text.toString();
                        Map<String, Object> part = textPart(full);
                        if (!annots.isEmpty()) {
                            part.put("annotations", annots);
                        }
                        out.add(ev(seq, "response.output_text.done", fields("item_id", msgId, "output_index", msgIdx[0], "content_index", textCi[0], "text", full, "logprobs", List.of())));
                        out.add(ev(seq, "response.content_part.done", fields("item_id", msgId, "output_index", msgIdx[0], "content_index", textCi[0], "part", part)));
                        parts.add(part);
                    }
                    int textPos = parts.size() - 1;
                    if (refusalOpen[0]) {
                        Map<String, Object> rp = refusalPart(refusal.toString());
                        out.add(ev(seq, "response.refusal.done", fields("item_id", msgId, "output_index", msgIdx[0],
                                "content_index", refusalCi[0], "refusal", refusal.toString())));
                        out.add(ev(seq, "response.content_part.done", fields("item_id", msgId, "output_index", msgIdx[0],
                                "content_index", refusalCi[0], "part", rp)));
                        parts.add(started[0] && refusalCi[0] < textCi[0] ? textPos : parts.size(), rp); // content order = content_index order
                    }
                    Map<String, Object> item = messageItem(msgId, "", "completed");
                    item.put("content", parts);
                    out.add(ev(seq, "response.output_item.done", Map.of("output_index", msgIdx[0], "item", item)));
                    done.put(msgIdx[0], item);
                }
                int idx = nextIdx[0];
                for (LlmToolCall t : calls) {
                    if (isBuiltinShell(t.name(), custom)) {
                        Map<String, Object> item = toolCallItem(t, "completed", custom);
                        Map<String, Object> pending = new LinkedHashMap<>(item);
                        pending.put("status", "in_progress");
                        out.add(ev(seq, "response.output_item.added", Map.of("output_index", idx, "item", pending)));
                        out.add(ev(seq, "response.output_item.done", Map.of("output_index", idx, "item", item)));
                        done.put(idx, item);
                        idx++;
                        continue;
                    }
                    if (custom.contains(t.name())) {
                        Map<String, Object> item = toolCallItem(t, "completed", custom);
                        Map<String, Object> pending = new LinkedHashMap<>(item);
                        pending.put("status", "in_progress");
                        pending.put("input", "");
                        Object id = item.get("id");
                        out.add(ev(seq, "response.output_item.added", Map.of("output_index", idx, "item", pending)));
                        out.add(ev(seq, "response.custom_tool_call_input.delta", fields("item_id", id, "output_index", idx, "delta", item.get("input"))));
                        out.add(ev(seq, "response.custom_tool_call_input.done", fields("item_id", id, "output_index", idx, "input", item.get("input"))));
                        out.add(ev(seq, "response.output_item.done", Map.of("output_index", idx, "item", item)));
                        done.put(idx, item);
                        idx++;
                        continue;
                    }
                    String fcId = newId("fc_");
                    Map<String, Object> pending = functionCallItem(fcId, new LlmToolCall(t.id(), t.name(), ""), "in_progress");
                    out.add(ev(seq, "response.output_item.added", Map.of("output_index", idx, "item", pending)));
                    out.add(ev(seq, "response.function_call_arguments.delta", fields("item_id", fcId, "output_index", idx, "delta", t.arguments())));
                    out.add(ev(seq, "response.function_call_arguments.done", fields("item_id", fcId, "output_index", idx, "arguments", t.arguments())));
                    Map<String, Object> item = functionCallItem(fcId, t, "completed");
                    out.add(ev(seq, "response.output_item.done", Map.of("output_index", idx, "item", item)));
                    done.put(idx, item);
                    idx++;
                }
                if (done.isEmpty()) {
                    done.put(firstIndex, messageItem(msgId, "", "completed"));
                }
                List<Map<String, Object>> output = new ArrayList<>(prior);
                output.addAll(done.values());
                String cutReason = switch (finish[0] == null ? "" : finish[0]) {
                    case "length", "max_tokens" -> "max_output_tokens";
                    case "content_filter" -> "content_filter";
                    default -> null;
                };
                Map<String, Object> fin = response(req, respId, model[0], created, cutReason == null ? "completed" : "incomplete",
                        cutReason, output, c.getUsage());
                saver.save(fin, answerOf(output));
                out.add(finalEvent(seq, fin));
            }
            return Flux.fromIterable(out);
        });
        return (withHead ? head : Flux.<ServerSentEvent<String>>empty()).concatWith(body).onErrorResume(e -> {
            LlmErrorCode code = e instanceof LlmException le ? le.getErrorCode() : LlmErrorCode.LLM_INTERNAL_ERROR;
            return Flux.just(ev(seq, "error", fields("code", OpenAiErrors.codeOf(code), "message", String.valueOf(e.getMessage()), "param", null)));
        });
    }

    /** Ends a streamed raw reasoning item: reasoning_text done and item done events; returns the completed item. */
    private static Map<String, Object> closeReasoning(List<ServerSentEvent<String>> out, int[] seq, String id, int idx, String text) {
        out.add(ev(seq, "response.reasoning_text.done", fields("item_id", id, "output_index", idx, "content_index", 0, "text", text)));
        Map<String, Object> item = reasoningTextItem(id, text, "completed");
        out.add(ev(seq, "response.output_item.done", Map.of("output_index", idx, "item", item)));
        return item;
    }

    /**
     * A {@code reasoning} output item holding the model's raw chain of thought ({@code reasoning_content}) as one
     * {@code reasoning_text} content part; the summary stays empty. Empty text: no content yet.
     */
    static Map<String, Object> reasoningTextItem(String id, String text, String status) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id);
        m.put("type", "reasoning");
        m.put("status", status);
        m.put("summary", List.of());
        m.put("content", "completed".equals(status) || !text.isEmpty() ? List.of(reasoningTextPart(text)) : List.of());
        return m;
    }

    private static Map<String, Object> reasoningTextPart(String text) {
        Map<String, Object> p = new LinkedHashMap<>();
        p.put("type", "reasoning_text");
        p.put("text", text);
        return p;
    }

    /** True for a {@code reasoning} item whose text is raw chain of thought in {@code content} (see {@link #reasoningTextItem}). */
    static boolean isRawReasoning(Map<String, Object> item) {
        return item.get("content") instanceof List<?> parts && !parts.isEmpty();
    }

    /** A {@code reasoning} output item with one {@code summary_text} part (empty text: no summary yet). */
    static Map<String, Object> reasoningItem(String id, String text, String status) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id);
        m.put("type", "reasoning");
        m.put("status", status);
        m.put("summary", "completed".equals(status) || !text.isEmpty() ? List.of(summaryPart(text)) : List.of());
        return m;
    }

    private static Map<String, Object> summaryPart(String text) {
        Map<String, Object> p = new LinkedHashMap<>();
        p.put("type", "summary_text");
        p.put("text", text);
        return p;
    }

    /** Joined text of a reasoning item's summary parts. */
    @SuppressWarnings("unchecked")
    static String summaryText(Map<String, Object> item) {
        StringBuilder sb = new StringBuilder();
        if (item.get("summary") instanceof List<?> parts) {
            for (Object p : parts) {
                if (p instanceof Map<?, ?> pm && pm.get("text") != null) {
                    sb.append(pm.get("text"));
                }
            }
        }
        return sb.toString();
    }

    private static Map<String, Object> fields(Object... kv) {
        Map<String, Object> m = new LinkedHashMap<>();
        for (int i = 0; i < kv.length; i += 2) {
            m.put((String) kv[i], kv[i + 1]);
        }
        return m;
    }

    private static ServerSentEvent<String> ev(int[] seq, String type, Map<String, Object> payload) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("type", type);
        m.putAll(payload);
        m.put("sequence_number", seq[0]++);
        try {
            return ServerSentEvent.<String>builder(MAPPER.writeValueAsString(m)).event(type).build();
        } catch (JsonProcessingException e) {
            throw new IllegalStateException(e);
        }
    }
}
