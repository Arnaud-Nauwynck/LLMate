package com.llmate.openai;

import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.routing.ContextWindowCheck;
import com.llmate.config.LlmateProperties;
import com.llmate.dto.ChatMessageDto;
import com.llmate.exception.LlmErrorCode;
import com.llmate.exception.LlmException;
import com.llmate.gateway.LlmGateway;
import com.llmate.model.*;
import com.llmate.routing.ClientHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.web.bind.annotation.*;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.*;

/**
 * OpenAI-compatible surface under {@code /v1}: chat completions (blocking and SSE), embeddings and models, in the
 * OpenAI wire format (snake_case, {@code object} fields, OpenAI error body, {@code [DONE]} terminator), so an
 * unmodified OpenAI SDK works with {@code base_url=http://host:8080/v1}. The native API stays under {@code /api/v1}.
 * The {@code Authorization} header is accepted and ignored (no auth, decision D3).
 */
@RestController
@RequestMapping("/v1")
public class OpenAiController {

    /** A 400 in OpenAI shape naming the offending parameter. */
    public static final class OpenAiBadRequest extends RuntimeException {
        private final String param;
        private final String code;

        public OpenAiBadRequest(String message, String param, String code) {
            super(message);
            this.param = param;
            this.code = code;
        }

        public String param() {
            return param;
        }

        public String code() {
            return code;
        }
    }

    /** A 403 in OpenAI shape for an operation LLMate does not perform (DELETE /v1/models/{model}). */
    public static final class OpenAiForbidden extends RuntimeException {
        private final String param;

        public OpenAiForbidden(String message, String param) {
            super(message);
            this.param = param;
        }

        public String param() {
            return param;
        }
    }

    /** A 404 in OpenAI shape for a missing stored resource. */
    public static final class OpenAiNotFound extends RuntimeException {
        private final String param;

        public OpenAiNotFound(String message, String param) {
            super(message);
            this.param = param;
        }

        public String param() {
            return param;
        }
    }

    private static final java.util.regex.Pattern EMPTY_CHOICES = java.util.regex.Pattern.compile("\"choices\"\\s*:\\s*\\[\\s*\\]");

    private static final ObjectMapper MAPPER = new ObjectMapper()
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false);

    private final LlmGateway gateway;
    private final LlmateProperties props;
    /** {@code created} of every model: LiteLLM's constant {@code DEFAULT_MODEL_CREATED_AT_TIME} (a stable value, not the startup time). */
    static final long MODEL_CREATED = 1677610602L;

    /** Where {@code store=true} completions are kept; null (not wired, as in unit tests) means nothing is stored. */
    private ChatCompletionStore completions;

    public OpenAiController(LlmGateway gateway, LlmateProperties props) {
        this.gateway = gateway;
        this.props = props;
    }

    @org.springframework.beans.factory.annotation.Autowired(required = false)
    public void setCompletionStore(ChatCompletionStore completions) {
        this.completions = completions;
    }

    /** Keeps a non-streamed completion and its request messages when the request said {@code store=true}. */
    private void storeCompletion(Map<String, Object> body, Map<String, Object> out) {
        if (completions == null || !Boolean.TRUE.equals(body.get("store")) || !(out.get("id") instanceof String id)) {
            return;
        }
        List<Map<String, Object>> messages = new ArrayList<>();
        if (body.get("messages") instanceof List<?> ms) {
            for (Object o : ms) {
                if (o instanceof Map<?, ?> m) {
                    Map<String, Object> copy = new LinkedHashMap<>();
                    m.forEach((k, v) -> copy.put(String.valueOf(k), v));
                    copy.putIfAbsent("id", id + "-" + messages.size());
                    messages.add(copy);
                }
            }
        }
        Map<String, Object> completion = new LinkedHashMap<>(out);
        completion.remove("moderation");
        if (body.get("metadata") instanceof Map<?, ?> md) {
            completion.put("metadata", new LinkedHashMap<>(md));
        }
        completions.save(id, new ChatCompletionStore.Entry(completion, messages));
    }

    // ── chat completions ─────────────────────────────────────────────

    @PostMapping("/chat/completions")
    public Mono<ResponseEntity<Object>> chatCompletions(@RequestBody Map<String, Object> body,
            @RequestHeader Map<String, String> headers) {
        LlmChatRequest req = toChatRequest(body, headers);
        Map<String, Object> moderation = moderationParam(body);
        // raw mode: a wire deployment forwards the caller's body as is; `moderation` is LLMate's to run, not the upstream's
        Map<String, Object> wireBody = new LinkedHashMap<>(body);
        wireBody.remove("moderation");
        req.setWireBody(wireBody);
        req.setWireMessagesSnapshot(String.valueOf(req.getMessages()));
        boolean stream = Boolean.TRUE.equals(body.get("stream"));
        if (!stream) {
            return Mono.fromCallable(() -> {
                LlmChatResponse r = gateway.chat(req);
                Map<String, Object> out = r.getWireBody() != null ? new LinkedHashMap<>(r.getWireBody()) : chatResponse(r);
                if (moderation != null) {
                    out.put("moderation", chatModeration(moderation, req, r, this::moderate));
                }
                storeCompletion(body, out);
                return withRateLimit(ResponseEntity.ok(), gateway, r.getServedBy()).contentType(MediaType.APPLICATION_JSON)
                        .<Object>body(out);
            }).subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic());
        }
        boolean includeUsage = body.get("stream_options") instanceof Map<?, ?> so && Boolean.TRUE.equals(so.get("include_usage"));
        java.util.function.Function<String, Map<String, Object>> streamModeration = moderation == null ? null
                : outputText -> streamModeration(moderation, req, outputText, this::moderate);
        boolean store = completions != null && Boolean.TRUE.equals(body.get("store"));
        return gateway.chatStreamPlanAsync(req).map(plan -> {
            Flux<LlmStreamChunk> chunks = plan.flux();
            if (store) {
                // rebuild the completion from the chunks and keep it once the stream has ended normally
                StreamedCompletion collected = new StreamedCompletion(req.getModel());
                chunks = chunks.doOnNext(collected::accept).doOnComplete(() -> storeCompletion(body, collected.toCompletion()));
            }
            return withRateLimit(ResponseEntity.ok(), gateway, plan.primary())
                    .contentType(MediaType.TEXT_EVENT_STREAM)
                    .header("x-llmate-primary", plan.primary())
                    .<Object>body(withObfuscation(sse(chunks, req.getModel(), includeUsage, streamModeration), body));
        });
    }

    /**
     * OpenAI {@code x-ratelimit-*} headers of the deployment behind {@code servedBy}: limit and remaining requests and
     * tokens per minute, only for the caps that are configured. The reset is the minute window length (a rolling window).
     */
    static Map<String, String> rateLimitHeaders(com.llmate.routing.DeploymentRegistry reg, String servedBy) {
        Map<String, String> h = new LinkedHashMap<>();
        reg.deploymentOfServedBy(servedBy).ifPresent(d -> {
            long[] rem = reg.remaining(d);
            if (d.rpm() > 0) {
                h.put("x-ratelimit-limit-requests", String.valueOf(d.rpm()));
                h.put("x-ratelimit-remaining-requests", String.valueOf(rem[com.llmate.routing.DeploymentRegistry.REMAINING_REQUESTS]));
                h.put("x-ratelimit-reset-requests", "60s");
            }
            if (d.tpm() > 0) {
                h.put("x-ratelimit-limit-tokens", String.valueOf(d.tpm()));
                h.put("x-ratelimit-remaining-tokens", String.valueOf(rem[com.llmate.routing.DeploymentRegistry.REMAINING_TOKENS]));
                h.put("x-ratelimit-reset-tokens", "60s");
            }
        });
        return h;
    }

    /** The rate-limit headers of {@code servedBy} added to a response under construction. */
    static ResponseEntity.BodyBuilder withRateLimit(ResponseEntity.BodyBuilder b, LlmGateway gateway, String servedBy) {
        rateLimitHeaders(gateway.router().deployments(), servedBy).forEach(b::header);
        return b;
    }

    /** The stream with its {@code obfuscation} padding, unless the request turned it off (see {@link StreamObfuscation}). */
    static Flux<ServerSentEvent<String>> withObfuscation(Flux<ServerSentEvent<String>> events, Map<String, Object> body) {
        return StreamObfuscation.enabled(body) ? events.map(StreamObfuscation::apply) : events;
    }

    /** Chunks as {@code chat.completion.chunk} events, then the optional usage chunk, then {@code [DONE]}. */
    static Flux<ServerSentEvent<String>> sse(Flux<LlmStreamChunk> chunks, String requestedModel, boolean includeUsage) {
        return sse(chunks, requestedModel, includeUsage, null);
    }

    /**
     * As {@link #sse(Flux, String, boolean)}; with {@code moderation} (the answer's streamed text to its moderation object)
     * a final {@code moderation} chunk is sent after the usage chunk, before {@code [DONE]}.
     */
    static Flux<ServerSentEvent<String>> sse(Flux<LlmStreamChunk> chunks, String requestedModel, boolean includeUsage,
            java.util.function.Function<String, Map<String, Object>> moderation) {
        long created = System.currentTimeMillis() / 1000;
        String[] id = {null};
        String[] model = {requestedModel};
        boolean[] first = {true};
        boolean[] sawTools = {false};
        int[] toolIndex = {0};
        LlmUsage[] usage = {null};
        boolean[] rawUsage = {false};
        StringBuilder outputText = new StringBuilder();
        Flux<ServerSentEvent<String>> events = chunks.concatMap(c -> {
            if (c.getWireData() != null) {
                outputText.append(wireDeltaText(c.getWireData()));
                // raw frame of a wire deployment: verbatim, except the usage-only frame the caller did not ask for
                boolean usageOnly = c.getUsage() != null && EMPTY_CHOICES.matcher(c.getWireData()).find();
                if (usageOnly && !includeUsage) {
                    return Flux.empty();
                }
                rawUsage[0] |= usageOnly;
                return Flux.just(ServerSentEvent.<String>builder(c.getWireData()).build());
            }
            if (c.getId() != null && id[0] == null) {
                id[0] = c.getId();
            }
            if (c.getModel() != null) {
                model[0] = c.getModel();
            }
            List<Map<String, Object>> out = new ArrayList<>();
            Map<String, Object> delta = new LinkedHashMap<>();
            if (first[0]) {
                delta.put("role", "assistant");
                first[0] = false;
            }
            if (c.getDeltaContent() != null && !c.getDeltaContent().isEmpty()) {
                delta.put("content", c.getDeltaContent());
                outputText.append(c.getDeltaContent());
            }
            if (c.getReasoningDelta() != null && !c.getReasoningDelta().isEmpty()) {
                delta.put("reasoning_content", c.getReasoningDelta());
            }
            if (c.getAudioDelta() != null && !c.getAudioDelta().isEmpty()) {
                delta.put("audio", c.getAudioDelta());
            }
            if (c.getToolCalls() != null && !c.getToolCalls().isEmpty()) {
                sawTools[0] = true;
                List<Map<String, Object>> tcs = new ArrayList<>();
                for (LlmToolCall t : c.getToolCalls()) {
                    Map<String, Object> tc = new LinkedHashMap<>();
                    tc.put("index", toolIndex[0]++);
                    tc.put("id", t.id());
                    if (t.isCustom()) {
                        Map<String, Object> custom = new LinkedHashMap<>();
                        custom.put("name", t.name());
                        custom.put("input", t.arguments());
                        tc.put("type", LlmToolCall.TYPE_CUSTOM);
                        tc.put("custom", custom);
                    } else {
                        Map<String, Object> fn = new LinkedHashMap<>();
                        fn.put("name", t.name());
                        fn.put("arguments", t.arguments());
                        tc.put("type", LlmToolCall.TYPE_FUNCTION);
                        tc.put("function", fn);
                    }
                    tcs.add(tc);
                }
                delta.put("tool_calls", tcs);
            }
            if (c.isFinished()) {
                usage[0] = c.getUsage();
            }
            if (!delta.isEmpty() || c.isFinished()) {
                String finish = c.isFinished()
                        ? (sawTools[0] ? "tool_calls" : finishReason(c.getFinishReason(), false)) : null;
                out.add(chunk(id[0], created, model[0], delta, finish, null));
            }
            return Flux.fromIterable(out).map(OpenAiController::event);
        });
        Flux<ServerSentEvent<String>> usageTail = Flux.defer(() -> {
            if (includeUsage && usage[0] != null && !rawUsage[0]) {
                Map<String, Object> m = chunk(id[0], created, model[0], null, null, usage(usage[0]));
                m.put("choices", List.of());
                return Flux.just(event(m));
            }
            return Flux.empty();
        });
        // the moderation is run off the event loop: it calls the moderation models, which block
        Flux<ServerSentEvent<String>> moderationTail = moderation == null ? Flux.empty()
                : Mono.fromCallable(() -> {
                    Map<String, Object> m = chunk(id[0], created, model[0], null, null, null);
                    m.put("choices", List.of());
                    m.put("moderation", moderation.apply(outputText.toString()));
                    return event(m);
                }).subscribeOn(reactor.core.scheduler.Schedulers.boundedElastic()).flux();
        Flux<ServerSentEvent<String>> done = Flux.just(ServerSentEvent.<String>builder("[DONE]").build());
        return events.concatWith(usageTail).concatWith(moderationTail).concatWith(done).onErrorResume(e -> {
            LlmErrorCode c = e instanceof LlmException le ? le.getErrorCode() : LlmErrorCode.LLM_INTERNAL_ERROR;
            return Flux.just(event(OpenAiErrors.body(e.getMessage(), OpenAiErrors.typeOf(c), null, OpenAiErrors.codeOf(c))));
        });
    }

    /** The text a raw wire frame streams: its {@code choices[].delta.content}; empty when the frame carries none or is not JSON. */
    private static String wireDeltaText(String wireData) {
        StringBuilder sb = new StringBuilder();
        try {
            for (var ch : MAPPER.readTree(wireData).path("choices")) {
                var content = ch.path("delta").path("content");
                if (content.isTextual()) {
                    sb.append(content.asText());
                }
            }
        } catch (Exception e) {
            // not a chat chunk (e.g. an error frame): no text
        }
        return sb.toString();
    }

    private static Map<String, Object> chunk(String id, long created, String model, Map<String, Object> delta,
            String finish, Map<String, Object> usage) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id == null ? "chatcmpl-" + UUID.randomUUID() : id);
        m.put("object", "chat.completion.chunk");
        m.put("created", created);
        m.put("model", model);
        Map<String, Object> ch = new LinkedHashMap<>();
        ch.put("index", 0);
        ch.put("delta", delta == null ? Map.of() : delta);
        ch.put("finish_reason", finish);
        m.put("choices", List.of(ch));
        if (usage != null) {
            m.put("usage", usage);
        }
        return m;
    }

    private static ServerSentEvent<String> event(Object o) {
        try {
            return ServerSentEvent.<String>builder(MAPPER.writeValueAsString(o)).build();
        } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
            throw new IllegalStateException(e);
        }
    }

    static Map<String, Object> chatResponse(LlmChatResponse r) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", r.getId() != null && r.getId().startsWith("chatcmpl-") ? r.getId() : "chatcmpl-" + (r.getId() == null ? UUID.randomUUID() : r.getId()));
        m.put("object", "chat.completion");
        m.put("created", r.getCreatedAt() != null ? r.getCreatedAt().getEpochSecond() : System.currentTimeMillis() / 1000);
        m.put("model", r.getModel());
        List<Map<String, Object>> choices = new ArrayList<>();
        if (r.getChoices() != null) {
            for (LlmChoice c : r.getChoices()) {
                Map<String, Object> msg = new LinkedHashMap<>();
                msg.put("role", "assistant");
                boolean calls = c.getMessage() != null && c.getMessage().hasToolCalls();
                String content = c.getMessage() == null ? null : c.getMessage().getContent();
                msg.put("content", calls && (content == null || content.isEmpty()) ? null : content);
                msg.put("refusal", c.getMessage() == null ? null : c.getMessage().getRefusal());
                String reasoning = c.getMessage() == null ? null : c.getMessage().getReasoningContent();
                if (reasoning != null && !reasoning.isEmpty()) {
                    msg.put("reasoning_content", reasoning);
                }
                if (c.getMessage() != null && c.getMessage().hasThinkingBlocks()) {
                    msg.put("thinking_blocks", c.getMessage().getThinkingBlocks());
                }
                if (c.getMessage() != null && c.getMessage().getAnnotations() != null) {
                    msg.put("annotations", c.getMessage().getAnnotations());
                }
                if (c.getMessage() != null && c.getMessage().getAudioOutput() != null) {
                    msg.put("content", null);
                    msg.put("audio", c.getMessage().getAudioOutput());
                }
                if (calls) {
                    msg.put("tool_calls", ChatMessageDto.from(c.getMessage()).getToolCalls());
                }
                Map<String, Object> ch = new LinkedHashMap<>();
                ch.put("index", c.getIndex());
                ch.put("message", msg);
                ch.put("finish_reason", finishReason(c.getFinishReason(), calls));
                if (c.getLogprobs() != null) {
                    ch.put("logprobs", c.getLogprobs());
                }
                choices.add(ch);
            }
        }
        m.put("choices", choices);
        // only when the upstream sent them (LLMate_work-ykx)
        if (r.getSystemFingerprint() != null) {
            m.put("system_fingerprint", r.getSystemFingerprint());
        }
        if (r.getServiceTier() != null) {
            m.put("service_tier", r.getServiceTier());
        }
        if (r.getUsage() != null) {
            m.put("usage", usage(r.getUsage()));
        }
        return m;
    }

    static String finishReasonOf(String f, boolean calls) {
        return finishReason(f, calls);
    }

    private static String finishReason(String f, boolean calls) {
        if (calls) {
            return "tool_calls";
        }
        if (f == null || f.isBlank()) {
            return "stop";
        }
        return switch (f.toLowerCase(Locale.ROOT)) {
            case "length", "max_tokens" -> "length";
            case "content_filter", "safety" -> "content_filter";
            case "tool_calls", "tool_use" -> "tool_calls";
            default -> "stop";
        };
    }

    static Map<String, Object> usage(LlmUsage u) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("prompt_tokens", u.getPromptTokens());
        m.put("completion_tokens", u.getCompletionTokens());
        m.put("total_tokens", u.getTotalTokens());
        m.put("prompt_tokens_details", Map.of("cached_tokens", u.getCachedTokens(), "audio_tokens", u.getAudioPromptTokens()));
        m.put("completion_tokens_details", Map.of("reasoning_tokens", u.getReasoningTokens(),
                "audio_tokens", u.getAudioCompletionTokens()));
        return m;
    }

    /** The request's {@code moderation} ({@code ModerationParam}: {@code model}); null when absent. */
    static Map<String, Object> moderationParam(Map<String, Object> body) {
        Object m = body.get("moderation");
        if (m == null) {
            return null;
        }
        if (!(m instanceof Map<?, ?> mm)) {
            throw new OpenAiBadRequest("'moderation' must be an object", "moderation", "invalid_type");
        }
        if (!(mm.get("model") instanceof String model) || model.isBlank()) {
            throw new OpenAiBadRequest("'moderation.model' is a required property", "moderation.model", "missing_required_parameter");
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("model", model);
        // Responses: policy.input / policy.output modes (score | block); the chat path ignores them
        if (mm.get("policy") instanceof Map<?, ?> policy) {
            for (String side : List.of("input", "output")) {
                if (policy.get(side) instanceof Map<?, ?> s && s.get("mode") != null
                        && !Set.of("score", "block").contains(String.valueOf(s.get("mode")))) {
                    throw new OpenAiBadRequest("'moderation.policy." + side + ".mode' must be score or block",
                            "moderation.policy." + side + ".mode", "invalid_value");
                }
            }
            out.put("policy", policy);
        }
        return out;
    }

    private LlmModerationResponse moderate(LlmModerationRequest request) {
        return gateway.moderateWithMeta(request).value();
    }

    /** Non-streamed moderation of the chat request's input and of the generated output: the spec's {@code ChatCompletionModeration}. */
    static Map<String, Object> chatModeration(Map<String, Object> param, LlmChatRequest req, LlmChatResponse r,
            java.util.function.Function<LlmModerationRequest, LlmModerationResponse> moderate) {
        List<LlmModerationRequest> input = inputModerations(param, req);
        List<String> outputs = new ArrayList<>();
        if (r.getChoices() != null) {
            for (LlmChoice c : r.getChoices()) {
                if (c.getMessage() != null && c.getMessage().getContent() != null && !c.getMessage().getContent().isBlank()) {
                    outputs.add(c.getMessage().getContent());
                }
            }
        }
        return chatModeration(param, input, outputs, moderate);
    }

    /** The moderation requests of the chat request's input: one per message with images (multimodal) or with text. */
    private static List<LlmModerationRequest> inputModerations(Map<String, Object> param, LlmChatRequest req) {
        String model = (String) param.get("model");
        boolean images = acceptsImages(model);
        List<LlmModerationRequest> input = new ArrayList<>();
        for (LlmMessage m : req.getMessages()) {
            boolean text = m.getContent() != null && !m.getContent().isBlank();
            if (images && m.hasImages()) {
                // a multimodal input: its text and image parts moderated together, as one request
                input.add(new LlmModerationRequest(null, model, null, moderationParts(m, text)));
            } else if (text) {
                input.add(new LlmModerationRequest(null, model, m.getContent()));
            }
        }
        return input;
    }

    /** The moderation object for an input (already built as moderation requests) and the generated output texts. */
    private static Map<String, Object> chatModeration(Map<String, Object> param, List<LlmModerationRequest> input,
            List<String> outputs, java.util.function.Function<LlmModerationRequest, LlmModerationResponse> moderate) {
        String model = (String) param.get("model");
        List<LlmModerationRequest> output = new ArrayList<>();
        for (String t : outputs) {
            output.add(new LlmModerationRequest(null, model, t));
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("input", moderationResults(model, input, moderate));
        out.put("output", moderationResults(model, output, moderate));
        return out;
    }

    /** The moderation object of a streamed answer: its input is the request's, its output the text streamed out. */
    static Map<String, Object> streamModeration(Map<String, Object> param, LlmChatRequest req, String outputText,
            java.util.function.Function<LlmModerationRequest, LlmModerationResponse> moderate) {
        return chatModeration(param, inputModerations(param, req), outputText.isEmpty() ? List.of() : List.of(outputText), moderate);
    }

    /**
     * Moderation models that take image input (multimodal moderation); the others moderate the text parts only. A
     * {@code provider/} prefix ({@code openai/omni-moderation-latest}) is ignored.
     */
    static boolean acceptsImages(String model) {
        return model != null && model.substring(model.lastIndexOf('/') + 1).startsWith("omni-moderation");
    }

    /** The OpenAI content parts ({@code text}, {@code image_url}) of a message, for a multimodal moderation input. */
    static List<Map<String, Object>> moderationParts(LlmMessage m, boolean text) {
        List<Map<String, Object>> parts = new ArrayList<>();
        if (text) {
            parts.add(Map.of("type", "text", "text", m.getContent()));
        }
        for (int i = 0; i < m.getImages().size(); i++) {
            Map<String, Object> imageUrl = new LinkedHashMap<>();
            imageUrl.put("url", m.getImages().get(i));
            String detail = m.getImageDetails() != null && i < m.getImageDetails().size() ? m.getImageDetails().get(i) : null;
            if (detail != null) {
                imageUrl.put("detail", detail);
            }
            parts.add(Map.of("type", "image_url", "image_url", imageUrl));
        }
        return parts;
    }

    /** One {@code moderation_results} (or {@code error} when the moderation call fails) for a list of moderation requests. */
    static Map<String, Object> moderationResults(String model, List<LlmModerationRequest> inputs,
            java.util.function.Function<LlmModerationRequest, LlmModerationResponse> moderate) {
        List<Map<String, Object>> results = new ArrayList<>();
        String servedModel = model;
        try {
            for (LlmModerationRequest q : inputs) {
                LlmModerationResponse m = moderate.apply(q);
                if (m.getModel() != null) {
                    servedModel = m.getModel();
                }
                results.add(moderationResult(m, model, q.getInputParts() != null));
            }
        } catch (RuntimeException e) {
            Map<String, Object> err = new LinkedHashMap<>();
            err.put("type", "error");
            err.put("code", e instanceof LlmException le && le.getErrorCode() != null
                    ? le.getErrorCode().name().toLowerCase(Locale.ROOT) : "moderation_failed");
            err.put("message", String.valueOf(e.getMessage()));
            return err;
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("type", "moderation_results");
        out.put("model", servedModel);
        out.put("results", results);
        return out;
    }

    private static Map<String, Object> moderationResult(LlmModerationResponse r, String requestedModel, boolean multimodal) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("type", "moderation_result");
        m.put("model", r.getModel() != null ? r.getModel() : requestedModel);
        m.put("flagged", r.isFlagged());
        m.put("categories", r.getCategories() == null ? Map.of() : r.getCategories());
        m.put("category_scores", r.getScores() == null ? Map.of() : r.getScores());
        Map<String, Object> applied = new LinkedHashMap<>();
        if (r.getAppliedInputTypes() != null) {
            applied.putAll(r.getAppliedInputTypes());
        } else if (r.getCategories() != null) {
            // no per-category input types from the provider: text, plus image when the input carried images
            List<String> types = multimodal ? List.of("text", "image") : List.of("text");
            r.getCategories().keySet().forEach(k -> applied.put(k, types));
        }
        m.put("category_applied_input_types", applied);
        return m;
    }

    /**
     * Chat fields with no internal counterpart: forwarded as provider options (adapters that know them use them).
     * {@code prompt_cache_options} is accepted here but not copied upstream by the OpenAI wire mapper: documented as ignored,
     * as on /responses.
     */
    private static final List<String> PASSTHROUGH = List.of("frequency_penalty", "presence_penalty", "logit_bias",
            "logprobs", "top_logprobs", "parallel_tool_calls", "service_tier", "verbosity", "prompt_cache_key",
            "prompt_cache_retention", "prompt_cache_options", "safety_identifier", "metadata", "store", "web_search_options", "prediction",
            "modalities", "audio");

    /** Deprecated {@code functions} / {@code function_call} rewritten as {@code tools} / {@code tool_choice}. */
    @SuppressWarnings("unchecked")
    private static Map<String, Object> legacyFunctions(Map<String, Object> b) {
        if (b.get("tools") != null || !(b.get("functions") instanceof List<?> fs) || fs.isEmpty()) {
            return b;
        }
        Map<String, Object> c = new LinkedHashMap<>(b);
        List<Map<String, Object>> tools = new ArrayList<>();
        for (Object f : fs) {
            tools.add(Map.of("type", "function", "function", f));
        }
        c.put("tools", tools);
        Object fc = b.get("function_call");
        if (fc instanceof Map<?, ?> m && m.get("name") != null) {
            c.put("tool_choice", Map.of("type", "function", "function", Map.of("name", m.get("name"))));
        } else if (fc instanceof String s) {
            c.put("tool_choice", s);
        }
        return c;
    }

    /** OpenAI request body to the internal request; nothing is injected when absent (no default max_tokens). */
    static LlmChatRequest toChatRequest(Map<String, Object> body, Map<String, String> headers) {
        Map<String, Object> b = legacyFunctions(body);
        Object nObj = b.get("n");
        if (nObj instanceof Number n && n.intValue() > 1 && Boolean.TRUE.equals(b.get("stream"))) {
            throw new OpenAiBadRequest("n > 1 is not supported with stream", "n", "unsupported_parameter");
        }
        if (b.get("personality") != null) {
            // a model-owned style preset changes the answer; as on /responses, reject rather than drop it silently
            throw new OpenAiBadRequest("'personality' is not supported on chat completions", "personality", "unsupported_parameter");
        }
        if (!(b.get("messages") instanceof List<?> raw) || raw.isEmpty()) {
            throw new OpenAiBadRequest("'messages' is a required property", "messages", "missing_required_parameter");
        }
        if (!(b.get("model") instanceof String model) || model.isBlank()) {
            throw new OpenAiBadRequest("'model' is a required property", "model", "missing_required_parameter");
        }
        List<LlmMessage> messages = new ArrayList<>();
        for (Object o : raw) {
            Map<String, Object> mm = new LinkedHashMap<>(MAPPER.convertValue(o, new com.fasterxml.jackson.core.type.TypeReference<Map<String, Object>>() {}));
            if ("developer".equals(mm.get("role"))) {
                mm.put("role", "system");
            }
            // assistant `audio: {id}`: a previous audio answer referenced in the history (sent by the wire mapping only)
            Object audioRef = "assistant".equals(mm.get("role")) ? mm.remove("audio") : null;
            LlmMessage lm = MAPPER.convertValue(mm, ChatMessageDto.class).toModel();
            if (audioRef instanceof Map<?, ?> a && a.get("id") instanceof String id && !id.isBlank()) {
                lm.setAudioOutput(Map.of("id", id));
            }
            messages.add(lm);
        }
        Map<String, Object> opts = new LinkedHashMap<>();
        if (b.get("x_llmate") instanceof Map<?, ?> x) {
            x.forEach((k, v) -> opts.put(String.valueOf(k), v));
        }
        if (nObj instanceof Number n && n.intValue() > 1) {
            opts.put("n", n.intValue());
        }
        for (String k : PASSTHROUGH) {
            if (b.get(k) != null) {
                opts.putIfAbsent(k, b.get(k));
            }
        }
        Map<String, String> fwd = ClientHeaders.forwardable(headers);
        if (!fwd.isEmpty() && !opts.containsKey(ClientHeaders.OPTION)) {
            opts.put(ClientHeaders.OPTION, fwd);
        }
        LlmChatRequest.Builder rb = LlmChatRequest.builder().model(model).messages(messages).noSamplingDefaults().providerOptions(opts);
        if (b.get("temperature") instanceof Number t) {
            rb.temperature(t.doubleValue());
        }
        if (b.get("top_p") instanceof Number t) {
            rb.topP(t.doubleValue());
        }
        Object mct = b.get("max_completion_tokens") != null ? b.get("max_completion_tokens") : b.get("max_tokens");
        if (mct instanceof Number t) {
            rb.maxTokens(t.intValue());
        }
        if (b.get("seed") instanceof Number t) {
            rb.seed(t.intValue());
        }
        if (b.get("user") instanceof String s) {
            rb.user(s);
        }
        if (b.get("reasoning_effort") instanceof String s) {
            rb.reasoningEffort(s);
        }
        Object stop = b.get("stop");
        if (stop instanceof String s) {
            rb.stop(List.of(s));
        } else if (stop instanceof List<?> l) {
            rb.stop(l.stream().map(String::valueOf).toList());
        }
        if (b.get("tools") instanceof List<?> l && !l.isEmpty()) {
            rb.tools(MAPPER.convertValue(l, new com.fasterxml.jackson.core.type.TypeReference<List<Map<String, Object>>>() {}));
        }
        if (b.get("tool_choice") != null) {
            try {
                rb.toolChoice(com.llmate.routing.ToolChoices.normalize(b.get("tool_choice")));
            } catch (com.llmate.routing.ToolChoices.InvalidToolChoice e) {
                throw new OpenAiBadRequest(e.getMessage(), "tool_choice", "invalid_value");
            }
        }
        if (b.get("response_format") instanceof Map<?, ?> rf && rf.get("type") instanceof String type && !"text".equals(type)) {
            rb.responseFormat(type);
            if ("json_schema".equals(type) && rf.get("json_schema") instanceof Map<?, ?> js && js.get("schema") != null) {
                try {
                    rb.responseSchema(MAPPER.writeValueAsString(js.get("schema")));
                } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
                    throw new OpenAiBadRequest("invalid json_schema", "response_format", null);
                }
            }
        }
        return rb.build();
    }

    // ── embeddings ───────────────────────────────────────────────────

    @PostMapping("/embeddings")
    public ResponseEntity<Map<String, Object>> embeddings(@RequestBody Map<String, Object> body) {
        if (!(body.get("model") instanceof String model) || model.isBlank()) {
            throw new OpenAiBadRequest("'model' is a required property", "model", "missing_required_parameter");
        }
        List<String> inputs = new ArrayList<>();
        Object in = body.get("input");
        if (in instanceof String s) {
            inputs.add(s);
        } else if (in instanceof List<?> l && !l.isEmpty() && l.stream().allMatch(o -> o instanceof String)) {
            l.forEach(o -> inputs.add((String) o));
        } else if (in instanceof List<?> l && !l.isEmpty() && l.stream().allMatch(OpenAiController::isTokenId)) {
            inputs.add(ContextWindowCheck.decodeTokens(l.stream().map(o -> ((Number) o).intValue()).toList(), model));
        } else if (in instanceof List<?> l && !l.isEmpty() && l.stream().allMatch(o -> o instanceof List<?> t && !t.isEmpty()
                && t.stream().allMatch(OpenAiController::isTokenId))) {
            for (Object o : l) {
                inputs.add(ContextWindowCheck.decodeTokens(((List<?>) o).stream().map(x -> ((Number) x).intValue()).toList(), model));
            }
        } else if (in == null) {
            throw new OpenAiBadRequest("'input' is a required property", "input", "missing_required_parameter");
        } else {
            throw new OpenAiBadRequest("'input' must be a string, an array of strings, an array of tokens or an array of token arrays", "input", null);
        }
        boolean base64 = "base64".equals(body.get("encoding_format"));
        var res = gateway.embedWithMeta(new LlmEmbeddingRequest(null, model, inputs, null, null,
                body.get("dimensions") instanceof Number d ? d.intValue() : null,
                body.get("user") instanceof String u ? u : null, new LinkedHashMap<>(body)));
        var cost = gateway.costOfServed(res.servedBy(), res.value().getUsage());
        if (cost != null) {
            gateway.recordSpendOfServed(res.servedBy(), cost.total());
        }
        if (res.value().getWireBody() != null) {
            // a wire deployment answered: its body as is (base64 vectors, extra fields)
            return withRateLimit(ResponseEntity.ok(), gateway, res.servedBy()).contentType(MediaType.APPLICATION_JSON)
                    .body(res.value().getWireBody());
        }
        List<Map<String, Object>> data = new ArrayList<>();
        List<float[]> vs = res.value().getEmbeddings();
        for (int i = 0; i < vs.size(); i++) {
            Map<String, Object> e = new LinkedHashMap<>();
            e.put("object", "embedding");
            e.put("index", i);
            e.put("embedding", base64 ? b64(vs.get(i)) : toList(vs.get(i)));
            data.add(e);
        }
        LlmUsage u = res.value().getUsage();
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("object", "list");
        out.put("data", data);
        out.put("model", res.value().getModel() != null ? res.value().getModel() : model);
        out.put("usage", Map.of("prompt_tokens", u == null ? 0 : u.getPromptTokens(),
                "total_tokens", u == null ? 0 : u.getTotalTokens()));
        return withRateLimit(ResponseEntity.ok(), gateway, res.servedBy()).contentType(MediaType.APPLICATION_JSON).body(out);
    }

    private static boolean isTokenId(Object o) {
        return (o instanceof Integer || o instanceof Long) && ((Number) o).longValue() >= 0;
    }

    private static List<Float> toList(float[] v) {
        List<Float> l = new ArrayList<>(v.length);
        for (float f : v) {
            l.add(f);
        }
        return l;
    }

    private static String b64(float[] v) {
        ByteBuffer bb = ByteBuffer.allocate(v.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float f : v) {
            bb.putFloat(f);
        }
        return Base64.getEncoder().encodeToString(bb.array());
    }

    // ── moderations ──────────────────────────────────────────────────

    @PostMapping("/moderations")
    public ResponseEntity<Map<String, Object>> moderations(@RequestBody Map<String, Object> body) {
        List<String> texts = new ArrayList<>();
        boolean hasImage = false;
        Object in = body.get("input");
        if (in instanceof String s) {
            texts.add(s);
        } else if (in instanceof List<?> l && !l.isEmpty()) {
            for (Object o : l) {
                if (o instanceof String s) {
                    texts.add(s);
                } else if (o instanceof Map<?, ?> part && "text".equals(part.get("type")) && part.get("text") != null) {
                    texts.add(part.get("text").toString());
                } else if (o instanceof Map<?, ?> part && "image_url".equals(part.get("type"))) {
                    hasImage = true;
                } else {
                    throw new OpenAiBadRequest("'input' must be a string, an array of strings or of content parts", "input", null);
                }
            }
        } else {
            throw new OpenAiBadRequest("'input' is a required property", "input", "missing_required_parameter");
        }
        String model = body.get("model") instanceof String m && !m.isBlank() ? m : "omni-moderation-latest";
        if (hasImage) {
            // OpenAI: an array of parts is one multimodal input and gets one result; mixed strings are not allowed there
            @SuppressWarnings("unchecked")
            List<Map<String, Object>> parts = (List<Map<String, Object>>) in;
            for (Object o : parts) {
                if (!(o instanceof Map)) {
                    throw new OpenAiBadRequest("'input' cannot mix strings and image parts", "input", null);
                }
            }
            var meta = gateway.moderateWithMeta(new LlmModerationRequest(null, model, null, parts));
            LlmModerationResponse r = meta.value();
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("flagged", r.isFlagged());
            m.put("categories", r.getCategories() == null ? Map.of() : r.getCategories());
            m.put("category_scores", r.getScores() == null ? Map.of() : r.getScores());
            if (r.getAppliedInputTypes() != null) {
                m.put("category_applied_input_types", r.getAppliedInputTypes());
            }
            Map<String, Object> o = new LinkedHashMap<>();
            o.put("id", "modr-" + UUID.randomUUID().toString().replace("-", "").substring(0, 24));
            o.put("model", r.getModel() != null ? r.getModel() : model);
            o.put("results", List.of(m));
            return withRateLimit(ResponseEntity.ok(), gateway, meta.servedBy()).contentType(MediaType.APPLICATION_JSON).body(o);
        }
        List<Map<String, Object>> results = new ArrayList<>();
        String servedModel = model;
        String servedBy = null;
        for (String t : texts) {
            var meta = gateway.moderateWithMeta(new LlmModerationRequest(null, model, t));
            servedBy = meta.servedBy();
            LlmModerationResponse r = meta.value();
            if (r.getModel() != null) {
                servedModel = r.getModel();
            }
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("flagged", r.isFlagged());
            m.put("categories", r.getCategories() == null ? Map.of() : r.getCategories());
            m.put("category_scores", r.getScores() == null ? Map.of() : r.getScores());
            if (r.getAppliedInputTypes() != null) {
                m.put("category_applied_input_types", r.getAppliedInputTypes());
            } else if (r.getCategories() != null && !r.getCategories().isEmpty() && String.valueOf(r.getModel()).contains("omni")) {
                // omni models report which input types each category looked at; text-only input here
                Map<String, Object> applied = new LinkedHashMap<>();
                r.getCategories().keySet().forEach(k -> applied.put(k, List.of("text")));
                m.put("category_applied_input_types", applied);
            }
            results.add(m);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("id", "modr-" + UUID.randomUUID().toString().replace("-", "").substring(0, 24));
        out.put("model", servedModel);
        out.put("results", results);
        return withRateLimit(ResponseEntity.ok(), gateway, servedBy).contentType(MediaType.APPLICATION_JSON).body(out);
    }

    /**
     * Relays a streamed answer (image SSE events, speech chunks) of a wire deployment as it arrives, as LiteLLM relays the
     * upstream stream; other providers answer {@code refusal}. Image streams are priced from their {@code *.completed} events.
     */
    private ResponseEntity<?> relayStream(String path, Map<String, Object> body, String model, OpenAiBadRequest refusal,
            int speechChars, jakarta.servlet.http.HttpServletResponse http) throws java.io.IOException {
        var req = new com.llmate.model.LlmPassthroughRequest("POST", path, null, "application/json", null, m -> {
            Map<String, Object> b = new LinkedHashMap<>(body);
            b.put("model", m);
            try {
                return new com.fasterxml.jackson.databind.ObjectMapper().writeValueAsBytes(b);
            } catch (java.io.IOException e) {
                throw new IllegalStateException(e);
            }
        }, true);
        return relayRequest(req, path, model, refusal, speechChars, http);
    }

    private ResponseEntity<?> relayRequest(com.llmate.model.LlmPassthroughRequest req, String path, String model,
            OpenAiBadRequest refusal, int speechChars, jakarta.servlet.http.HttpServletResponse http) throws java.io.IOException {
        com.llmate.gateway.NonChatCallLoop.OpResult<com.llmate.model.LlmPassthroughResponse> meta;
        try {
            meta = gateway.passthroughWithMeta(model, req, Set.of());
        } catch (com.llmate.exception.LlmNoProviderFoundException | com.llmate.exception.LlmNoDeploymentException
                | UnsupportedOperationException e) {
            throw refusal;
        }
        if (speechChars > 0) {
            gateway.recordSpendOfServed(meta.servedBy(), gateway.characterCostOfServed(meta.servedBy(), speechChars));
        }
        var up = meta.value();
        // written straight to the servlet response: a ResponseEntity<?> cannot carry a StreamingResponseBody
        var ok = withRateLimit(ResponseEntity.ok(), gateway, meta.servedBy());
        ok.build().getHeaders().forEach((k, v) -> v.forEach(x -> http.addHeader(k, x)));
        http.setStatus(200);
        if (up.contentType() != null) {
            http.setContentType(up.contentType());
        }
        boolean images = path.startsWith("/images/");
        var tail = new StringBuilder();
        int completed = 0;
        String size = null;
        String quality = null;
        try (var in = up.stream(); var os = http.getOutputStream()) {
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) {
                os.write(buf, 0, n);
                os.flush();
                if (images) {
                    // a copy of the text, scanned line by line for the final events (the relayed bytes are untouched)
                    tail.append(new String(buf, 0, n, java.nio.charset.StandardCharsets.ISO_8859_1));
                    int nl;
                    while ((nl = tail.indexOf("\n")) >= 0) {
                        String line = tail.substring(0, nl).trim();
                        tail.delete(0, nl + 1);
                        if (line.startsWith("data:") && line.contains(".completed\"")) {
                            try {
                                var ev = new com.fasterxml.jackson.databind.ObjectMapper().readTree(line.substring(5).trim());
                                completed++;
                                if (ev.hasNonNull("size")) {
                                    size = ev.get("size").asText();
                                }
                                if (ev.hasNonNull("quality")) {
                                    quality = ev.get("quality").asText();
                                }
                            } catch (java.io.IOException ignored) {
                                // not an event we understand: relayed all the same
                            }
                        }
                    }
                }
            }
        } finally {
            if (completed > 0) {
                try {
                    gateway.recordSpendOfServed(meta.servedBy(), gateway.imageCostOfServed(meta.servedBy(), completed, size, quality));
                } catch (RuntimeException ignored) {
                    // unpriced model
                }
            }
        }
        return null;
    }

    // ── audio speech ─────────────────────────────────────────────────

    /** BPE counter of the speech input for the {@code usage} of a synthesized {@code speech.audio.done}. */
    private static final com.knuddels.jtokkit.api.Encoding SPEECH_TOKENS = com.knuddels.jtokkit.Encodings
            .newLazyEncodingRegistry().getEncoding(com.knuddels.jtokkit.api.EncodingType.O200K_BASE);

    @PostMapping("/audio/speech")
    public ResponseEntity<?> audioSpeech(@RequestBody Map<String, Object> body,
            jakarta.servlet.http.HttpServletResponse http) throws java.io.IOException {
        if (!(body.get("input") instanceof String input) || input.isBlank()) {
            throw new OpenAiBadRequest("'input' is a required property", "input", "missing_required_parameter");
        }
        if (!(body.get("model") instanceof String model) || model.isBlank()) {
            throw new OpenAiBadRequest("'model' is a required property", "model", "missing_required_parameter");
        }
        Object v = body.get("voice");
        String voice = v instanceof String s ? s : v instanceof Map<?, ?> m && m.get("id") != null ? m.get("id").toString() : null;
        if (voice == null || voice.isBlank()) {
            throw new OpenAiBadRequest("'voice' is a required property", "voice", "missing_required_parameter");
        }
        String format = body.get("response_format") instanceof String f ? f : "mp3";
        if (!Set.of("mp3", "opus", "aac", "flac", "wav", "pcm").contains(format)) {
            throw new OpenAiBadRequest("unsupported response_format '" + format + "'", "response_format", "invalid_value");
        }
        boolean sse = "sse".equals(body.get("stream_format"));
        if (sse) {
            // a wire deployment relays the upstream stream; without one the SDK adapter answers below
            var refusal = new OpenAiBadRequest("stream_format 'sse' needs an openai-passthrough deployment", "stream_format",
                    "unsupported_value");
            try {
                return relayStream("/audio/speech", body, model, refusal, input.length(), http);
            } catch (OpenAiBadRequest e) {
                if (e != refusal) {
                    throw e;
                }
            }
        }
        float speed = body.get("speed") instanceof Number n ? n.floatValue() : 1.0f;
        var meta = gateway.textToSpeechWithMeta(new LlmTtsRequest(null, model, input, voice, speed, format,
                body.get("instructions") instanceof String ins && !ins.isBlank() ? ins : null), null, null, null);
        LlmTtsResponse r = meta.value();
        Double cost = gateway.characterCostOfServed(meta.servedBy(), input.length());
        gateway.recordSpendOfServed(meta.servedBy(), cost);
        if (sse) {
            // one speech.audio.delta with the whole clip, then speech.audio.done; the SDK gives no audio token count,
            // so output_tokens is 0 and input_tokens is the BPE count of the input text
            int inputTokens = SPEECH_TOKENS.countTokensOrdinary(input);
            var events = new StringBuilder();
            var delta = new LinkedHashMap<String, Object>();
            delta.put("type", "speech.audio.delta");
            delta.put("audio", Base64.getEncoder().encodeToString(r.getAudio()));
            var usage = new LinkedHashMap<String, Object>();
            usage.put("input_tokens", inputTokens);
            usage.put("output_tokens", 0);
            usage.put("total_tokens", inputTokens);
            var done = new LinkedHashMap<String, Object>();
            done.put("type", "speech.audio.done");
            done.put("usage", usage);
            events.append("data: ").append(MAPPER.writeValueAsString(delta)).append("\n\n");
            events.append("data: ").append(MAPPER.writeValueAsString(done)).append("\n\n");
            return withRateLimit(ResponseEntity.ok(), gateway, meta.servedBy())
                    .contentType(MediaType.parseMediaType("text/event-stream")).body(events.toString());
        }
        String mt = switch (r.getFormat() == null ? format : r.getFormat()) {
            case "wav" -> "audio/wav";
            case "opus" -> "audio/opus";
            case "aac" -> "audio/aac";
            case "flac" -> "audio/flac";
            case "pcm" -> "audio/pcm";
            default -> "audio/mpeg";
        };
        return withRateLimit(ResponseEntity.ok(), gateway, meta.servedBy()).contentType(MediaType.parseMediaType(mt)).body(r.getAudio());
    }

    // ── audio transcriptions ─────────────────────────────────────────

    private static final Set<String> TRANSCRIPTION_FORMATS = Set.of("json", "text", "srt", "vtt", "verbose_json", "diarized_json");

    /** OpenAI multipart body: {@code file} (required), {@code model} (required), {@code language}, {@code prompt}, ... */
    @PostMapping(value = "/audio/transcriptions", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<?> audioTranscriptions(
            @RequestParam(value = "file", required = false) org.springframework.web.multipart.MultipartFile file,
            @RequestParam(value = "model", required = false) String model,
            @RequestParam(value = "language", required = false) String language,
            @RequestParam(value = "prompt", required = false) String prompt,
            @RequestParam(value = "response_format", required = false) String responseFormat,
            @RequestParam(value = "temperature", required = false) Float temperature,
            @RequestParam(value = "stream", required = false) Boolean stream,
            jakarta.servlet.http.HttpServletRequest http,
            jakarta.servlet.http.HttpServletResponse httpResponse) throws java.io.IOException {
        String extra = Boolean.TRUE.equals(stream) ? "stream" : null;
        for (String n : List.of("keywords", "languages", "timestamp_granularities", "include", "chunking_strategy",
                "known_speaker_names", "known_speaker_references")) {
            if (extra == null && (http.getParameter(n) != null || http.getParameter(n + "[]") != null)) {
                extra = n;
            }
        }
        if (extra != null && !"timestamp_granularities".equals(extra) && !DIARIZATION_FIELDS.contains(extra)) {
            return forwardTranscription(http, httpResponse, model, extra, Boolean.TRUE.equals(stream), false);
        }
        if (extra == null) {
            return audioText(file, model, language, prompt, responseFormat, temperature, false);
        }
        // word / segment timestamps (LLMate_work-dci): a passthrough deployment forwards them as received; otherwise the
        // adapter asks the upstream for them and returns words[] and segments[]
        List<String> granularities = timestampGranularities(http);
        ResponseEntity<?> forwarded = forwardTranscription(http, httpResponse, model, extra, false, true);
        if (forwarded != null) {
            return forwarded;
        }
        // a field a passthrough deployment takes raw: the adapter forwards it as a multipart field of its own request
        Map<String, List<String>> extras = diarizationFields(http);
        try {
            return audioText(file, model, language, prompt, responseFormat, temperature, false, granularities, extras);
        } catch (com.llmate.exception.LlmNoProviderFoundException | com.llmate.exception.LlmNoDeploymentException
                | UnsupportedOperationException e) {
            throw new OpenAiBadRequest("'" + extra + "' is not supported on audio transcriptions of this model",
                    extra, "unsupported_parameter");
        }
    }

    /** Multipart fields the adapter forwards (diarization and logprobs extras of the transcription API). */
    private static final Set<String> DIARIZATION_FIELDS = Set.of("include", "chunking_strategy", "known_speaker_names",
            "known_speaker_references");

    /** The diarization fields of the request, keyed by their OpenAI names (list fields as {@code name[]}). */
    private static Map<String, List<String>> diarizationFields(jakarta.servlet.http.HttpServletRequest http) {
        Map<String, List<String>> out = new LinkedHashMap<>();
        for (String n : DIARIZATION_FIELDS) {
            boolean list = !"chunking_strategy".equals(n);
            for (String param : List.of(n, n + "[]")) {
                String[] values = http.getParameterValues(param);
                if (values == null) {
                    continue;
                }
                List<String> kept = out.computeIfAbsent(list ? n + "[]" : n, k -> new ArrayList<>());
                for (String v : values) {
                    if (v != null && !v.isBlank()) {
                        kept.add(v);
                    }
                }
            }
        }
        out.values().removeIf(List::isEmpty);
        return out;
    }

    /** The {@code timestamp_granularities[]} values (word, segment); a value of another name is refused. */
    private static List<String> timestampGranularities(jakarta.servlet.http.HttpServletRequest http) {
        List<String> out = new ArrayList<>();
        for (String n : List.of("timestamp_granularities[]", "timestamp_granularities")) {
            String[] values = http.getParameterValues(n);
            if (values == null) {
                continue;
            }
            for (String v : values) {
                if (v == null || v.isBlank()) {
                    continue;
                }
                String g = v.trim();
                if (!g.equals("word") && !g.equals("segment")) {
                    throw new OpenAiBadRequest("'" + g + "' is not a valid timestamp granularity (word or segment)",
                            "timestamp_granularities", "invalid_value");
                }
                out.add(g);
            }
        }
        return out;
    }

    /**
     * Fields LLMate cannot produce itself (word timestamps, diarization, logprobs, {@code stream}) are forwarded as the
     * multipart arrived to an {@code openai-passthrough} deployment, as with streamed images; other groups answer 400.
     */
    /** Null, when {@code orAdapter} and the model has no passthrough deployment (the caller then uses the adapter). */
    private ResponseEntity<?> forwardTranscription(jakarta.servlet.http.HttpServletRequest http,
            jakarta.servlet.http.HttpServletResponse httpResponse, String model, String field, boolean stream,
            boolean orAdapter) throws java.io.IOException {
        if (model == null || model.isBlank()) {
            throw new OpenAiBadRequest("'model' is a required property", "model", "missing_required_parameter");
        }
        var refusal = new OpenAiBadRequest("'" + field + "' is not supported on audio transcriptions without an"
                + " openai-passthrough deployment", field, "unsupported_parameter");
        var mp = MultipartBody.of(http);
        var req = new com.llmate.model.LlmPassthroughRequest("POST", "/audio/transcriptions", null, mp.contentType(),
                mp.build().apply(null), mp.build(), stream);
        if (stream) {
            return relayRequest(req, "/audio/transcriptions", model, refusal, 0, httpResponse);
        }
        com.llmate.gateway.NonChatCallLoop.OpResult<com.llmate.model.LlmPassthroughResponse> meta;
        try {
            meta = gateway.passthroughWithMeta(model, req, Set.of());
        } catch (com.llmate.exception.LlmNoProviderFoundException | com.llmate.exception.LlmNoDeploymentException
                | UnsupportedOperationException e) {
            if (orAdapter) {
                return null;
            }
            throw refusal;
        }
        var r = meta.value();
        if (r.status() / 100 == 2) {
            try {
                var json = new com.fasterxml.jackson.databind.ObjectMapper().readTree(r.body());
                if (json.path("duration").isNumber()) {
                    gateway.recordSpendOfServed(meta.servedBy(), gateway.secondCostOfServed(meta.servedBy(), json.get("duration").asDouble()));
                }
            } catch (java.io.IOException | RuntimeException ignored) {
                // text / srt / vtt bodies, or an unpriced model
            }
        }
        var ok = withRateLimit(ResponseEntity.status(r.status()), gateway, meta.servedBy());
        if (r.contentType() != null) {
            ok.contentType(MediaType.parseMediaType(r.contentType()));
        }
        return ok.body(r.body());
    }

    /** OpenAI multipart translation: as transcriptions without {@code language}; the output is English text. */
    @PostMapping(value = "/audio/translations", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<?> audioTranslations(
            @RequestParam(value = "file", required = false) org.springframework.web.multipart.MultipartFile file,
            @RequestParam(value = "model", required = false) String model,
            @RequestParam(value = "prompt", required = false) String prompt,
            @RequestParam(value = "response_format", required = false) String responseFormat,
            @RequestParam(value = "temperature", required = false) Float temperature,
            jakarta.servlet.http.HttpServletRequest http) throws java.io.IOException {
        refuseUnsupportedAudioFields(http);
        return audioText(file, model, null, prompt, responseFormat, temperature, true);
    }

    /** Fields that would change the output are refused (400) rather than silently ignored; {@code name} and {@code name[]} both match. */
    private static void refuseUnsupportedAudioFields(jakarta.servlet.http.HttpServletRequest http, String... names) {
        for (String n : names) {
            if (http.getParameter(n) != null || http.getParameter(n + "[]") != null) {
                throw new OpenAiBadRequest("'" + n + "' is not supported on audio transcriptions", n, "unsupported_parameter");
            }
        }
    }

    private ResponseEntity<?> audioText(org.springframework.web.multipart.MultipartFile file, String model, String language,
            String prompt, String responseFormat, Float temperature, boolean translate) throws java.io.IOException {
        return audioText(file, model, language, prompt, responseFormat, temperature, translate, null);
    }

    private ResponseEntity<?> audioText(org.springframework.web.multipart.MultipartFile file, String model, String language,
            String prompt, String responseFormat, Float temperature, boolean translate, List<String> granularities)
            throws java.io.IOException {
        return audioText(file, model, language, prompt, responseFormat, temperature, translate, granularities, null);
    }

    private ResponseEntity<?> audioText(org.springframework.web.multipart.MultipartFile file, String model, String language,
            String prompt, String responseFormat, Float temperature, boolean translate, List<String> granularities,
            Map<String, List<String>> extras) throws java.io.IOException {
        if (file == null || file.isEmpty()) {
            throw new OpenAiBadRequest("'file' is a required property", "file", "missing_required_parameter");
        }
        if (model == null || model.isBlank()) {
            throw new OpenAiBadRequest("'model' is a required property", "model", "missing_required_parameter");
        }
        String fmt = responseFormat == null || responseFormat.isBlank() ? "json" : responseFormat;
        if (!TRANSCRIPTION_FORMATS.contains(fmt)) {
            throw new OpenAiBadRequest("unsupported response_format '" + fmt + "'", "response_format", "invalid_value");
        }
        String name = file.getOriginalFilename() == null || file.getOriginalFilename().isBlank() ? "audio"
                : file.getOriginalFilename();
        // the upstream reads the audio format from the file name
        var audio = new org.springframework.core.io.ByteArrayResource(file.getBytes()) {
            @Override
            public String getFilename() {
                return name;
            }
        };
        var request = new LlmTranscriptionRequest(null, model, audio, language, prompt, fmt, temperature);
        request.setTimestampGranularities(granularities == null || granularities.isEmpty() ? null : granularities);
        request.setExtraFields(extras == null || extras.isEmpty() ? null : extras);
        var meta = translate ? gateway.translateWithMeta(request, null, null, Set.of())
                : gateway.transcribeWithMeta(request, null, null, Set.of());
        LlmTranscriptionResponse r = meta.value();
        ResponseEntity.BodyBuilder ok = withRateLimit(ResponseEntity.ok(), gateway, meta.servedBy());
        Double cost = gateway.transcriptionCostOfServed(meta.servedBy(), r);
        gateway.recordSpendOfServed(meta.servedBy(), cost);
        if (fmt.equals("text")) {
            return ok.contentType(MediaType.TEXT_PLAIN).body(r.getText());
        }
        if (fmt.equals("srt") || fmt.equals("vtt")) {
            if (r.getSegments() == null || r.getSegments().isEmpty()) {
                throw new OpenAiBadRequest("response_format '" + fmt + "' needs segment timestamps, which this provider"
                        + " did not return", "response_format", "unsupported_value");
            }
            return ok.contentType(MediaType.TEXT_PLAIN)
                    .body(com.llmate.controller.LlmController.subtitles(r.getSegments(), fmt.equals("vtt")));
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("text", r.getText());
        if (fmt.equals("verbose_json")) {
            out.put("task", translate ? "translate" : "transcribe");
            if (r.getLanguage() != null) {
                out.put("language", r.getLanguage());
            }
            if (r.getDuration() != null) {
                out.put("duration", r.getDuration());
            }
            if (r.getSegments() != null) {
                out.put("segments", r.getSegments());
            }
            if (r.getWords() != null) {
                out.put("words", r.getWords());
            }
        } else if (fmt.equals("diarized_json") && r.getSegments() != null) {
            // diarized_json: the segments the upstream returned, with their speaker labels
            out.put("segments", r.getSegments());
        }
        return ok.contentType(MediaType.APPLICATION_JSON).body(out);
    }

    // ── images ───────────────────────────────────────────────────────

    private static final Set<String> IMAGE_OPTIONS = Set.of("response_format", "background", "output_format",
            "output_compression", "moderation", "user");

    @PostMapping("/images/generations")
    public ResponseEntity<?> imageGenerations(@RequestBody Map<String, Object> body,
            jakarta.servlet.http.HttpServletResponse http) throws java.io.IOException {
        if (!(body.get("prompt") instanceof String prompt) || prompt.isBlank()) {
            throw new OpenAiBadRequest("'prompt' is a required property", "prompt", "missing_required_parameter");
        }
        if (Boolean.TRUE.equals(body.get("stream"))) {
            var refusal = new OpenAiBadRequest("'stream' on image generation needs an openai-passthrough deployment", "stream",
                    "unsupported_parameter");
            return relayStream("/images/generations", body, body.get("model") instanceof String m ? m : "dall-e-2", refusal, 0, http);
        }
        Map<String, Object> options = new LinkedHashMap<>();
        for (String k : IMAGE_OPTIONS) {
            if (body.get(k) != null) {
                options.put(k, body.get(k));
            }
        }
        // nothing injected when absent: quality / style / size depend on the model (gpt-image-1 vs dall-e-3)
        LlmImageRequest req = new LlmImageRequest(null, prompt,
                body.get("model") instanceof String m ? m : "dall-e-2",
                body.get("n") instanceof Number n ? n.intValue() : 1,
                body.get("size") instanceof String z ? z : null,
                body.get("quality") instanceof String q ? q : null,
                body.get("style") instanceof String st ? st : null, options, new LinkedHashMap<>(body));
        var meta = gateway.generateImageWithMeta(req);
        LlmImageResponse r = meta.value();
        // priced by the upstream tokens when the answer has usage and the model a token price, else per image
        Double byTokens = gateway.tokenImageCostOfServed(meta.servedBy(), r.getWireBody());
        Double cost = byTokens != null ? byTokens
                : gateway.imageCostOfServed(meta.servedBy(), r.getImages().size(), req.getSize(), req.getQuality());
        gateway.recordSpendOfServed(meta.servedBy(), cost);
        if (r.getWireBody() != null) {
            return withRateLimit(ResponseEntity.ok(), gateway, meta.servedBy()).contentType(MediaType.APPLICATION_JSON).body(r.getWireBody());
        }
        List<Map<String, Object>> data = new ArrayList<>();
        for (var img : r.getImages()) {
            Map<String, Object> d = new LinkedHashMap<>();
            if (img.getB64Json() != null) {
                d.put("b64_json", img.getB64Json());
            }
            if (img.getUrl() != null) {
                d.put("url", img.getUrl());
            }
            if (img.getRevisedPrompt() != null) {
                d.put("revised_prompt", img.getRevisedPrompt());
            }
            data.add(d);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("created", r.getCreatedAt() != null ? r.getCreatedAt().getEpochSecond() : System.currentTimeMillis() / 1000);
        out.put("data", data);
        return withRateLimit(ResponseEntity.ok(), gateway, meta.servedBy()).contentType(MediaType.APPLICATION_JSON).body(out);
    }

    // ── models ───────────────────────────────────────────────────────

    /** Names a client may pass as {@code model}: model groups and visible aliases. */
    private TreeSet<String> modelNames() {
        TreeSet<String> names = new TreeSet<>(gateway.router().deployments().groups());
        names.addAll(props.getRouting().visibleAliases().keySet());
        return names;
    }

    private Map<String, Object> modelObject(String id) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id);
        m.put("object", "model");
        m.put("created", MODEL_CREATED);
        m.put("owned_by", ownedBy(id));
        String shutdown = shutdownDate(id);
        if (shutdown != null) {
            m.put("shutdown_date", shutdown); // only for a model the catalogue marks as deprecated
        }
        return m;
    }

    /** The shutdown date of the group's first deployment's model in the catalogue; null when unknown (or an alias). */
    private String shutdownDate(String id) {
        var reg = gateway.router().deployments();
        List<com.llmate.routing.Deployment> ds = reg.groups().contains(id) ? reg.deployments(id) : List.of();
        if (ds.isEmpty()) {
            return null;
        }
        var d = ds.get(0);
        return reg.catalog().find(d.providerType(), d.model()).map(com.llmate.routing.ModelCatalog.Info::shutdownDate).orElse(null);
    }

    /**
     * LiteLLM reports the provider of the model as {@code owned_by}: the provider type of the group's first deployment.
     * Aliases and unknown names keep {@code llmate}.
     */
    private String ownedBy(String id) {
        var reg = gateway.router().deployments();
        List<com.llmate.routing.Deployment> ds = reg.groups().contains(id) ? reg.deployments(id) : List.of();
        return ds.isEmpty() ? "llmate" : ds.get(0).providerType();
    }

    @GetMapping("/models")
    public Map<String, Object> models() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("object", "list");
        out.put("data", modelNames().stream().map(this::modelObject).toList());
        return out;
    }

    @GetMapping("/models/{*id}")
    public Map<String, Object> model(@PathVariable String id) {
        String name = id.startsWith("/") ? id.substring(1) : id;
        for (String n : modelNames()) {
            if (n.equalsIgnoreCase(name)) {
                return modelObject(n);
            }
        }
        throw new LlmException(LlmErrorCode.LLM_PROVIDER_NOT_FOUND, "The model '" + name + "' does not exist");
    }
}
