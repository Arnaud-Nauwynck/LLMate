package com.llmate.openai;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.gateway.LlmGateway;
import com.llmate.model.LlmPassthroughRequest;
import com.llmate.model.LlmPassthroughResponse;
import com.llmate.model.LlmUsage;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.http.codec.ServerSentEvent;
import reactor.core.publisher.Flux;
import reactor.core.scheduler.Schedulers;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;

/**
 * {@code POST /v1/responses} with a built-in tool the chat bridge cannot run ({@code code_interpreter},
 * {@code image_generation}, {@code computer_use_preview}, {@code local_shell}, {@code shell}, {@code apply_patch}...):
 * forwarded as is to an {@code openai-passthrough} deployment of the model, which runs it natively (LiteLLM passes these
 * tools to providers that support them). The upstream keeps the state: the response id is remembered for the deployment
 * ({@link WireIdAffinity}), so {@code GET / DELETE /v1/responses/{id}}, {@code cancel}, {@code input_items} and a later
 * {@code previous_response_id} reach it. Without such a deployment the request stays a 400 (maintainer decision 2026-12-10).
 * Spend: the {@code usage} of the answer (or of the {@code response.completed} event) at the deployment's price.
 */
final class ResponsesForwarder {

    /** Tool types the chat bridge handles itself. */
    /** Pseudo tool type of a stored prompt template ({@code prompt}: id, version, variables), forwarded raw like a built-in tool. */
    static final String PROMPT_TEMPLATE = "prompt";

    static final Set<String> BRIDGED_TOOLS = Set.of("function", "custom", "mcp", "file_search", "web_search", "web_search_preview",
            "web_search_2025_08_26",
            "namespace");

    /** The web search tool types: {@code web_search}, its preview and its dated alias. */
    static boolean isWebSearch(Object type) {
        return "web_search".equals(type) || "web_search_preview".equals(type) || "web_search_2025_08_26".equals(type);
    }

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final LlmGateway gateway;
    private final WireIdAffinity affinity;

    ResponsesForwarder(LlmGateway gateway, WireIdAffinity affinity) {
        this.gateway = gateway;
        this.affinity = affinity;
    }

    /** Shell tools the client executes (local_shell, shell with a local environment): the bridge turns them into function calls. */
    private static boolean clientShell(Map<?, ?> tool) {
        return "local_shell".equals(tool.get("type")) || "apply_patch".equals(tool.get("type"))
                || OpenAiResponsesController.clientToolSearch(tool)
                || "computer".equals(tool.get("type")) || "computer_use_preview".equals(tool.get("type"))
                || "shell".equals(tool.get("type")) && tool.get("environment") instanceof Map<?, ?> e && "local".equals(e.get("type"));
    }

    /** The type of the first tool the bridge cannot run, if any. */
    static Optional<String> hostedTool(Map<String, Object> body) {
        return hostedTool(body, false);
    }

    /** As {@link #hostedTool(Map)}; with {@code emulateImage} the {@code image_generation} tool counts as bridged (run by LLMate). */
    static Optional<String> hostedTool(Map<String, Object> body, boolean emulateImage) {
        return hostedTool(body, emulateImage, false);
    }

    /** As above; with {@code emulateCode} the {@code code_interpreter} tool counts as bridged (run by LLMate in a sandbox). */
    static Optional<String> hostedTool(Map<String, Object> body, boolean emulateImage, boolean emulateCode) {
        return hostedTool(body, emulateImage, emulateCode, false);
    }

    /** As above; with {@code emulateProgram} the {@code programmatic_tool_calling} tool counts as bridged (run by LLMate). */
    static Optional<String> hostedTool(Map<String, Object> body, boolean emulateImage, boolean emulateCode, boolean emulateProgram) {
        if (!(body.get("tools") instanceof List<?> tools)) {
            return Optional.empty();
        }
        for (Object t : tools) {
            if (t instanceof Map<?, ?> m && !BRIDGED_TOOLS.contains(String.valueOf(m.get("type"))) && !clientShell(m)
                    && !(emulateImage && "image_generation".equals(m.get("type")))
                    && !(emulateCode && "code_interpreter".equals(m.get("type")))
                    && !(emulateCode && OpenAiResponsesController.hostedShell(m))
                    && !(emulateImage && emulateProgram && "programmatic_tool_calling".equals(m.get("type")))
                    // with emulation allowed (no wire deployment serves the model) LLMate runs a server tool_search itself
                    && !(emulateImage && OpenAiResponsesController.serverToolSearch(m))) {
                return Optional.of(String.valueOf(m.get("type")));
            }
        }
        return Optional.empty();
    }

    /**
     * Forwards the create call; streams are relayed event by event. {@code onDone} receives the output items of a
     * successful answer (the completed or incomplete response), once. The {@code conversation} key is LLMate's own
     * (its id means nothing upstream), so it is not forwarded.
     */
    ResponseEntity<Object> create(Map<String, Object> request, String tool, Consumer<List<Map<String, Object>>> onDone) {
        if (!(request.get("model") instanceof String model) || model.isBlank()) {
            throw new OpenAiController.OpenAiBadRequest("'model' is a required property", "model", "missing_required_parameter");
        }
        Map<String, Object> body = new LinkedHashMap<>(request);
        body.remove("conversation");
        body.remove(OpenAiResponsesController.LOADED_TOOLS_KEY); // LLMate's own, means nothing upstream
        boolean stream = Boolean.TRUE.equals(body.get("stream"));
        String pinned = body.get("previous_response_id") instanceof String prev
                ? affinity.lookup("/responses/" + prev).orElse(null) : null;
        var req = new LlmPassthroughRequest("POST", "/responses", null, "application/json", json(body), m -> {
            Map<String, Object> b = new LinkedHashMap<>(body);
            b.put("model", m);
            return json(b);
        }, stream);
        com.llmate.gateway.NonChatCallLoop.OpResult<LlmPassthroughResponse> meta;
        try {
            meta = gateway.passthroughWithMeta(model, req, Set.of(), pinned);
        } catch (com.llmate.exception.LlmNoProviderFoundException | com.llmate.exception.LlmNoDeploymentException
                | UnsupportedOperationException e) {
            throw refusal(tool);
        }
        String servedBy = meta.servedBy();
        String deploymentId = gateway.router().deployments().deploymentOfServedBy(servedBy)
                .map(com.llmate.routing.Deployment::id).orElse(null);
        LlmPassthroughResponse r = meta.value();
        if (stream && r.stream() != null && r.status() / 100 == 2) {
            return OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, servedBy)
                    .contentType(MediaType.TEXT_EVENT_STREAM).body(relay(r, servedBy, deploymentId, onDone));
        }
        byte[] answer = r.stream() != null ? readAll(r) : r.body();
        if (r.status() / 100 == 2) {
            affinity.record(answer, deploymentId);
            try {
                JsonNode resp = MAPPER.readTree(answer);
                recordSpend(servedBy, resp);
                onDone.accept(outputOf(resp));
            } catch (IOException | RuntimeException ignored) {
                // not JSON: forwarded all the same
            }
        }
        return answer(r.status(), r.contentType(), answer, servedBy);
    }

    /**
     * A read, delete or cancel of a response that is not in LLMate's store but was created on a wire deployment: sent to
     * that deployment. Empty when the id is unknown to both.
     */
    Optional<ResponseEntity<Object>> byId(String method, String id, String suffix, String query) {
        String path = "/responses/" + id + (suffix == null ? "" : suffix);
        Optional<String> pinned = affinity.lookup(path);
        if (pinned.isEmpty()) {
            return Optional.empty();
        }
        var meta = gateway.passthroughWithMeta(null, new LlmPassthroughRequest(method, path, query, null, new byte[0], null),
                Set.of(), pinned.get());
        LlmPassthroughResponse r = meta.value();
        return Optional.of(answer(r.status(), r.contentType(), r.stream() != null ? readAll(r) : r.body(), meta.servedBy()));
    }

    /** True when the response {@code id} was created on a wire deployment. */
    boolean byIdKnown(String id) {
        return affinity.lookup("/responses/" + id).isPresent();
    }

    private ResponseEntity<Object> answer(int status, String contentType, byte[] body, String servedBy) {
        ResponseEntity.BodyBuilder b = OpenAiController.withRateLimit(ResponseEntity.status(status), gateway, servedBy);
        b.contentType(contentType != null ? MediaType.parseMediaType(contentType) : MediaType.APPLICATION_JSON);
        return b.body(body);
    }

    static OpenAiController.OpenAiBadRequest refusal(String tool) {
        if (PROMPT_TEMPLATE.equals(tool)) {
            return new OpenAiController.OpenAiBadRequest("stored 'prompt' templates are not supported", "prompt", "unsupported_parameter");
        }
        return new OpenAiController.OpenAiBadRequest("tool type '" + tool + "' is not supported (function tools only;"
                + " built-in tools are forwarded to openai-passthrough deployments only)", "tools", "unsupported_parameter");
    }

    /** Upstream SSE events relayed one by one; the created id is remembered, the completed usage priced. */
    private Flux<ServerSentEvent<String>> relay(LlmPassthroughResponse r, String servedBy, String deploymentId,
            Consumer<List<Map<String, Object>>> onDone) {
        return Flux.using(() -> new BufferedReader(new InputStreamReader(r.stream(), StandardCharsets.UTF_8)),
                        reader -> Flux.fromStream(reader.lines()), reader -> {
                            try {
                                reader.close();
                            } catch (IOException ignored) {
                                // already closed
                            }
                        })
                .subscribeOn(Schedulers.boundedElastic())
                .bufferUntil(String::isEmpty)
                .filter(lines -> lines.stream().anyMatch(l -> l.startsWith("data:")))
                .map(lines -> {
                    String event = null;
                    StringBuilder data = new StringBuilder();
                    for (String l : lines) {
                        if (l.startsWith("event:")) {
                            event = l.substring(6).trim();
                        } else if (l.startsWith("data:")) {
                            data.append(data.isEmpty() ? "" : "\n").append(l.substring(5).trim());
                        }
                    }
                    onEvent(data.toString(), servedBy, deploymentId, onDone);
                    ServerSentEvent.Builder<String> b = ServerSentEvent.<String>builder().data(data.toString());
                    return event == null ? b.build() : b.event(event).build();
                });
    }

    private void onEvent(String data, String servedBy, String deploymentId, Consumer<List<Map<String, Object>>> onDone) {
        if (!data.contains("\"response.created\"") && !data.contains("\"response.completed\"")
                && !data.contains("\"response.incomplete\"")) {
            return;
        }
        try {
            JsonNode ev = MAPPER.readTree(data);
            JsonNode resp = ev.path("response");
            String type = ev.path("type").asText();
            if ("response.created".equals(type) && resp.hasNonNull("id")) {
                affinity.record(MAPPER.writeValueAsBytes(Map.of("id", resp.get("id").asText())), deploymentId);
            } else if (!"response.created".equals(type)) {
                recordSpend(servedBy, resp);
                onDone.accept(outputOf(resp));
            }
        } catch (IOException | RuntimeException ignored) {
            // relayed all the same
        }
    }

    private static final TypeReference<List<Map<String, Object>>> ITEMS = new TypeReference<>() { };

    /** The {@code output} items of a response object, as stored in a conversation. */
    private static List<Map<String, Object>> outputOf(JsonNode response) {
        return response.path("output").isArray() ? MAPPER.convertValue(response.path("output"), ITEMS) : List.of();
    }

    /** Prices the Responses {@code usage} ({@code input_tokens}, {@code output_tokens}, cached and reasoning details). */
    private void recordSpend(String servedBy, JsonNode response) {
        JsonNode u = response.path("usage");
        if (!u.isObject()) {
            return;
        }
        LlmUsage usage = LlmUsage.of(u.path("input_tokens").asInt(), u.path("output_tokens").asInt());
        usage.setCachedTokens(u.path("input_tokens_details").path("cached_tokens").asInt());
        usage.setReasoningTokens(u.path("output_tokens_details").path("reasoning_tokens").asInt());
        var cost = gateway.costOfServed(servedBy, usage);
        if (cost != null) {
            gateway.recordSpendOfServed(servedBy, cost.total());
        }
    }

    private static byte[] readAll(LlmPassthroughResponse r) {
        try (var in = r.stream()) {
            return in.readAllBytes();
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    private static byte[] json(Map<String, Object> b) {
        try {
            return MAPPER.writeValueAsBytes(b);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }
}
