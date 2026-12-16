package com.llmate.openai;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmStreamChunk;
import com.llmate.model.LlmToolCall;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.UUID;

/**
 * Rebuilds the {@code chat.completion} of a streamed chat request from its chunks (the SDK adapters' chunks and the raw
 * frames of a wire deployment), so a {@code store=true} stream can be kept like a non-streamed completion.
 */
final class StreamedCompletion {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final long created = System.currentTimeMillis() / 1000;
    private String id;
    private String model;
    private String finish;
    private String fingerprint;
    private Map<String, Object> usage;
    private final StringBuilder content = new StringBuilder();
    private final StringBuilder reasoning = new StringBuilder();
    private final StringBuilder refusal = new StringBuilder();
    private final TreeMap<Integer, Map<String, Object>> calls = new TreeMap<>();
    private int nextCall;

    StreamedCompletion(String requestedModel) {
        this.model = requestedModel;
    }

    void accept(LlmStreamChunk c) {
        if (c.getWireData() != null) {
            wire(c.getWireData());
            return;
        }
        if (c.getId() != null && id == null) {
            id = c.getId();
        }
        if (c.getModel() != null) {
            model = c.getModel();
        }
        append(content, c.getDeltaContent());
        append(reasoning, c.getReasoningDelta());
        append(refusal, c.getRefusalDelta());
        if (c.getToolCalls() != null) {
            for (LlmToolCall t : c.getToolCalls()) {
                Map<String, Object> tc = new LinkedHashMap<>();
                tc.put("id", t.id());
                if (t.isCustom()) {
                    tc.put("type", LlmToolCall.TYPE_CUSTOM);
                    tc.put("custom", new LinkedHashMap<>(Map.of("name", t.name(), "input", t.arguments())));
                } else {
                    tc.put("type", LlmToolCall.TYPE_FUNCTION);
                    tc.put("function", new LinkedHashMap<>(Map.of("name", t.name(), "arguments", t.arguments())));
                }
                calls.put(nextCall++, tc);
            }
        }
        if (c.isFinished()) {
            finish = c.getFinishReason();
            if (c.getUsage() != null) {
                usage = OpenAiController.usage(c.getUsage());
            }
        }
    }

    private static void append(StringBuilder sb, String s) {
        if (s != null) {
            sb.append(s);
        }
    }

    @SuppressWarnings("unchecked")
    private void wire(String data) {
        JsonNode n;
        try {
            n = MAPPER.readTree(data);
        } catch (Exception e) {
            return; // [DONE] or a non-JSON frame
        }
        if (n.hasNonNull("id") && id == null) {
            id = n.get("id").asText();
        }
        if (n.hasNonNull("model")) {
            model = n.get("model").asText();
        }
        if (n.hasNonNull("system_fingerprint")) {
            fingerprint = n.get("system_fingerprint").asText();
        }
        if (n.hasNonNull("usage")) {
            usage = MAPPER.convertValue(n.get("usage"), Map.class);
        }
        JsonNode ch = n.path("choices").path(0);
        if (ch.hasNonNull("finish_reason")) {
            finish = ch.get("finish_reason").asText();
        }
        JsonNode d = ch.path("delta");
        append(content, d.path("content").isTextual() ? d.get("content").asText() : null);
        append(reasoning, d.path("reasoning_content").isTextual() ? d.get("reasoning_content").asText() : null);
        append(refusal, d.path("refusal").isTextual() ? d.get("refusal").asText() : null);
        for (JsonNode t : d.path("tool_calls")) {
            Map<String, Object> tc = calls.computeIfAbsent(t.path("index").asInt(0), i -> new LinkedHashMap<>());
            if (t.hasNonNull("id")) {
                tc.put("id", t.get("id").asText());
            }
            if (t.hasNonNull("type")) {
                tc.put("type", t.get("type").asText());
            }
            JsonNode fn = t.path("function");
            if (fn.isObject()) {
                Map<String, Object> f = (Map<String, Object>) tc.computeIfAbsent("function", k -> new LinkedHashMap<String, Object>());
                if (fn.hasNonNull("name")) {
                    f.put("name", fn.get("name").asText());
                }
                if (fn.hasNonNull("arguments")) {
                    f.merge("arguments", fn.get("arguments").asText(), (a, b) -> a + "" + b);
                }
            }
        }
    }

    /** The {@code chat.completion} object the stream amounts to. */
    Map<String, Object> toCompletion() {
        boolean hasCalls = !calls.isEmpty();
        Map<String, Object> msg = new LinkedHashMap<>();
        msg.put("role", "assistant");
        msg.put("content", hasCalls && content.length() == 0 ? null : content.toString());
        msg.put("refusal", refusal.length() == 0 ? null : refusal.toString());
        if (reasoning.length() > 0) {
            msg.put("reasoning_content", reasoning.toString());
        }
        if (hasCalls) {
            msg.put("tool_calls", new ArrayList<>(calls.values()));
        }
        Map<String, Object> ch = new LinkedHashMap<>();
        ch.put("index", 0);
        ch.put("message", msg);
        ch.put("finish_reason", finish == null || finish.isBlank() ? (hasCalls ? "tool_calls" : "stop")
                : OpenAiController.finishReasonOf(finish, hasCalls));
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id == null ? "chatcmpl-" + UUID.randomUUID() : id);
        m.put("object", "chat.completion");
        m.put("created", created);
        m.put("model", model);
        m.put("choices", List.of(ch));
        if (fingerprint != null) {
            m.put("system_fingerprint", fingerprint);
        }
        if (usage != null) {
            m.put("usage", usage);
        }
        return m;
    }
}
