package com.llmate.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import java.util.Map;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class LlmStreamChunk {
    private String id;
    private String provider;
    private String model;
    private String deltaContent;
    private boolean finished;
    private LlmUsage usage;
    private Map<String, Object> providerOptions;
    /** Tool calls carried by this chunk (null = none). */
    private java.util.List<LlmToolCall> toolCalls;
    /** Provider's finish reason on the final chunk ({@code stop}, {@code length}, {@code tool_calls}, ...); null = unknown. */
    private String finishReason;
    /** The raw {@code data:} JSON of the upstream frame, set by a wire deployment for a request carrying a wire body; null otherwise. */
    private String wireData;
    /** Reasoning / thinking text carried by this chunk (null = none); the answer text stays in {@code deltaContent}. */
    private String reasoningDelta;
    /**
     * The {@code delta.audio} of an audio answer on this chunk ({@code id}, {@code data}, {@code expires_at},
     * {@code transcript}; null = none). Set by the wire client when the request asks for audio output.
     */
    private java.util.Map<String, Object> audioDelta;
    /** The {@code delta.annotations} of this chunk (e.g. {@code url_citation}; null = none). */
    private java.util.List<java.util.Map<String, Object>> annotations;
    /** The {@code delta.refusal} of this chunk (the model's refusal text, streamed; null = none). */
    private String refusalDelta;

    public LlmStreamChunk(String id, String provider, String model, String deltaContent, boolean finished,
                          LlmUsage usage, Map<String, Object> providerOptions, java.util.List<LlmToolCall> toolCalls,
                          String finishReason, String wireData) {
        this(id, provider, model, deltaContent, finished, usage, providerOptions, toolCalls, finishReason, wireData, null, null, null, null);
    }

    public LlmStreamChunk(String id, String provider, String model, String deltaContent, boolean finished,
                          LlmUsage usage, Map<String, Object> providerOptions, java.util.List<LlmToolCall> toolCalls,
                          String finishReason) {
        this(id, provider, model, deltaContent, finished, usage, providerOptions, toolCalls, finishReason, null, null, null, null, null);
    }

    public LlmStreamChunk(String id, String provider, String model, String deltaContent, boolean finished,
                          LlmUsage usage, Map<String, Object> providerOptions) {
        this(id, provider, model, deltaContent, finished, usage, providerOptions, null, null);
    }

    public LlmStreamChunk(String id, String provider, String model, String deltaContent, boolean finished,
                          LlmUsage usage, Map<String, Object> providerOptions, java.util.List<LlmToolCall> toolCalls) {
        this(id, provider, model, deltaContent, finished, usage, providerOptions, toolCalls, null);
    }

    public static LlmStreamChunk token(String id, String provider, String model, String delta) {
        return new LlmStreamChunk(id, provider, model, delta, false, null, null);
    }

    public static LlmStreamChunk done(String id, String provider, String model, LlmUsage usage) {
        return new LlmStreamChunk(id, provider, model, "", true, usage, null);
    }
}
