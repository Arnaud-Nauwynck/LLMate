package com.llmate.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.List;
import java.util.Map;

@Data
@Builder(toBuilder = true)
@NoArgsConstructor
@AllArgsConstructor
public class LlmMessage {
    private MessageRole role;
    private String content;
    /** Tool calls requested by an assistant message (null / empty = none). */
    private List<LlmToolCall> toolCalls;
    /** For a {@code tool} message: the id of the call it answers. */
    private String toolCallId;
    /** Image URLs (http or data:) attached to a user message. */
    private List<String> images;
    /** Audio clips attached to a user message, as {@code data:audio/<format>;base64,...} URLs. */
    private List<String> audio;
    /** Video URLs (http, gs:// or data:) attached to a user message. */
    private List<String> video;
    /** Assistant message only: the model's refusal text (OpenAI {@code message.refusal}); null when none. */
    private String refusal;
    /**
     * OpenAI {@code file} content parts of a user message, each the part's {@code file} object as received
     * ({@code file_data} as a data URL, {@code file_id}, {@code filename}, {@code format}); null when none.
     */
    private List<Map<String, Object>> files;
    /**
     * OpenAI {@code image_url.detail} of each entry of {@code images} ({@code auto}, {@code low}, {@code high}; null entries
     * when a part had none); null when no part had one.
     */
    private List<String> imageDetails;
    /** OpenAI message {@code name} (participant name); null when none. Sent only by the OpenAI wire mapping. */
    private String name;
    /**
     * Assistant message only: OpenAI {@code message.audio} of an audio answer ({@code modalities:["text","audio"]}):
     * {@code id}, {@code data} (base64), {@code expires_at}, {@code transcript}; null when none.
     */
    private Map<String, Object> audioOutput;
    /** Assistant message only: OpenAI {@code message.annotations} (e.g. {@code url_citation} of web search); null when none. */
    private List<Map<String, Object>> annotations;
    /**
     * Assistant message only: the model's reasoning / thinking text (OpenAI-compatible {@code reasoning_content}, Anthropic
     * {@code thinking} blocks, Gemini thoughts); null when the model returned none.
     */
    private String reasoningContent;
    /**
     * Assistant message only: the Anthropic thinking blocks of the turn, replayed to Anthropic before the tool calls:
     * {@code {type:thinking, thinking, signature}} or {@code {type:redacted_thinking, data}}; null when none.
     */
    private List<Map<String, Object>> thinkingBlocks;

    public LlmMessage(MessageRole role, String content, List<LlmToolCall> toolCalls, String toolCallId, List<String> images,
                      List<String> audio, List<String> video, String refusal, List<Map<String, Object>> files,
                      List<String> imageDetails, String name, Map<String, Object> audioOutput, List<Map<String, Object>> annotations) {
        this(role, content, toolCalls, toolCallId, images, audio, video, refusal, files, imageDetails, name, audioOutput,
                annotations, null, null);
    }

    public LlmMessage(MessageRole role, String content, List<LlmToolCall> toolCalls, String toolCallId, List<String> images,
                      List<String> audio, List<String> video, String refusal, List<Map<String, Object>> files,
                      List<String> imageDetails, String name, Map<String, Object> audioOutput) {
        this(role, content, toolCalls, toolCallId, images, audio, video, refusal, files, imageDetails, name, audioOutput, null);
    }

    public LlmMessage(MessageRole role, String content, List<LlmToolCall> toolCalls, String toolCallId, List<String> images,
                      List<String> audio, List<String> video, String refusal, List<Map<String, Object>> files,
                      List<String> imageDetails, String name) {
        this(role, content, toolCalls, toolCallId, images, audio, video, refusal, files, imageDetails, name, null);
    }

    public LlmMessage(MessageRole role, String content, List<LlmToolCall> toolCalls, String toolCallId, List<String> images,
                      List<String> audio, List<String> video, String refusal, List<Map<String, Object>> files,
                      List<String> imageDetails) {
        this(role, content, toolCalls, toolCallId, images, audio, video, refusal, files, imageDetails, null);
    }

    public LlmMessage(MessageRole role, String content, List<LlmToolCall> toolCalls, String toolCallId, List<String> images,
                      List<String> audio, List<String> video, String refusal, List<Map<String, Object>> files) {
        this(role, content, toolCalls, toolCallId, images, audio, video, refusal, files, null);
    }

    public LlmMessage(MessageRole role, String content, List<LlmToolCall> toolCalls, String toolCallId, List<String> images,
                      List<String> audio, List<String> video, String refusal) {
        this(role, content, toolCalls, toolCallId, images, audio, video, refusal, null);
    }

    public LlmMessage(MessageRole role, String content, List<LlmToolCall> toolCalls, String toolCallId, List<String> images,
                      List<String> audio, List<String> video) {
        this(role, content, toolCalls, toolCallId, images, audio, video, null);
    }

    public LlmMessage(MessageRole role, String content, List<LlmToolCall> toolCalls, String toolCallId, List<String> images,
                      List<String> audio) {
        this(role, content, toolCalls, toolCallId, images, audio, null, null);
    }

    public LlmMessage(MessageRole role, String content, List<LlmToolCall> toolCalls, String toolCallId, List<String> images) {
        this(role, content, toolCalls, toolCallId, images, null, null, null);
    }

    public LlmMessage(MessageRole role, String content) {
        this(role, content, null, null, null, null, null, null);
    }

    public boolean hasToolCalls() {
        return toolCalls != null && !toolCalls.isEmpty();
    }

    public boolean hasImages() {
        return images != null && !images.isEmpty();
    }

    public boolean hasAudio() {
        return audio != null && !audio.isEmpty();
    }

    public boolean hasThinkingBlocks() {
        return thinkingBlocks != null && !thinkingBlocks.isEmpty();
    }

    public boolean hasFiles() {
        return files != null && !files.isEmpty();
    }

    /** True when a {@code file} part names an uploaded file ({@code file_id}) without carrying its data. */
    public boolean hasFileIds() {
        return hasFiles() && files.stream().anyMatch(LlmMessage::isFileIdPart);
    }

    /** True for a {@code file} part that names a file ({@code file_id}) without carrying its data. */
    public static boolean isFileIdPart(Map<String, Object> f) {
        return f.get("file_data") == null && f.get("file_id") != null;
    }

    /**
     * True for a {@code file} part whose {@code file_id} is an http(s) URL and has no {@code format}: Anthropic receives it as
     * a {@code document} block with a {@code url} source (LiteLLM {@code anthropic_infer_file_id_content_type}).
     */
    public static boolean isDocumentUrlPart(Map<String, Object> f) {
        return isFileIdPart(f) && f.get("format") == null && String.valueOf(f.get("file_id")).startsWith("http");
    }

    /** The {@code detail} of image {@code i}, null when it had none. */
    public String imageDetail(int i) {
        return imageDetails == null || i >= imageDetails.size() ? null : imageDetails.get(i);
    }

    public boolean hasVideo() {
        return video != null && !video.isEmpty();
    }

    public static LlmMessage system(String content) {
        return new LlmMessage(MessageRole.SYSTEM, content);
    }

    public static LlmMessage user(String content) {
        return new LlmMessage(MessageRole.USER, content);
    }

    public static LlmMessage assistant(String content) {
        return new LlmMessage(MessageRole.ASSISTANT, content);
    }
}
