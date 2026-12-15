package com.llmate.provider;

import static org.springframework.ai.anthropic.AnthropicChatModel.ANTHROPIC_PROVIDER;
import static org.springframework.ai.anthropic.AnthropicChatModel.PAYLOAD_REDACTED_THINKING;
import static org.springframework.ai.anthropic.AnthropicChatModel.PAYLOAD_SIGNATURE;

import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import com.llmate.model.LlmToolCall;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.messages.part.OpaquePayload;
import org.springframework.ai.chat.messages.part.ReasoningPart;
import org.springframework.ai.content.Media;
import org.springframework.ai.openai.OpenAiChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.definition.ToolDefinition;
import org.springframework.util.MimeType;
import org.springframework.util.MimeTypeUtils;

import java.net.URI;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.util.Map;

/** Messages (tool calls, tool results, images) and tool definitions of a request, mapped to Spring AI for OpenAI-style providers. */
public final class OpenAiChatSupport {

    private OpenAiChatSupport() {
    }

    public static List<Message> messages(LlmChatRequest req) {
        return messages(req, false);
    }

    /**
     * As {@link #messages(LlmChatRequest)}; with {@code documentUrls} (the Anthropic wire mapping), a {@code file} part whose
     * {@code file_id} is an http(s) URL (no {@code format}) becomes PDF media referencing that URL, which Spring AI's Anthropic
     * model sends as a {@code document} block with a {@code url} source (LiteLLM {@code anthropic_process_openai_file_message}),
     * and an assistant message's {@link LlmMessage#getThinkingBlocks() thinking blocks} are replayed before its text and tool calls.
     */
    public static List<Message> messages(LlmChatRequest req, boolean documentUrls) {
        List<Message> msgs = new ArrayList<>();
        for (LlmMessage m : req.getMessages()) {
            String text = m.getContent() == null ? "" : m.getContent();
            switch (m.getRole()) {
                case SYSTEM -> msgs.add(new SystemMessage(text));
                case ASSISTANT -> {
                    if (documentUrls && m.hasThinkingBlocks()) {
                        msgs.add(anthropicAssistant(m, text));
                    } else if (m.hasToolCalls()) {
                        msgs.add(AssistantMessage.builder().content(text).toolCalls(m.getToolCalls().stream()
                                .map(c -> new AssistantMessage.ToolCall(c.id(), "function", c.name(), c.arguments()))
                                .toList()).build());
                    } else {
                        msgs.add(new AssistantMessage(text));
                    }
                }
                case TOOL -> msgs.add(ToolResponseMessage.builder().responses(List.of(
                        new ToolResponseMessage.ToolResponse(m.getToolCallId(), "", text))).build());
                default -> {
                    if (m.hasImages() || m.hasAudio() || m.hasFiles()) {
                        List<Media> parts = new ArrayList<>();
                        if (m.hasImages()) {
                            m.getImages().forEach(u -> parts.add(media(u)));
                        }
                        if (m.hasAudio()) {
                            m.getAudio().forEach(u -> parts.add(media(u)));
                        }
                        if (m.hasFiles()) {
                            m.getFiles().forEach(f -> {
                                Media doc = documentUrls && LlmMessage.isDocumentUrlPart(f)
                                        ? Media.builder().mimeType(MimeType.valueOf("application/pdf"))
                                                .data(URI.create(String.valueOf(f.get("file_id")))).build()
                                        : fileMedia(f);
                                if (doc != null) {
                                    parts.add(doc);
                                }
                            });
                        }
                        msgs.add(UserMessage.builder().text(text).media(parts).build());
                    } else {
                        msgs.add(new UserMessage(text));
                    }
                }
            }
        }
        return msgs;
    }

    static Media media(String url) {
        if (url.startsWith("data:")) {
            int comma = url.indexOf(',');
            String head = url.substring(5, comma < 0 ? url.length() : comma);
            String mime = head.split(";")[0];
            byte[] data = Base64.getDecoder().decode(url.substring(comma + 1));
            return Media.builder().mimeType(mime.isEmpty() ? MimeTypeUtils.IMAGE_PNG : MimeType.valueOf(mime)).data(data).build();
        }
        String lower = url.toLowerCase(java.util.Locale.ROOT);
        MimeType type = lower.contains(".jpg") || lower.contains(".jpeg") ? MimeTypeUtils.IMAGE_JPEG
                : lower.contains(".gif") ? MimeTypeUtils.IMAGE_GIF
                : lower.contains(".webp") ? MimeType.valueOf("image/webp") : MimeTypeUtils.IMAGE_PNG;
        return Media.builder().mimeType(type).data(URI.create(url)).build();
    }

    /**
     * An OpenAI {@code file} part with inline data as media: {@code file_data} is a data URL (or bare base64, then
     * {@code format}, else PDF), named after {@code filename}. Spring AI sends a PDF as an OpenAI {@code file} part and
     * as an Anthropic {@code document} block (LiteLLM {@code anthropic_process_openai_file_message}). Null for a
     * part that only names an uploaded file ({@code file_id}): only wire deployments can send those.
     */
    public static Media fileMedia(Map<String, Object> file) {
        if (!(file.get("file_data") instanceof String data) || data.isEmpty()) {
            return null;
        }
        String url = data.startsWith("data:") ? data
                : "data:" + (file.get("format") instanceof String f && !f.isBlank() ? f : "application/pdf") + ";base64," + data;
        int comma = url.indexOf(',');
        String mime = url.substring(5, comma < 0 ? url.length() : comma).split(";")[0];
        Media.Builder b = Media.builder().mimeType(MimeType.valueOf(mime.isEmpty() ? "application/pdf" : mime))
                .data(Base64.getDecoder().decode(url.substring(comma + 1)));
        if (file.get("filename") instanceof String n && !n.isBlank()) {
            b.name(n);
        }
        return b.build();
    }

    /** Adds the headers of {@code providerOptions.http_headers} (e.g. the session affinity header) to the upstream call. */
    public static void applyHeaders(OpenAiChatOptions.Builder opts, LlmChatRequest req) {
        if (req.getProviderOptions() != null && req.getProviderOptions().get("http_headers") instanceof java.util.Map<?, ?> m
                && !m.isEmpty()) {
            java.util.Map<String, String> h = new java.util.LinkedHashMap<>();
            m.forEach((k, v) -> h.put(String.valueOf(k), String.valueOf(v)));
            opts.customHeaders(h);
        }
    }

    /** {@code providerOptions.n} > 1: asks the provider for several choices (OpenAI {@code n}). */
    public static void applyN(OpenAiChatOptions.Builder opts, LlmChatRequest req) {
        if (req.getProviderOptions() != null && req.getProviderOptions().get("n") instanceof Number n && n.intValue() > 1) {
            opts.n(n.intValue());
        }
    }

    /** The OpenAI sampling / behaviour fields the {@code /v1} controller forwards in {@code providerOptions}. */
    @SuppressWarnings("unchecked")
    public static void applyPassthrough(OpenAiChatOptions.Builder opts, LlmChatRequest req) {
        java.util.Map<String, Object> o = req.getProviderOptions();
        if (o == null) {
            return;
        }
        if (o.get("frequency_penalty") instanceof Number v) opts.frequencyPenalty(v.doubleValue());
        if (o.get("presence_penalty") instanceof Number v) opts.presencePenalty(v.doubleValue());
        if (o.get("logit_bias") instanceof java.util.Map<?, ?> m) {
            java.util.Map<String, Integer> bias = new java.util.LinkedHashMap<>();
            m.forEach((k, v) -> { if (v instanceof Number x) bias.put(String.valueOf(k), x.intValue()); });
            opts.logitBias(bias);
        }
        if (o.get("logprobs") instanceof Boolean v) opts.logprobs(v);
        if (o.get("top_logprobs") instanceof Number v) opts.topLogprobs(v.intValue());
        if (o.get("parallel_tool_calls") instanceof Boolean v) opts.parallelToolCalls(v);
        if (o.get("service_tier") instanceof String v) opts.serviceTier(v);
        if (o.get("verbosity") instanceof String v) opts.verbosity(v);
        if (o.get("prompt_cache_key") instanceof String v) opts.promptCacheKey(v);
        if (o.get("store") instanceof Boolean v) opts.store(v);
        // fields Spring AI has no option for, sent as extra body (LiteLLM's OpenAI supported params)
        java.util.Map<String, Object> extra = new java.util.LinkedHashMap<>();
        for (String k : EXTRA_BODY_OPTIONS) {
            if (o.get(k) != null) {
                extra.put(k, o.get(k));
            }
        }
        applyAudioOutput(opts, o, extra);
        if (!extra.isEmpty()) {
            opts.extraBody(extra);
        }
    }

    /**
     * OpenAI {@code message.annotations} of an assistant message: the OpenAI SDK objects Spring AI keeps in the message
     * metadata, as JSON maps. Null when none (Spring AI puts one empty map when the answer has none).
     */
    @SuppressWarnings("unchecked")
    public static List<java.util.Map<String, Object>> annotations(AssistantMessage out) {
        if (out == null || out.getMetadata() == null || !(out.getMetadata().get("annotations") instanceof List<?> l)) {
            return null;
        }
        List<java.util.Map<String, Object>> res = new ArrayList<>();
        for (Object a : l) {
            java.util.Map<String, Object> m = a instanceof java.util.Map<?, ?> mm ? (java.util.Map<String, Object>) mm
                    : com.openai.core.ObjectMappers.jsonMapper().convertValue(a, java.util.Map.class);
            if (m != null && !m.isEmpty()) {
                res.add(m);
            }
        }
        return res.isEmpty() ? null : res;
    }

    /**
     * OpenAI {@code message.audio} of a generation: Spring AI puts the clip in the assistant message media (id = audio
     * id), the expiry in the generation metadata ({@code audioExpiresAt}) and the transcript in the text when the
     * message has no text content. Null when the answer has no audio.
     */
    static java.util.Map<String, Object> audioOutput(org.springframework.ai.chat.model.Generation g) {
        if (g == null || g.getOutput() == null || g.getOutput().getMedia() == null) {
            return null;
        }
        for (Media media : g.getOutput().getMedia()) {
            if (!"audio".equals(media.getMimeType().getType())) {
                continue;
            }
            byte[] bytes;
            try {
                bytes = media.getDataAsByteArray();
            } catch (RuntimeException e) {
                continue;
            }
            java.util.Map<String, Object> a = new java.util.LinkedHashMap<>();
            a.put("id", media.getId());
            a.put("data", Base64.getEncoder().encodeToString(bytes));
            Object exp = g.getMetadata() == null ? null : g.getMetadata().get("audioExpiresAt");
            a.put("expires_at", exp instanceof Number n ? n.longValue() : exp);
            a.put("transcript", g.getOutput().getText() == null ? "" : g.getOutput().getText());
            return a;
        }
        return null;
    }

    /**
     * True when the request asks for audio output ({@code modalities} with {@code audio}, or an {@code audio} option).
     * Spring AI's streamed responses drop the audio frames, so a streamed audio answer goes through the wire client.
     */
    public static boolean audioOutputRequested(LlmChatRequest req) {
        java.util.Map<String, Object> o = req.getProviderOptions();
        if (o == null) {
            return false;
        }
        return o.get("audio") != null
                || (o.get("modalities") instanceof List<?> l && l.stream().anyMatch(v -> "audio".equals(String.valueOf(v))));
    }

    /**
     * {@code modalities} and {@code audio} ({@code voice}, {@code format}) of an audio answer. Spring AI reads the clip
     * back only when they are set as its options, which know a fixed list of voices and formats; any other value is sent
     * as extra body (the call goes through, the clip is not returned).
     */
    @SuppressWarnings("unchecked")
    static void applyAudioOutput(OpenAiChatOptions.Builder opts, java.util.Map<String, Object> o, java.util.Map<String, Object> extra) {
        Object modalities = o.get("modalities");
        Object audio = o.get("audio");
        if (modalities == null && audio == null) {
            return;
        }
        OpenAiChatOptions.AudioParameters params = null;
        if (audio instanceof java.util.Map<?, ?> a) {
            try {
                params = new OpenAiChatOptions.AudioParameters(
                        OpenAiChatOptions.AudioParameters.Voice.valueOf(String.valueOf(a.get("voice")).toUpperCase(java.util.Locale.ROOT)),
                        OpenAiChatOptions.AudioParameters.AudioResponseFormat.valueOf(
                                String.valueOf(a.get("format")).toUpperCase(java.util.Locale.ROOT)));
            } catch (IllegalArgumentException e) {
                params = null;
            }
        }
        if ((audio == null || params != null) && modalities instanceof List<?> l) {
            opts.outputModalities(l.stream().map(String::valueOf).toList());
            if (params != null) {
                opts.outputAudio(params);
            }
        } else {
            if (modalities != null) {
                extra.put("modalities", modalities);
            }
            if (audio != null) {
                extra.put("audio", audio);
            }
        }
    }

    /** OpenAI chat fields without a Spring AI option, sent through {@code extraBody}. */
    static final List<String> EXTRA_BODY_OPTIONS = List.of("prediction", "web_search_options", "safety_identifier",
            "prompt_cache_retention");

    /** All choices of a response (one per generation, with its own tool calls and finish reason). */
    public static List<com.llmate.model.LlmChoice> choices(org.springframework.ai.chat.model.ChatResponse spring) {
        List<com.llmate.model.LlmChoice> out = new java.util.ArrayList<>();
        int i = 0;
        for (var g : spring.getResults()) {
            String text = g.getOutput() == null || g.getOutput().getText() == null ? "" : g.getOutput().getText();
            com.llmate.model.LlmMessage m = com.llmate.model.LlmMessage.assistant(text);
            m.setToolCalls(toolCalls(g.getOutput()));
            m.setRefusal(refusal(g.getOutput()));
            m.setAudioOutput(audioOutput(g));
            m.setAnnotations(annotations(g.getOutput()));
            m.setReasoningContent(reasoningText(g.getOutput()));
            String fr = g.getMetadata() == null || g.getMetadata().getFinishReason() == null ? "stop"
                    : g.getMetadata().getFinishReason().toLowerCase(java.util.Locale.ROOT);
            out.add(new com.llmate.model.LlmChoice(i++, m, fr));
        }
        return out;
    }

    /** Sends the request's tool definitions and tool_choice; the model's tool calls are returned, never executed here. */
    public static void applyTools(OpenAiChatOptions.Builder opts, LlmChatRequest req) {
        List<ToolCallback> callbacks = callbacks(req);
        if (callbacks.isEmpty()) {
            return;
        }
        opts.toolCallbacks(callbacks);
        if (req.getToolChoice() != null) {
            // Spring AI reads a String (auto / none / required, or a JSON object) and silently drops any Map, so a named
            // function goes as its JSON string; other shapes keep the previous handling.
            Object choice = req.getToolChoice();
            opts.toolChoice(choice instanceof Map<?, ?> && toolChoiceKind(choice) != null ? toJson(choice) : choice);
        }
        if (allStrict(req)) {
            opts.strict(true);
        }
    }

    /**
     * True when every function tool asks for {@code strict:true}. Spring AI applies one {@code strict} flag to all
     * tools, so a mix of strict and non-strict tools is sent non-strict.
     */
    static boolean allStrict(LlmChatRequest req) {
        boolean any = false;
        for (Map<String, Object> t : req.getTools()) {
            if (t.get("function") instanceof Map<?, ?> fn && fn.get("name") != null) {
                if (!Boolean.TRUE.equals(fn.get("strict"))) {
                    return false;
                }
                any = true;
            }
        }
        return any;
    }

    /**
     * True when some function tools ask for {@code strict:true} and others do not. Spring AI cannot send that (one flag for
     * all tools), so such a request goes to the wire client, which forwards the tool definitions as given.
     */
    public static boolean mixedStrict(LlmChatRequest req) {
        boolean strict = false;
        boolean notStrict = false;
        if (req.getTools() == null) {
            return false;
        }
        for (Map<String, Object> t : req.getTools()) {
            if (t.get("function") instanceof Map<?, ?> fn && fn.get("name") != null) {
                if (Boolean.TRUE.equals(fn.get("strict"))) {
                    strict = true;
                } else {
                    notStrict = true;
                }
            }
        }
        return strict && notStrict;
    }

    /**
     * Normalised OpenAI {@code tool_choice}: {@code auto}, {@code none}, {@code required}, {@code function:<name>} for a named
     * function ({@code {"type":"function","function":{"name":..}}}); null when absent or not understood.
     */
    public static String toolChoiceKind(Object choice) {
        if (choice instanceof String c) {
            String v = c.trim().toLowerCase(java.util.Locale.ROOT);
            return v.equals("auto") || v.equals("none") || v.equals("required") ? v : null;
        }
        if (choice instanceof Map<?, ?> m && m.get("function") instanceof Map<?, ?> fn && fn.get("name") != null) {
            return "function:" + fn.get("name");
        }
        return null;
    }

    /** Stub callbacks carrying the request's OpenAI-format tool definitions (never executed). */
    public static List<ToolCallback> callbacks(LlmChatRequest req) {
        List<ToolCallback> callbacks = new ArrayList<>();
        if (req.getTools() == null) {
            return callbacks;
        }
        for (Map<String, Object> t : req.getTools()) {
            Object f = t.get("function");
            if (!(f instanceof Map<?, ?> fn) || fn.get("name") == null) {
                continue;
            }
            Object params = fn.get("parameters");
            String schema = params == null ? "{\"type\":\"object\",\"properties\":{}}" : toJson(params);
            ToolDefinition def = ToolDefinition.builder().name(fn.get("name").toString())
                    .description(fn.get("description") == null ? "" : fn.get("description").toString())
                    .inputSchema(schema).build();
            callbacks.add(new ToolCallback() {
                @Override
                public ToolDefinition getToolDefinition() {
                    return def;
                }

                @Override
                public String call(String input) {
                    throw new UnsupportedOperationException("tool calls are returned to the caller, not executed");
                }
            });
        }
        return callbacks;
    }

    /**
     * Assistant turn for the Anthropic wire, with its thinking blocks as {@link ReasoningPart}s carrying the signature (or the
     * redacted data) in an Anthropic {@link OpaquePayload}, so Spring AI rebuilds the thinking block. Parts keep the order
     * thinking, text, tool calls, which Anthropic requires.
     */
    private static Message anthropicAssistant(LlmMessage m, String text) {
        AssistantMessage.Builder<?> b = AssistantMessage.builder();
        for (Map<String, Object> block : m.getThinkingBlocks()) {
            if ("redacted_thinking".equals(block.get("type"))) {
                b.part(new ReasoningPart(null, null,
                        new OpaquePayload(ANTHROPIC_PROVIDER, PAYLOAD_REDACTED_THINKING, String.valueOf(block.get("data"))),
                        Map.of()));
            } else {
                String thinking = block.get("thinking") == null ? "" : String.valueOf(block.get("thinking"));
                b.part(new ReasoningPart(thinking, null,
                        new OpaquePayload(ANTHROPIC_PROVIDER, PAYLOAD_SIGNATURE, String.valueOf(block.get("signature"))),
                        Map.of()));
            }
        }
        b.content(text);
        if (m.hasToolCalls()) {
            b.toolCalls(m.getToolCalls().stream()
                    .map(c -> new AssistantMessage.ToolCall(c.id(), "function", c.name(), c.arguments()))
                    .toList());
        }
        return b.build();
    }

    public static List<LlmToolCall> toolCalls(AssistantMessage out) {
        if (out == null || !out.hasToolCalls()) {
            return null;
        }
        return out.getToolCalls().stream().map(c -> new LlmToolCall(c.id(), c.name(), c.arguments())).toList();
    }

    private static String toJson(Object o) {
        return tools.jackson.databind.json.JsonMapper.builder().build().writeValueAsString(o);
    }

    /** Assistant message of a Spring AI response, with the tool calls and the refusal the model returned. */
    public static LlmMessage assistant(org.springframework.ai.chat.model.ChatResponse spring, String content) {
        LlmMessage m = LlmMessage.assistant(content);
        if (spring.getResult() != null) {
            m.setToolCalls(toolCalls(spring.getResult().getOutput()));
            m.setRefusal(refusal(spring.getResult().getOutput()));
            m.setAudioOutput(audioOutput(spring.getResult()));
            m.setAnnotations(annotations(spring.getResult().getOutput()));
            m.setReasoningContent(reasoningText(spring.getResult().getOutput()));
            m.setThinkingBlocks(thinkingBlocks(spring.getResult().getOutput()));
        }
        return m;
    }

    /**
     * The Anthropic thinking blocks of a Spring AI assistant message, as the wire returns them ({@code {type:thinking,
     * thinking, signature}} or {@code {type:redacted_thinking, data}}), so a client can echo them back on the next turn. Only
     * parts carrying an Anthropic payload count (the inverse of {@link #anthropicAssistant}); null when there are none.
     */
    public static List<Map<String, Object>> thinkingBlocks(AssistantMessage out) {
        if (out == null || out.getReasoning() == null) {
            return null;
        }
        List<Map<String, Object>> blocks = new ArrayList<>();
        for (ReasoningPart p : out.getReasoning()) {
            OpaquePayload payload = p.payload();
            if (payload == null || !ANTHROPIC_PROVIDER.equals(payload.provider())) {
                continue;
            }
            if (PAYLOAD_REDACTED_THINKING.equals(payload.kind())) {
                blocks.add(Map.of("type", "redacted_thinking", "data", String.valueOf(payload.data())));
            } else if (PAYLOAD_SIGNATURE.equals(payload.kind())) {
                Map<String, Object> block = new java.util.LinkedHashMap<>();
                block.put("type", "thinking");
                block.put("thinking", p.text() == null ? "" : p.text());
                block.put("signature", String.valueOf(payload.data()));
                blocks.add(block);
            }
        }
        return blocks.isEmpty() ? null : blocks;
    }

    /**
     * The reasoning / thinking text of a Spring AI assistant message (its {@code ReasoningPart}s joined in order: OpenAI
     * {@code reasoning_content}, Anthropic {@code thinking} blocks); null when the model returned none.
     */
    public static String reasoningText(AssistantMessage out) {
        if (out == null || out.getReasoning() == null) {
            return null;
        }
        String text = out.getReasoning().stream()
                .map(p -> p.text() == null ? "" : p.text())
                .filter(t -> !t.isEmpty())
                .collect(java.util.stream.Collectors.joining());
        return text.isEmpty() ? null : text;
    }

    /**
     * The OpenAI {@code message.refusal} of an assistant message. The OpenAI SDK puts it in the message metadata (empty when
     * the model did not refuse); null when absent.
     */
    public static String refusal(AssistantMessage out) {
        if (out == null || out.getMetadata() == null) {
            return null;
        }
        return out.getMetadata().get("refusal") instanceof String s && !s.isBlank() ? s : null;
    }

}
