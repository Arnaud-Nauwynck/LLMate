package com.llmate.provider.openai;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.exception.LlmAuthException;
import com.llmate.exception.LlmException;
import com.llmate.exception.LlmFailureKind;
import com.llmate.exception.LlmProviderException;
import com.llmate.exception.LlmRateLimitException;
import com.llmate.model.LlmImageEditRequest;
import com.llmate.model.LlmImageRequest;
import com.llmate.model.LlmImageResponse;
import com.llmate.model.LlmTranscriptionRequest;
import com.llmate.model.LlmTranscriptionResponse;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Audio translation ({@code POST /audio/translations}, LiteLLM {@code audio_translation}) for the {@code openai}
 * provider, and transcription ({@code POST /audio/transcriptions}) for its model-list deployments. Spring AI 2.x has no
 * translation call and its transcription model is global only, so this sends the OpenAI multipart request itself (JDK
 * {@link HttpClient}, no retries: the router owns them). Translation output is always English text.
 */
public final class OpenAiAudioTranslator {

    static final String PROVIDER = "openai";
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final String AZURE_API_VERSION = "2024-10-21";

    private final HttpClient http;
    private final String baseUrl;
    private final String apiKey;
    private final Duration timeout;
    private final String provider;
    /** Azure only: the resource root, the deployment (the model) and the api-version; null for OpenAI. */
    private final String azureRoot;
    private final String azureDeployment;
    private final String azureApiVersion;
    /** Azure only: Entra ID bearer token source (sent instead of {@code api-key}); null for an API key. */
    private final java.util.function.Supplier<String> azureBearer;

    OpenAiAudioTranslator(String baseUrl, String apiKey, Duration timeout) {
        this(baseUrl, apiKey, timeout, PROVIDER);
    }

    /** {@code provider}: id reported in responses and errors (the deployment id on model-list deployments). */
    public OpenAiAudioTranslator(String baseUrl, String apiKey, Duration timeout, String provider) {
        this.provider = provider;
        // spring.ai.openai.base-url is the bare host (Spring AI adds /v1); LLMate's own base URLs include it
        String base = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
        this.baseUrl = base.endsWith("/v1") ? base : base + "/v1";
        this.apiKey = apiKey;
        this.timeout = timeout;
        this.http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
        this.azureRoot = null;
        this.azureDeployment = null;
        this.azureApiVersion = null;
        this.azureBearer = null;
    }

    private OpenAiAudioTranslator(String root, String apiKey, Duration timeout, String provider, String deployment,
            String apiVersion, java.util.function.Supplier<String> bearer) {
        this.provider = provider;
        this.baseUrl = null;
        this.apiKey = apiKey;
        this.timeout = timeout;
        this.http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
        this.azureRoot = root.endsWith("/") ? root.substring(0, root.length() - 1) : root;
        this.azureDeployment = deployment;
        this.azureApiVersion = apiVersion == null || apiVersion.isBlank() ? AZURE_API_VERSION : apiVersion;
        this.azureBearer = bearer;
    }

    /**
     * Azure OpenAI deployment: {@code {root}/openai/deployments/{deployment}/audio/...?api-version=}, authenticated with
     * {@code api-key}, or with the Entra bearer token when {@code bearer} is given.
     */
    public static OpenAiAudioTranslator azure(String root, String apiKey, Duration timeout, String provider,
            String deployment, String apiVersion, java.util.function.Supplier<String> bearer) {
        return new OpenAiAudioTranslator(root, apiKey, timeout, provider, deployment, apiVersion, bearer);
    }

    /** Sends the request; {@code language} is not an OpenAI field of translations and is ignored. */
    public LlmTranscriptionResponse translate(LlmTranscriptionRequest request) {
        String fmt = request.getResponseFormat() != null ? request.getResponseFormat() : "json";
        return send("/audio/translations", request, fmt, false);
    }

    /**
     * Transcription; whisper models are asked for {@code verbose_json} (duration and segments: per-second price,
     * {@code srt} / {@code vtt} rendering), other models ({@code gpt-4o-transcribe}) for {@code json} with token usage.
     */
    public LlmTranscriptionResponse transcribe(LlmTranscriptionRequest request) {
        String model = request.getModel() != null ? request.getModel() : "whisper-1";
        boolean whisper = model.toLowerCase(java.util.Locale.ROOT).startsWith("whisper");
        // a diarizing model answers speaker labels only in diarized_json
        boolean diarized = "diarized_json".equals(request.getResponseFormat());
        return send("/audio/transcriptions", request, whisper ? "verbose_json" : diarized ? "diarized_json" : "json", true);
    }

    private LlmTranscriptionResponse send(String path, LlmTranscriptionRequest request, String fmt, boolean transcribe) {
        String model = request.getModel() != null ? request.getModel() : "whisper-1";
        String boundary = "----llmate" + System.nanoTime();
        byte[] body;
        try {
            body = multipart(boundary, request, model, fmt, transcribe);
        } catch (IOException e) {
            throw new LlmProviderException(provider, "cannot read the audio: " + e.getMessage(), e);
        }
        String answer = post(path, boundary, body);
        return parse(provider, model, fmt, answer, transcribe ? null : "english");
    }

    /**
     * Image edit ({@code /images/edits}, multipart): the source images as {@code image} (one) or {@code image[]} (several),
     * the mask, the prompt and the options. The answer is kept as the upstream body too ({@code usage} included).
     */
    public LlmImageResponse edit(LlmImageEditRequest r) {
        String model = r.getModel() != null ? r.getModel() : "gpt-image-1";
        String boundary = "----llmate" + System.nanoTime();
        byte[] body;
        try {
            body = editMultipart(boundary, r, model);
        } catch (IOException e) {
            throw new LlmProviderException(provider, "cannot read the image: " + e.getMessage(), e);
        }
        return parseImages(provider, model, post("/images/edits", boundary, body));
    }

    /**
     * Image generation ({@code /images/generations}, JSON): the caller's body as received, with the model, prompt, n, size,
     * quality and style of the request. The answer is kept as the upstream body too ({@code usage} included), for pricing.
     */
    public LlmImageResponse generate(LlmImageRequest r, String defaultModel) {
        var body = new java.util.LinkedHashMap<String, Object>();
        if (r.getWireBody() != null) {
            body.putAll(r.getWireBody());
        }
        String model = r.getModel() != null ? r.getModel() : defaultModel;
        body.put("model", model);
        body.put("prompt", r.getPrompt());
        body.put("n", r.getN() != null ? r.getN() : 1);
        if (r.getSize() != null) {
            body.put("size", r.getSize());
        }
        if (r.getQuality() != null) {
            body.put("quality", r.getQuality());
        }
        if (r.getStyle() != null) {
            body.put("style", r.getStyle());
        }
        byte[] json;
        try {
            json = JSON.writeValueAsBytes(body);
        } catch (IOException e) {
            throw new LlmProviderException(provider, "cannot encode the image request: " + e.getMessage(), e);
        }
        return parseImages(provider, model, postBytes("/images/generations", "application/json", json));
    }

    /**
     * Image variation ({@code /images/variations}, multipart): the one source image with the count, size and response format.
     * The prompt and the mask do not apply.
     */
    public LlmImageResponse vary(LlmImageEditRequest r) {
        String model = r.getModel() != null ? r.getModel() : "dall-e-2";
        String boundary = "----llmate" + System.nanoTime();
        byte[] body;
        try {
            body = variationMultipart(boundary, r, model);
        } catch (IOException e) {
            throw new LlmProviderException(provider, "cannot read the image: " + e.getMessage(), e);
        }
        return parseImages(provider, model, post("/images/variations", boundary, body));
    }

    private static byte[] variationMultipart(String boundary, LlmImageEditRequest r, String model) throws IOException {
        var out = new java.io.ByteArrayOutputStream();
        field(out, boundary, "model", model);
        optionalField(out, boundary, "n", r.getN());
        optionalField(out, boundary, "size", r.getSize());
        optionalField(out, boundary, "response_format", r.getResponseFormat());
        for (Map.Entry<String, Object> e : r.getOptions().entrySet()) {
            optionalField(out, boundary, e.getKey(), e.getValue());
        }
        for (LlmImageEditRequest.ImageUpload img : r.getImages()) {
            file(out, boundary, "image", img);
        }
        out.write(("--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8));
        return out.toByteArray();
    }

    /**
     * Text to speech ({@code /audio/speech}): the voice goes as given (compatible servers have their own voice names),
     * {@code instructions} and {@code speed} only when set. The answer is the audio itself.
     */
    public com.llmate.model.LlmTtsResponse speech(com.llmate.model.LlmTtsRequest r, String defaultModel) {
        String model = r.getModel() != null ? r.getModel() : defaultModel;
        java.util.Map<String, Object> body = new java.util.LinkedHashMap<>();
        body.put("model", model);
        body.put("input", r.getInput());
        body.put("voice", r.getVoice());
        String format = r.getResponseFormat() != null ? r.getResponseFormat() : "mp3";
        body.put("response_format", format);
        if (r.getSpeed() != null) {
            body.put("speed", r.getSpeed());
        }
        if (r.getInstructions() != null) {
            body.put("instructions", r.getInstructions());
        }
        try {
            byte[] audio = postRaw("/audio/speech", "application/json", JSON.writeValueAsBytes(body));
            return new com.llmate.model.LlmTtsResponse(provider, model, audio, format);
        } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
            throw new LlmProviderException(provider, "cannot build the speech request: " + e.getMessage(), e);
        }
    }

    /** POSTs a multipart body to {@code path} (under {@code /v1}, or the Azure deployment) and returns the answer body. */
    private String post(String path, String boundary, byte[] body) {
        return postBytes(path, "multipart/form-data; boundary=" + boundary, body);
    }

    /** POSTs {@code body} with {@code contentType} to {@code path} (under {@code /v1}, or the Azure deployment). */
    private String postBytes(String path, String contentType, byte[] body) {
        return new String(postRaw(path, contentType, body), StandardCharsets.UTF_8);
    }

    /** As {@link #postBytes}, the answer body kept as bytes (audio). */
    private byte[] postRaw(String path, String contentType, byte[] body) {
        URI uri = azureDeployment == null ? URI.create(baseUrl + path)
                : URI.create(azureRoot + "/openai/deployments/" + azureDeployment + path + "?api-version=" + azureApiVersion);
        HttpRequest.Builder b = HttpRequest.newBuilder(uri)
                .header("Content-Type", contentType)
                .POST(HttpRequest.BodyPublishers.ofByteArray(body));
        if (azureDeployment != null) {
            if (azureBearer != null) {
                b.header("Authorization", "Bearer " + azureBearer.get());
            } else if (apiKey != null && !apiKey.isBlank()) {
                b.header("api-key", apiKey);
            }
        } else if (apiKey != null && !apiKey.isBlank()) {
            b.header("Authorization", "Bearer " + apiKey);
        }
        if (timeout != null) {
            b.timeout(timeout);
        }
        HttpResponse<byte[]> res;
        try {
            res = http.send(b.build(), HttpResponse.BodyHandlers.ofByteArray());
        } catch (IOException e) {
            throw new LlmProviderException(provider, "audio request failed: " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new LlmProviderException(provider, "audio request interrupted", e);
        }
        if (res.statusCode() / 100 != 2) {
            throw httpError(res.statusCode(), res.headers().allValues("retry-after"), new String(res.body(), StandardCharsets.UTF_8));
        }
        return res.body();
    }

    private static byte[] editMultipart(String boundary, LlmImageEditRequest r, String model) throws IOException {
        var out = new java.io.ByteArrayOutputStream();
        field(out, boundary, "model", model);
        field(out, boundary, "prompt", r.getPrompt());
        optionalField(out, boundary, "n", r.getN());
        optionalField(out, boundary, "size", r.getSize());
        optionalField(out, boundary, "quality", r.getQuality());
        optionalField(out, boundary, "background", r.getBackground());
        optionalField(out, boundary, "output_format", r.getOutputFormat());
        optionalField(out, boundary, "input_fidelity", r.getInputFidelity());
        optionalField(out, boundary, "response_format", r.getResponseFormat());
        for (Map.Entry<String, Object> e : r.getOptions().entrySet()) {
            optionalField(out, boundary, e.getKey(), e.getValue());
        }
        String imageName = r.getImages().size() > 1 ? "image[]" : "image";
        for (LlmImageEditRequest.ImageUpload img : r.getImages()) {
            file(out, boundary, imageName, img);
        }
        if (r.getMask() != null) {
            file(out, boundary, "mask", r.getMask());
        }
        out.write(("--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8));
        return out.toByteArray();
    }

    private static void optionalField(java.io.ByteArrayOutputStream out, String boundary, String name, Object value) {
        if (value != null) {
            field(out, boundary, name, String.valueOf(value));
        }
    }

    private static void file(java.io.ByteArrayOutputStream out, String boundary, String name,
            LlmImageEditRequest.ImageUpload f) throws IOException {
        String fname = f.filename() != null ? f.filename() : "image.png";
        String ctype = f.contentType() != null ? f.contentType() : "application/octet-stream";
        out.write(("--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + name + "\"; filename=\"" + fname
                + "\"\r\nContent-Type: " + ctype + "\r\n\r\n").getBytes(StandardCharsets.UTF_8));
        out.write(f.bytes());
        out.write("\r\n".getBytes(StandardCharsets.UTF_8));
    }

    /** The {@code data} of an images answer ({@code url} or {@code b64_json} per image), with {@code created}. */
    static LlmImageResponse parseImages(String provider, String model, String body) {
        try {
            @SuppressWarnings("unchecked")
            Map<String, Object> m = JSON.readValue(body, Map.class);
            List<LlmImageResponse.GeneratedImage> images = new ArrayList<>();
            if (m.get("data") instanceof List<?> data) {
                for (Object o : data) {
                    if (o instanceof Map<?, ?> d) {
                        images.add(new LlmImageResponse.GeneratedImage(
                                d.get("url") instanceof String u ? u : null,
                                d.get("b64_json") instanceof String b ? b : null,
                                d.get("revised_prompt") instanceof String p ? p : null));
                    }
                }
            }
            Instant created = m.get("created") instanceof Number n ? Instant.ofEpochSecond(n.longValue()) : null;
            var out = new LlmImageResponse(provider, model, images, created);
            out.setWireBody(m);
            return out;
        } catch (IOException e) {
            throw new LlmProviderException(provider, "image answer is not JSON", e);
        }
    }

    private static byte[] multipart(String boundary, LlmTranscriptionRequest r, String model, String fmt,
            boolean transcribe) throws IOException {
        var out = new java.io.ByteArrayOutputStream();
        String crlf = "\r\n";
        field(out, boundary, "model", model);
        field(out, boundary, "response_format", fmt);
        if (transcribe && r.getLanguage() != null && !r.getLanguage().isBlank()) {
            field(out, boundary, "language", r.getLanguage());
        }
        if (r.getPrompt() != null) {
            field(out, boundary, "prompt", r.getPrompt());
        }
        if (r.getTemperature() != null) {
            field(out, boundary, "temperature", String.valueOf(r.getTemperature()));
        }
        if (transcribe && r.getTimestampGranularities() != null) {
            for (String g : r.getTimestampGranularities()) {
                field(out, boundary, "timestamp_granularities[]", g);
            }
        }
        if (transcribe && r.getExtraFields() != null) {
            r.getExtraFields().forEach((k, vs) -> vs.forEach(v -> field(out, boundary, k, v)));
        }
        String name = r.getAudioResource().getFilename() != null ? r.getAudioResource().getFilename() : "audio";
        out.write(("--" + boundary + crlf + "Content-Disposition: form-data; name=\"file\"; filename=\"" + name + "\""
                + crlf + "Content-Type: application/octet-stream" + crlf + crlf).getBytes(StandardCharsets.UTF_8));
        out.write(r.getAudioResource().getContentAsByteArray());
        out.write((crlf + "--" + boundary + "--" + crlf).getBytes(StandardCharsets.UTF_8));
        return out.toByteArray();
    }

    private static void field(java.io.ByteArrayOutputStream out, String boundary, String name, String value) {
        String part = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + name + "\"\r\n\r\n" + value + "\r\n";
        out.writeBytes(part.getBytes(StandardCharsets.UTF_8));
    }

    /** {@code json} and {@code verbose_json} answer an object; {@code text}, {@code srt} and {@code vtt} a plain body. */
    static LlmTranscriptionResponse parse(String model, String fmt, String body) {
        return parse(PROVIDER, model, fmt, body, "english");
    }

    /** {@code language}: the fixed output language (translations), or null to read it from the answer. */
    static LlmTranscriptionResponse parse(String provider, String model, String fmt, String body, String language) {
        if (!fmt.equals("json") && !fmt.equals("verbose_json") && !fmt.equals("diarized_json")) {
            return new LlmTranscriptionResponse(provider, model, body, language, null, null);
        }
        try {
            Map<?, ?> m = JSON.readValue(body, Map.class);
            Object text = m.get("text");
            Object duration = m.get("duration");
            List<LlmTranscriptionResponse.Word> words = new ArrayList<>();
            if (m.get("words") instanceof List<?> ws) {
                for (Object o : ws) {
                    if (o instanceof Map<?, ?> w) {
                        words.add(LlmTranscriptionResponse.Word.builder()
                                .word(w.get("word") == null ? "" : w.get("word").toString())
                                .start(doubleOf(w.get("start")))
                                .end(doubleOf(w.get("end")))
                                .build());
                    }
                }
            }
            List<LlmTranscriptionResponse.Segment> segments = new ArrayList<>();
            if (m.get("segments") instanceof List<?> ss) {
                for (Object o : ss) {
                    if (o instanceof Map<?, ?> s) {
                        segments.add(LlmTranscriptionResponse.Segment.builder()
                                .id(intOf(s.get("id")))
                                .start(doubleOf(s.get("start")))
                                .end(doubleOf(s.get("end")))
                                .text(s.get("text") == null ? "" : s.get("text").toString())
                                .speaker(s.get("speaker") == null ? null : s.get("speaker").toString())
                                .build());
                    }
                }
            }
            String lang = language != null ? language : m.get("language") instanceof String l ? l : null;
            return new LlmTranscriptionResponse(provider, model, text == null ? "" : text.toString(), lang,
                    duration instanceof Number n ? n.doubleValue() : null, segments.isEmpty() ? null : segments,
                    tokenUsage(m.get("usage")), words.isEmpty() ? null : words);
        } catch (IOException e) {
            throw new LlmProviderException(provider, "audio answer is not JSON", e);
        }
    }

    /** {@code usage} of type {@code tokens} (gpt-4o-transcribe), as {@link TranscriptionUsage} reads the SDK object. */
    private static LlmTranscriptionResponse.TokenUsage tokenUsage(Object u) {
        if (!(u instanceof Map<?, ?> m) || !"tokens".equals(m.get("type"))) {
            return null;
        }
        long audio = 0;
        long text = 0;
        if (m.get("input_token_details") instanceof Map<?, ?> d) {
            audio = d.get("audio_tokens") instanceof Number n ? n.longValue() : 0;
            text = d.get("text_tokens") instanceof Number n ? n.longValue() : 0;
        }
        if (audio == 0 && text == 0 && m.get("input_tokens") instanceof Number n) {
            text = n.longValue();
        }
        return new LlmTranscriptionResponse.TokenUsage(audio, text,
                m.get("output_tokens") instanceof Number n ? n.longValue() : 0);
    }

    private static int intOf(Object o) {
        return o instanceof Number n ? n.intValue() : 0;
    }

    private static double doubleOf(Object o) {
        return o instanceof Number n ? n.doubleValue() : 0.0;
    }

    /** Same classification as the wire client: 429 rate limit (with Retry-After), 401/403 auth, others by status. */
    static LlmException httpError(int status, List<String> retryAfter, String body) {
        String msg = body == null || body.isBlank() ? "empty body" : body;
        try {
            Object err = JSON.readValue(msg, Map.class).get("error");
            if (err instanceof Map<?, ?> em && em.get("message") instanceof String s) {
                msg = s;
            }
        } catch (IOException ignored) {
            // not JSON: keep the raw body
        }
        String full = "[" + PROVIDER + "] HTTP " + status + ": " + msg;
        Duration wait = retryAfter == null || retryAfter.isEmpty() ? null : seconds(retryAfter.get(0));
        if (status == 429) {
            return new LlmRateLimitException(full, wait, null);
        }
        if (status == 401 || status == 403) {
            return new LlmAuthException(full);
        }
        return new LlmProviderException(PROVIDER, "HTTP " + status + ": " + msg, status,
                LlmFailureKind.fromStatus(status), wait, null);
    }

    private static Duration seconds(String v) {
        try {
            return Duration.ofSeconds(Long.parseLong(v.trim()));
        } catch (NumberFormatException e) {
            return null;
        }
    }
}
