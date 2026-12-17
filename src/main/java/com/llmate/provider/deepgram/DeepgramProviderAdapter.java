package com.llmate.provider.deepgram;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.exception.LlmErrorCode;
import com.llmate.exception.LlmException;
import com.llmate.model.LlmCapability;
import com.llmate.model.LlmTranscriptionRequest;
import com.llmate.model.LlmTranscriptionResponse;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.provider.ProviderErrorClassifier;
import com.llmate.routing.Deployment;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import org.springframework.stereotype.Component;

/**
 * Deepgram speech-to-text on {@code POST {base-url}/v1/listen} (raw audio body, JSON answer), only as a
 * {@code llmate.model-list} deployment of {@code provider: deepgram}. The model is a Deepgram one ({@code nova-3} by
 * default). {@code language} is passed as is, without it the language is detected; the OpenAI {@code prompt} has no
 * counterpart and is ignored. Utterances become segments; word timestamps are returned when asked for, and a
 * {@code diarized_json} answer carries the speaker of each utterance ({@code speaker_N}). Deepgram does not translate.
 */
public class DeepgramProviderAdapter implements LlmProviderAdapter {

    static final String DEFAULT_BASE_URL = "https://api.deepgram.com";
    static final String DEFAULT_MODEL = "nova-3";
    private static final ObjectMapper JSON = new ObjectMapper();

    private final String id;
    private final String baseUrl;
    private final String apiKey;
    private final String deploymentModel;
    private final Duration timeout;
    private final HttpClient http;

    public DeepgramProviderAdapter(Deployment d, Duration httpTimeout) {
        this.id = d.id();
        String b = d.baseUrl() == null || d.baseUrl().isBlank() ? DEFAULT_BASE_URL : d.baseUrl();
        this.baseUrl = b.endsWith("/") ? b.substring(0, b.length() - 1) : b;
        this.apiKey = d.apiKey();
        this.deploymentModel = d.model();
        this.timeout = httpTimeout;
        this.http = HttpClient.newBuilder().connectTimeout(httpTimeout != null ? httpTimeout : Duration.ofSeconds(10)).build();
    }

    @Override
    public String providerId() {
        return id;
    }

    @Override
    public String displayName() {
        return "Deepgram";
    }

    @Override
    public Set<LlmCapability> capabilities() {
        return Set.of(LlmCapability.AUDIO_TRANSCRIPTION);
    }

    @Override
    public com.llmate.model.LlmChatResponse chat(com.llmate.model.LlmChatRequest request) {
        throw new UnsupportedOperationException("Deepgram serves audio transcription only");
    }

    @Override
    public LlmTranscriptionResponse transcribe(LlmTranscriptionRequest request) {
        String model = request.getModel() != null && !"whisper-1".equals(request.getModel()) ? request.getModel()
                : deploymentModel != null ? deploymentModel : DEFAULT_MODEL;
        boolean diarize = "diarized_json".equals(request.getResponseFormat());
        StringBuilder q = new StringBuilder("?utterances=true&punctuate=true&model=").append(enc(model));
        if (request.getLanguage() != null && !request.getLanguage().isBlank()) {
            q.append("&language=").append(enc(request.getLanguage()));
        } else {
            q.append("&detect_language=true");
        }
        if (diarize) {
            q.append("&diarize=true");
        }
        try {
            byte[] audio = request.getAudioResource().getContentAsByteArray();
            HttpRequest.Builder rb = HttpRequest.newBuilder(URI.create(baseUrl + "/v1/listen" + q))
                    .header("Content-Type", "application/octet-stream").header("Accept", "application/json")
                    .header("Authorization", "Token " + apiKey).POST(HttpRequest.BodyPublishers.ofByteArray(audio));
            if (timeout != null) {
                rb.timeout(timeout);
            }
            HttpResponse<String> resp = http.send(rb.build(), HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() >= 400) {
                throw new org.springframework.web.client.HttpClientErrorException(
                        org.springframework.http.HttpStatusCode.valueOf(resp.statusCode()), resp.body());
            }
            return parse(JSON.readTree(resp.body()), model, diarize, request.getTimestampGranularities());
        } catch (LlmException ex) {
            throw ex;
        } catch (Exception ex) {
            throw ProviderErrorClassifier.classify(providerId(), ex);
        }
    }

    @Override
    public LlmTranscriptionResponse translate(LlmTranscriptionRequest request) {
        throw new UnsupportedOperationException("Deepgram does not translate audio; use a transcription deployment");
    }

    LlmTranscriptionResponse parse(JsonNode root, String model, boolean diarize, List<String> granularities) {
        JsonNode channel = root.path("results").path("channels").path(0);
        JsonNode alt = channel.path("alternatives").path(0);
        if (!alt.has("transcript")) {
            throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST, "Deepgram returned no transcript");
        }
        List<LlmTranscriptionResponse.Segment> segments = new ArrayList<>();
        int i = 0;
        for (JsonNode u : root.path("results").path("utterances")) {
            String speaker = diarize && u.has("speaker") ? "speaker_" + u.path("speaker").asInt() : null;
            segments.add(new LlmTranscriptionResponse.Segment(i++, u.path("start").asDouble(), u.path("end").asDouble(),
                    u.path("transcript").asText(), speaker));
        }
        List<LlmTranscriptionResponse.Word> words = null;
        if (granularities != null && granularities.contains("word")) {
            words = new ArrayList<>();
            for (JsonNode w : alt.path("words")) {
                words.add(new LlmTranscriptionResponse.Word(w.path("punctuated_word").asText(w.path("word").asText()),
                        w.path("start").asDouble(), w.path("end").asDouble()));
            }
        }
        String language = channel.path("detected_language").asText(null);
        Double duration = root.path("metadata").has("duration") ? root.path("metadata").path("duration").asDouble() : null;
        return new LlmTranscriptionResponse(providerId(), model, alt.path("transcript").asText(), language, duration,
                segments, null, words);
    }

    private static String enc(String s) {
        return URLEncoder.encode(s, StandardCharsets.UTF_8);
    }

    /** Factory for provider type {@code deepgram}. */
    @Component
    public static class Factory implements com.llmate.provider.ProviderClientFactory {
        @Override
        public String providerType() {
            return "deepgram";
        }

        @Override
        public LlmProviderAdapter create(Deployment deployment) {
            return new DeepgramProviderAdapter(deployment, null);
        }

        @Override
        public LlmProviderAdapter create(Deployment deployment, Duration httpTimeout) {
            return new DeepgramProviderAdapter(deployment, httpTimeout);
        }
    }
}
