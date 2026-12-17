package com.llmate.provider.assemblyai;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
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
 * AssemblyAI speech-to-text, only as a {@code llmate.model-list} deployment of {@code provider: assemblyai}: the audio is
 * uploaded on {@code POST {base-url}/v2/upload}, a job is submitted on {@code POST /v2/transcript} and polled on
 * {@code GET /v2/transcript/{id}} until it is {@code completed} or {@code error}. The model is an AssemblyAI
 * {@code speech_model} (the deployment's, or the request's unless it is {@code whisper-1}). {@code language} becomes
 * {@code language_code}, without it the language is detected; the OpenAI {@code prompt} and {@code temperature} have
 * no counterpart and are ignored. A {@code diarized_json} answer asks for {@code speaker_labels} and its utterances
 * become segments with their speaker ({@code A}, {@code B}...); otherwise the sentences of the transcript become the
 * segments. Times are converted from milliseconds to seconds. AssemblyAI does not translate.
 */
public class AssemblyAiProviderAdapter implements LlmProviderAdapter {

    static final String DEFAULT_BASE_URL = "https://api.assemblyai.com";
    /** Longest wait for a transcript job before giving up. */
    static final Duration MAX_WAIT = Duration.ofMinutes(15);
    private static final ObjectMapper JSON = new ObjectMapper();

    private final String id;
    private final String baseUrl;
    private final String apiKey;
    private final String deploymentModel;
    private final Duration timeout;
    private final Duration pollInterval;
    private final HttpClient http;

    public AssemblyAiProviderAdapter(Deployment d, Duration httpTimeout) {
        this(d, httpTimeout, Duration.ofSeconds(1));
    }

    AssemblyAiProviderAdapter(Deployment d, Duration httpTimeout, Duration pollInterval) {
        this.id = d.id();
        String b = d.baseUrl() == null || d.baseUrl().isBlank() ? DEFAULT_BASE_URL : d.baseUrl();
        this.baseUrl = b.endsWith("/") ? b.substring(0, b.length() - 1) : b;
        this.apiKey = d.apiKey();
        this.deploymentModel = d.model();
        this.timeout = httpTimeout;
        this.pollInterval = pollInterval;
        this.http = HttpClient.newBuilder().connectTimeout(httpTimeout != null ? httpTimeout : Duration.ofSeconds(10)).build();
    }

    @Override
    public String providerId() {
        return id;
    }

    @Override
    public String displayName() {
        return "AssemblyAI";
    }

    @Override
    public Set<LlmCapability> capabilities() {
        return Set.of(LlmCapability.AUDIO_TRANSCRIPTION);
    }

    @Override
    public com.llmate.model.LlmChatResponse chat(com.llmate.model.LlmChatRequest request) {
        throw new UnsupportedOperationException("AssemblyAI serves audio transcription only");
    }

    @Override
    public LlmTranscriptionResponse transcribe(LlmTranscriptionRequest request) {
        String model = request.getModel() != null && !"whisper-1".equals(request.getModel()) ? request.getModel()
                : deploymentModel;
        boolean diarize = "diarized_json".equals(request.getResponseFormat());
        try {
            byte[] audio = request.getAudioResource().getContentAsByteArray();
            JsonNode upload = send(base("/v2/upload").header("Content-Type", "application/octet-stream")
                    .POST(HttpRequest.BodyPublishers.ofByteArray(audio)));
            String audioUrl = upload.path("upload_url").asText(null);
            if (audioUrl == null) {
                throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST, "AssemblyAI returned no upload_url");
            }
            ObjectNode job = JSON.createObjectNode().put("audio_url", audioUrl);
            if (model != null && !model.isBlank()) {
                job.put("speech_model", model);
            }
            if (request.getLanguage() != null && !request.getLanguage().isBlank()) {
                job.put("language_code", request.getLanguage());
            } else {
                job.put("language_detection", true);
            }
            if (diarize) {
                job.put("speaker_labels", true);
            }
            JsonNode submitted = send(base("/v2/transcript").header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(JSON.writeValueAsString(job))));
            String jobId = submitted.path("id").asText(null);
            if (jobId == null) {
                throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST, "AssemblyAI returned no transcript id");
            }
            JsonNode done = poll(jobId, submitted);
            JsonNode sentences = diarize ? null
                    : send(base("/v2/transcript/" + enc(jobId) + "/sentences").GET()).path("sentences");
            return parse(done, sentences, model, diarize, request.getTimestampGranularities());
        } catch (LlmException ex) {
            throw ex;
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            throw ProviderErrorClassifier.classify(providerId(), ex);
        } catch (Exception ex) {
            throw ProviderErrorClassifier.classify(providerId(), ex);
        }
    }

    private JsonNode poll(String jobId, JsonNode current) throws Exception {
        long deadline = System.nanoTime() + MAX_WAIT.toNanos();
        JsonNode t = current;
        while (true) {
            String status = t.path("status").asText("");
            if ("completed".equals(status)) {
                return t;
            }
            if ("error".equals(status)) {
                throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST,
                        "AssemblyAI transcription failed: " + t.path("error").asText("unknown error"));
            }
            if (System.nanoTime() > deadline) {
                throw new LlmException(LlmErrorCode.LLM_TIMEOUT,
                        "AssemblyAI transcript " + jobId + " not completed after " + MAX_WAIT.toMinutes() + " minutes");
            }
            Thread.sleep(pollInterval.toMillis());
            t = send(base("/v2/transcript/" + enc(jobId)).GET());
        }
    }

    @Override
    public LlmTranscriptionResponse translate(LlmTranscriptionRequest request) {
        throw new UnsupportedOperationException("AssemblyAI does not translate audio; use a transcription deployment");
    }

    LlmTranscriptionResponse parse(JsonNode t, JsonNode sentences, String model, boolean diarize, List<String> granularities) {
        List<LlmTranscriptionResponse.Segment> segments = new ArrayList<>();
        int i = 0;
        JsonNode parts = diarize ? t.path("utterances") : sentences;
        if (parts != null) {
            for (JsonNode u : parts) {
                String speaker = diarize && u.hasNonNull("speaker") ? u.path("speaker").asText() : null;
                segments.add(new LlmTranscriptionResponse.Segment(i++, secs(u.path("start")), secs(u.path("end")),
                        u.path("text").asText(), speaker));
            }
        }
        List<LlmTranscriptionResponse.Word> words = null;
        if (granularities != null && granularities.contains("word")) {
            words = new ArrayList<>();
            for (JsonNode w : t.path("words")) {
                words.add(new LlmTranscriptionResponse.Word(w.path("text").asText(), secs(w.path("start")), secs(w.path("end"))));
            }
        }
        String language = t.path("language_code").asText(null);
        Double duration = t.hasNonNull("audio_duration") ? t.path("audio_duration").asDouble() : null;
        String usedModel = t.path("speech_model").asText(model);
        return new LlmTranscriptionResponse(providerId(), usedModel, t.path("text").asText(""), language, duration,
                segments, null, words);
    }

    private static double secs(JsonNode ms) {
        return ms.asDouble() / 1000.0;
    }

    private HttpRequest.Builder base(String path) {
        HttpRequest.Builder rb = HttpRequest.newBuilder(URI.create(baseUrl + path)).header("Accept", "application/json")
                .header("Authorization", apiKey == null ? "" : apiKey);
        if (timeout != null) {
            rb.timeout(timeout);
        }
        return rb;
    }

    private JsonNode send(HttpRequest.Builder rb) throws Exception {
        HttpResponse<String> resp = http.send(rb.build(), HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() >= 400) {
            throw new org.springframework.web.client.HttpClientErrorException(
                    org.springframework.http.HttpStatusCode.valueOf(resp.statusCode()), resp.body());
        }
        return JSON.readTree(resp.body());
    }

    private static String enc(String s) {
        return URLEncoder.encode(s, StandardCharsets.UTF_8);
    }

    /** Factory for provider type {@code assemblyai}. */
    @Component
    public static class Factory implements com.llmate.provider.ProviderClientFactory {
        @Override
        public String providerType() {
            return "assemblyai";
        }

        @Override
        public LlmProviderAdapter create(Deployment deployment) {
            return new AssemblyAiProviderAdapter(deployment, null);
        }

        @Override
        public LlmProviderAdapter create(Deployment deployment, Duration httpTimeout) {
            return new AssemblyAiProviderAdapter(deployment, httpTimeout);
        }
    }
}
