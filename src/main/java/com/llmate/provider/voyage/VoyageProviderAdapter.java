package com.llmate.provider.voyage;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmCapability;
import com.llmate.model.LlmEmbeddingRequest;
import com.llmate.model.LlmEmbeddingResponse;
import com.llmate.model.LlmUsage;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.provider.ProviderErrorClassifier;
import com.llmate.routing.Deployment;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.springframework.stereotype.Component;

/**
 * Voyage AI embeddings ({@code voyage-3-large}, {@code voyage-code-3}, ...) on {@code POST {base-url}/embeddings}, only
 * as a {@code llmate.model-list} deployment of {@code provider: voyage}. OpenAI's {@code dimensions} goes as Voyage's
 * {@code output_dimension}; {@code input_type} ({@code query} / {@code document}) and {@code truncation} are read from the
 * caller's request body when present.
 */
public class VoyageProviderAdapter implements LlmProviderAdapter {

    static final String DEFAULT_BASE_URL = "https://api.voyageai.com/v1";

    private static final ObjectMapper JSON = new ObjectMapper();

    private final String id;
    private final String baseUrl;
    private final String apiKey;
    private final String deploymentModel;
    private final Duration timeout;
    private final HttpClient http;

    public VoyageProviderAdapter(Deployment d, Duration httpTimeout) {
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
        return "Voyage AI";
    }

    @Override
    public Set<LlmCapability> capabilities() {
        return Set.of(LlmCapability.EMBEDDINGS);
    }

    @Override
    public com.llmate.model.LlmChatResponse chat(com.llmate.model.LlmChatRequest request) {
        throw new UnsupportedOperationException("Voyage AI serves embeddings only");
    }

    @Override
    public LlmEmbeddingResponse embed(LlmEmbeddingRequest request) {
        try {
            String model = request.getModel() != null ? request.getModel() : deploymentModel;
            Map<String, Object> body = new LinkedHashMap<>();
            body.put("model", model);
            body.put("input", request.getInputs());
            if (request.getDimensions() != null) {
                body.put("output_dimension", request.getDimensions());
            }
            Map<String, Object> caller = request.getWireBody();
            if (caller != null) {
                for (String k : List.of("input_type", "truncation")) {
                    if (caller.get(k) != null) {
                        body.put(k, caller.get(k));
                    }
                }
            }
            HttpRequest.Builder rb = HttpRequest.newBuilder(URI.create(baseUrl + "/embeddings"))
                    .header("Content-Type", "application/json").header("Authorization", "Bearer " + apiKey)
                    .POST(HttpRequest.BodyPublishers.ofString(JSON.writeValueAsString(body)));
            if (timeout != null) {
                rb.timeout(timeout);
            }
            HttpResponse<String> resp = http.send(rb.build(), HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() >= 400) {
                throw new org.springframework.web.client.HttpClientErrorException(
                        org.springframework.http.HttpStatusCode.valueOf(resp.statusCode()), resp.body());
            }
            JsonNode root = JSON.readTree(resp.body());
            List<float[]> vectors = new ArrayList<>();
            for (JsonNode d : root.path("data")) {
                JsonNode e = d.path("embedding");
                float[] v = new float[e.size()];
                for (int i = 0; i < v.length; i++) {
                    v[i] = (float) e.get(i).asDouble();
                }
                vectors.add(v);
            }
            return new LlmEmbeddingResponse(providerId(), model, vectors, LlmUsage.of(root.path("usage").path("total_tokens").asInt(0), 0));
        } catch (Exception ex) {
            throw ProviderErrorClassifier.classify(providerId(), ex);
        }
    }

    /** Factory for provider type {@code voyage}. */
    @Component
    public static class Factory implements com.llmate.provider.ProviderClientFactory {
        @Override
        public String providerType() {
            return "voyage";
        }

        @Override
        public LlmProviderAdapter create(Deployment deployment) {
            return new VoyageProviderAdapter(deployment, null);
        }

        @Override
        public LlmProviderAdapter create(Deployment deployment, Duration httpTimeout) {
            return new VoyageProviderAdapter(deployment, httpTimeout);
        }
    }
}
