package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmCapability;
import com.llmate.model.LlmEmbeddingRequest;
import com.llmate.provider.cohere.CohereProviderAdapter;
import com.llmate.provider.googlegenai.GoogleGenAiProviderAdapter;
import com.llmate.provider.huggingface.HuggingFaceProviderAdapter;
import com.llmate.provider.mistral.MistralProviderAdapter;
import com.llmate.provider.voyage.VoyageProviderAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** Embeddings of the Mistral, Cohere, Google GenAI and Hugging Face adapters. */
class NativeEmbeddingsWireTest {

    private static HttpServer server(AtomicReference<String> path, AtomicReference<String> body) throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            path.set(ex.getRequestURI().getPath());
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = ("{\"object\":\"list\",\"model\":\"m\",\"data\":[{\"object\":\"embedding\",\"index\":0,\"embedding\":[0.5,1.5]},"
                    + "{\"object\":\"embedding\",\"index\":1,\"embedding\":[2.5,3.5]}],\"usage\":{\"prompt_tokens\":7,\"total_tokens\":7}}")
                    .getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        return srv;
    }

    @Test
    void mistralPostsEmbeddingsWithOutputDimension() throws Exception {
        AtomicReference<String> path = new AtomicReference<>();
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = server(path, body);
        try {
            var adapter = new MistralProviderAdapter(Deployment.builder("d1", "g", "mistral", "mistral-embed")
                    .apiKey("k").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort()).build());
            assertThat(adapter.supports(LlmCapability.EMBEDDINGS)).isTrue();
            var r = adapter.embed(new LlmEmbeddingRequest("mistral", "mistral-embed", List.of("a", "b"), null, null, 256, null));
            assertThat(path.get()).isEqualTo("/v1/embeddings");
            assertThat(body.get()).contains("\"model\":\"mistral-embed\"").contains("\"output_dimension\":256");
            assertThat(r.getEmbeddings()).hasSize(2);
            assertThat(r.getEmbeddings().get(1)).containsExactly(2.5f, 3.5f);
            assertThat(r.getUsage().getPromptTokens()).isEqualTo(7);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void cohereGoogleAndHuggingFaceEmbedOnTheirOpenAiCompatibleEndpoint() throws Exception {
        AtomicReference<String> path = new AtomicReference<>();
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = server(path, body);
        String base = "http://127.0.0.1:" + srv.getAddress().getPort();
        try {
            for (OpenAiCompat c : List.of(
                    new OpenAiCompat(new CohereProviderAdapter("k", base), "embed-v4.0"),
                    new OpenAiCompat(new GoogleGenAiProviderAdapter("k", base), "text-embedding-004"),
                    new OpenAiCompat(new HuggingFaceProviderAdapter("k", base), "BAAI/bge-small-en-v1.5"))) {
                assertThat(c.adapter().supports(LlmCapability.EMBEDDINGS)).isTrue();
                var r = c.adapter().embed(new LlmEmbeddingRequest(c.adapter().providerId(), c.model(), List.of("a", "b"), null,
                        null, 128, null));
                assertThat(path.get()).isEqualTo("/embeddings");
                assertThat(body.get()).contains("\"model\":\"" + c.model() + "\"").contains("\"dimensions\":128");
                assertThat(r.getEmbeddings()).hasSize(2);
            }
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void voyagePostsEmbeddingsWithOutputDimensionAndInputType() throws Exception {
        AtomicReference<String> path = new AtomicReference<>();
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = server(path, body);
        try {
            var adapter = new VoyageProviderAdapter(Deployment.builder("d1", "g", "voyage", "voyage-3-large")
                    .apiKey("k").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/v1").build(), null);
            assertThat(adapter.supports(LlmCapability.EMBEDDINGS)).isTrue();
            var req = new LlmEmbeddingRequest("d1", "voyage-3-large", List.of("a", "b"), null, null, 512, null,
                    java.util.Map.of("input_type", "query", "model", "x"));
            var r = adapter.embed(req);
            assertThat(path.get()).isEqualTo("/v1/embeddings");
            assertThat(body.get()).contains("\"model\":\"voyage-3-large\"").contains("\"output_dimension\":512")
                    .contains("\"input_type\":\"query\"");
            assertThat(r.getEmbeddings().get(1)).containsExactly(2.5f, 3.5f);
            assertThat(r.getUsage().getPromptTokens()).isEqualTo(7);
        } finally {
            srv.stop(0);
        }
    }

    private record OpenAiCompat(LlmProviderAdapter adapter, String model) { }
}
