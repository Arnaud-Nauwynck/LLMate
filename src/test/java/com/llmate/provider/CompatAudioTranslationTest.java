package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.config.LlmateProperties;
import com.llmate.model.LlmCapability;
import com.llmate.model.LlmTranscriptionRequest;
import com.llmate.provider.openaicompat.GenericOpenAiCompatibleAdapter;
import com.llmate.routing.Deployment;
import com.llmate.routing.DeploymentRegistry;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.ByteArrayResource;

/** {@code azure-openai} and {@code openai-compatible} deployments translate audio over their own endpoint. */
class CompatAudioTranslationTest {

    private static final ByteArrayResource AUDIO = new ByteArrayResource(new byte[] {1, 2, 3}) {
        @Override
        public String getFilename() {
            return "a.mp3";
        }
    };

    /** Captures the one request the fake upstream gets: target, auth headers and multipart body. */
    private static final class Upstream implements AutoCloseable {
        final HttpServer srv;
        final AtomicReference<String> target = new AtomicReference<>();
        final AtomicReference<String> apiKey = new AtomicReference<>();
        final AtomicReference<String> auth = new AtomicReference<>();
        final AtomicReference<String> body = new AtomicReference<>();

        Upstream() throws Exception {
            srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
            srv.createContext("/", ex -> {
                target.set(ex.getRequestURI().getRawPath() + (ex.getRequestURI().getRawQuery() == null ? ""
                        : "?" + ex.getRequestURI().getRawQuery()));
                apiKey.set(ex.getRequestHeaders().getFirst("api-key"));
                auth.set(ex.getRequestHeaders().getFirst("Authorization"));
                body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
                byte[] b = "{\"text\":\"hello\"}".getBytes(StandardCharsets.UTF_8);
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, b.length);
                ex.getResponseBody().write(b);
                ex.close();
            });
            srv.start();
        }

        String base() {
            return "http://127.0.0.1:" + srv.getAddress().getPort();
        }

        @Override
        public void close() {
            srv.stop(0);
        }
    }

    private static Deployment deployment(String provider, String id, String model, String baseUrl, String key,
            String apiVersion) {
        var props = new LlmateProperties();
        var e = new LlmateProperties.ModelEntry();
        e.setName(id);
        e.setProvider(provider);
        e.setModel(model);
        e.setBaseUrl(baseUrl);
        e.setApiKey(key);
        e.setApiVersion(apiVersion);
        props.setModelList(new java.util.ArrayList<>(List.of(e)));
        var providers = new ProviderRegistry(List.of());
        return new DeploymentRegistry(props, providers, List.of(new GenericOpenAiCompatibleAdapter.AzureFactory(),
                new GenericOpenAiCompatibleAdapter.Factory()), () -> 0.5).deployments(id).get(0);
    }

    @Test
    void azureDeploymentTranslatesOnItsAzureLayoutWithApiKey() throws Exception {
        try (Upstream up = new Upstream()) {
            Deployment d = deployment("azure-openai", "az", "my-gpt", up.base(), "azure-key", "2024-10-21");
            var adapter = new GenericOpenAiCompatibleAdapter.AzureFactory().create(d);

            assertThat(adapter.capabilities()).contains(LlmCapability.AUDIO_TRANSCRIPTION);
            var out = adapter.translate(new LlmTranscriptionRequest(null, "my-gpt", AUDIO, null, null, "json", null));

            assertThat(out.getText()).isEqualTo("hello");
            assertThat(up.target.get()).isEqualTo("/openai/deployments/my-gpt/audio/translations?api-version=2024-10-21");
            assertThat(up.apiKey.get()).isEqualTo("azure-key");
            assertThat(up.auth.get()).isNull();
            assertThat(up.body.get()).doesNotContain("name=\"language\"");
        }
    }

    @Test
    void openAiCompatibleDeploymentTranslatesOnV1WithBearer() throws Exception {
        try (Upstream up = new Upstream()) {
            Deployment d = deployment("openai-compatible", "oc", "whisper-1", up.base() + "/v1", "dep-key", null);
            var adapter = new GenericOpenAiCompatibleAdapter.Factory().create(d);

            assertThat(adapter.capabilities()).contains(LlmCapability.AUDIO_TRANSCRIPTION);
            var out = adapter.translate(new LlmTranscriptionRequest(null, "whisper-1", AUDIO, null, null, "json", null));

            assertThat(out.getText()).isEqualTo("hello");
            assertThat(up.target.get()).isEqualTo("/v1/audio/translations");
            assertThat(up.auth.get()).isEqualTo("Bearer dep-key");
            assertThat(up.body.get()).contains("name=\"model\"\r\n\r\nwhisper-1");
        }
    }
}
