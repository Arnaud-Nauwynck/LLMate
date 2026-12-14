package com.llmate.provider.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmCapability;
import com.llmate.model.LlmImageRequest;
import com.llmate.model.LlmImageResponse;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import org.junit.jupiter.api.Test;

/**
 * Image generation on an {@code openai} model-list deployment (LLMate_work-wyi.1): the deployment has no Spring AI image
 * model, so the raw client posts to its own base URL with its own key, and the upstream usage is kept for token pricing.
 */
class OpenAiDeploymentImageGenerationTest {

    private static final String ANSWER = "{\"created\":1765800000,\"data\":[{\"b64_json\":\"aGk=\"}],"
            + "\"usage\":{\"input_tokens\":9,\"output_tokens\":4160,\"total_tokens\":4169}}";

    @Test
    void deploymentGeneratesImagesOnItsOwnBaseUrlWithUsage() throws Exception {
        Map<String, String> seen = new ConcurrentHashMap<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            seen.put("path", ex.getRequestURI().getPath());
            seen.put("auth", String.valueOf(ex.getRequestHeaders().getFirst("Authorization")));
            seen.put("body", new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = ANSWER.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            String base = "http://127.0.0.1:" + srv.getAddress().getPort() + "/v1";
            var adapter = new OpenAiProviderAdapter(new Deployment("img-1", "images", "openai", "gpt-image-1", "dep-key", base, 1));

            assertThat(adapter.supports(LlmCapability.IMAGE_GENERATION)).isTrue();

            LlmImageResponse r = adapter.generateImage(new LlmImageRequest("img-1", "a red fox", "gpt-image-1", 1,
                    "1024x1024", null, null, null, null));

            assertThat(seen.get("path")).isEqualTo("/v1/images/generations");
            assertThat(seen.get("auth")).isEqualTo("Bearer dep-key");
            assertThat(seen.get("body")).contains("\"model\":\"gpt-image-1\"").contains("\"prompt\":\"a red fox\"");
            assertThat(r.getImages()).hasSize(1);
            assertThat(r.getImages().get(0).getB64Json()).isEqualTo("aGk=");
            assertThat(r.getWireBody()).containsKey("usage");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void globalAdapterWithoutAnImageModelStillRefuses() {
        var global = new OpenAiProviderAdapter(null, null, Optional.empty(), Optional.empty(), Optional.empty(),
                Optional.empty(), "http://127.0.0.1:1", "k");

        assertThat(global.supports(LlmCapability.IMAGE_GENERATION)).isFalse();
        org.assertj.core.api.Assertions.assertThatThrownBy(() -> global.generateImage(
                new LlmImageRequest("openai", "a red fox", "dall-e-3", 1, null, null, null, null, null)))
                .isInstanceOf(UnsupportedOperationException.class);
    }
}
