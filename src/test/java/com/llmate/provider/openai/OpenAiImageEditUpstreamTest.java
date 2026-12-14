package com.llmate.provider.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmImageEditRequest;
import com.llmate.model.LlmImageResponse;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.junit.jupiter.api.Test;

/**
 * Image edits sent by the {@code openai} adapter and by an {@code azure-openai} deployment: the fake upstream receives the
 * multipart body (images as {@code image[]}, the mask, the options) at the right path with the right credentials.
 */
class OpenAiImageEditUpstreamTest {

    private static final String ANSWER = "{\"created\":1765800000,\"data\":[{\"b64_json\":\"aGk=\"},{\"b64_json\":\"Ynll\"}],"
            + "\"usage\":{\"input_tokens\":12}}";

    private static LlmImageEditRequest request() {
        return LlmImageEditRequest.builder()
                .model("gpt-image-1")
                .prompt("make it blue")
                .images(List.of(
                        new LlmImageEditRequest.ImageUpload("a.png", "image/png", new byte[] {1, 2}),
                        new LlmImageEditRequest.ImageUpload("b.png", "image/png", new byte[] {3, 4})))
                .mask(new LlmImageEditRequest.ImageUpload("m.png", "image/png", new byte[] {5}))
                .n(2)
                .size("1024x1024")
                .options(Map.of("user", "u-1"))
                .build();
    }

    @Test
    void openAiEditIsMultipartOnV1ImagesEdits() throws Exception {
        Map<String, String> seen = new ConcurrentHashMap<>();
        HttpServer srv = upstream(seen);
        try {
            var t = new OpenAiAudioTranslator("http://127.0.0.1:" + srv.getAddress().getPort(), "sk-test", Duration.ofSeconds(5),
                    "openai");
            LlmImageResponse r = t.edit(request());

            assertThat(seen.get("path")).isEqualTo("/v1/images/edits");
            assertThat(seen.get("auth")).isEqualTo("Bearer sk-test");
            String body = seen.get("body");
            assertThat(body).contains("name=\"model\"\r\n\r\ngpt-image-1")
                    .contains("name=\"prompt\"\r\n\r\nmake it blue")
                    .contains("name=\"n\"\r\n\r\n2")
                    .contains("name=\"size\"\r\n\r\n1024x1024")
                    .contains("name=\"user\"\r\n\r\nu-1")
                    .contains("name=\"image[]\"; filename=\"a.png\"")
                    .contains("name=\"image[]\"; filename=\"b.png\"")
                    .contains("name=\"mask\"; filename=\"m.png\"")
                    .endsWith("--\r\n");
            assertThat(body).doesNotContain("name=\"quality\"");

            assertThat(r.getImages()).hasSize(2);
            assertThat(r.getImages().get(0).getB64Json()).isEqualTo("aGk=");
            assertThat(r.getCreatedAt().getEpochSecond()).isEqualTo(1765800000L);
            assertThat(r.getWireBody()).containsKey("usage");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void singleImageIsSentAsImageAndAzureUsesTheDeploymentPath() throws Exception {
        Map<String, String> seen = new ConcurrentHashMap<>();
        HttpServer srv = upstream(seen);
        try {
            var single = request().toBuilder().images(List.of(request().getImages().get(0))).mask(null).build();
            var t = OpenAiAudioTranslator.azure("http://127.0.0.1:" + srv.getAddress().getPort(), "az-key", Duration.ofSeconds(5),
                    "azure", "img-dep", "2025-04-01-preview", null);
            t.edit(single);

            assertThat(seen.get("path")).isEqualTo("/openai/deployments/img-dep/images/edits");
            assertThat(seen.get("query")).isEqualTo("api-version=2025-04-01-preview");
            assertThat(seen.get("apiKeyHeader")).isEqualTo("az-key");
            assertThat(seen.get("body")).contains("name=\"image\"; filename=\"a.png\"")
                    .doesNotContain("image[]").doesNotContain("name=\"mask\"");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void variationIsMultipartOnImagesVariationsWithoutPromptOrMask() throws Exception {
        Map<String, String> seen = new ConcurrentHashMap<>();
        HttpServer srv = upstream(seen);
        try {
            var one = request().toBuilder().images(List.of(request().getImages().get(0))).mask(null).prompt(null).build();
            var t = new OpenAiAudioTranslator("http://127.0.0.1:" + srv.getAddress().getPort(), "sk-test", Duration.ofSeconds(5),
                    "openai");
            LlmImageResponse r = t.vary(one);

            assertThat(seen.get("path")).isEqualTo("/v1/images/variations");
            assertThat(seen.get("auth")).isEqualTo("Bearer sk-test");
            assertThat(seen.get("body")).contains("name=\"model\"\r\n\r\ngpt-image-1")
                    .contains("name=\"n\"\r\n\r\n2")
                    .contains("name=\"size\"\r\n\r\n1024x1024")
                    .contains("name=\"user\"\r\n\r\nu-1")
                    .contains("name=\"image\"; filename=\"a.png\"")
                    .doesNotContain("name=\"prompt\"").doesNotContain("image[]").doesNotContain("name=\"mask\"");
            assertThat(r.getImages()).hasSize(2);
            assertThat(r.getWireBody()).containsKey("usage");

            // Azure: the deployment path, with the api-version and the api-key header
            var az = OpenAiAudioTranslator.azure("http://127.0.0.1:" + srv.getAddress().getPort(), "az-key", Duration.ofSeconds(5),
                    "azure", "img-dep", "2025-04-01-preview", null);
            az.vary(one);
            assertThat(seen.get("path")).isEqualTo("/openai/deployments/img-dep/images/variations");
            assertThat(seen.get("query")).isEqualTo("api-version=2025-04-01-preview");
            assertThat(seen.get("apiKeyHeader")).isEqualTo("az-key");
        } finally {
            srv.stop(0);
        }
    }

    private static void put(Map<String, String> seen, String k, String v) {
        if (v != null) {
            seen.put(k, v);
        }
    }

    private static HttpServer upstream(Map<String, String> seen) throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            seen.put("path", ex.getRequestURI().getPath());
            seen.put("query", ex.getRequestURI().getRawQuery() == null ? "" : ex.getRequestURI().getRawQuery());
            put(seen, "auth", ex.getRequestHeaders().getFirst("Authorization"));
            put(seen, "apiKeyHeader", ex.getRequestHeaders().getFirst("api-key"));
            seen.put("body", new String(ex.getRequestBody().readAllBytes(), StandardCharsets.ISO_8859_1));
            byte[] b = ANSWER.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, b.length);
            ex.getResponseBody().write(b);
            ex.close();
        });
        srv.start();
        return srv;
    }
}
