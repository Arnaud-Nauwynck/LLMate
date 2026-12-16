package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmCapability;
import com.llmate.model.LlmImageRequest;
import com.llmate.provider.googlegenai.GoogleGenAiProviderAdapter;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** Google GenAI image generation: Imagen {@code :predict} and Gemini {@code :generateContent}. */
class GoogleImageWireTest {

    private static HttpServer server(AtomicReference<String> path, AtomicReference<String> body, AtomicReference<String> key, String answer)
            throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            path.set(ex.getRequestURI().getPath());
            key.set(ex.getRequestHeaders().getFirst("x-goog-api-key"));
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = answer.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        return srv;
    }

    @Test
    void imagenIsPredictedWithSampleCountAndAspectRatio() throws Exception {
        var path = new AtomicReference<String>();
        var body = new AtomicReference<String>();
        var key = new AtomicReference<String>();
        HttpServer srv = server(path, body, key,
                "{\"predictions\":[{\"bytesBase64Encoded\":\"QUJD\"},{\"bytesBase64Encoded\":\"REVG\"}]}");
        try {
            var a = new GoogleGenAiProviderAdapter("k", "http://127.0.0.1:" + srv.getAddress().getPort() + "/v1beta/openai");
            assertThat(a.supports(LlmCapability.IMAGE_GENERATION)).isTrue();
            var r = a.generateImage(new LlmImageRequest(null, "a cat", "imagen-4.0-generate-001", 2, "1792x1024", null, null, Map.of()));
            assertThat(path.get()).isEqualTo("/v1beta/models/imagen-4.0-generate-001:predict");
            assertThat(key.get()).isEqualTo("k");
            assertThat(body.get()).contains("\"prompt\":\"a cat\"").contains("\"sampleCount\":2").contains("\"aspectRatio\":\"16:9\"");
            assertThat(r.getImages()).extracting(i -> i.getB64Json()).containsExactly("QUJD", "REVG");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void geminiImageModelUsesGenerateContentWithTheImageModality() throws Exception {
        var path = new AtomicReference<String>();
        var body = new AtomicReference<String>();
        var key = new AtomicReference<String>();
        HttpServer srv = server(path, body, key, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"},"
                + "{\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"QUJD\"}}]}}]}");
        try {
            var a = new GoogleGenAiProviderAdapter("k", "http://127.0.0.1:" + srv.getAddress().getPort() + "/v1beta/openai");
            var r = a.generateImage(new LlmImageRequest(null, "a dog", "gemini-2.5-flash-image", 1, null, null, null, Map.of()));
            assertThat(path.get()).isEqualTo("/v1beta/models/gemini-2.5-flash-image:generateContent");
            assertThat(body.get()).contains("\"IMAGE\"").contains("a dog");
            assertThat(r.getImages()).hasSize(1);
            assertThat(r.getImages().get(0).getB64Json()).isEqualTo("QUJD");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void sizesMapToTheClosestImagenRatio() {
        assertThat(java.util.List.of("1024x1024", "1024x1792", "1536x1024", "800x600", "auto"))
                .map(GoogleImageWireTest::ratio).containsExactly("1:1", "9:16", "4:3", "4:3", null);
    }

    private static String ratio(String size) {
        try {
            var m = GoogleGenAiProviderAdapter.class.getDeclaredMethod("aspectRatio", String.class);
            m.setAccessible(true);
            return (String) m.invoke(null, size);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }
}
