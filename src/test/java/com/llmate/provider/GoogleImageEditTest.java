package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.exception.LlmErrorCode;
import com.llmate.exception.LlmException;
import com.llmate.model.LlmImageEditRequest;
import com.llmate.model.LlmImageEditRequest.ImageUpload;
import com.llmate.provider.googlegenai.GoogleGenAiProviderAdapter;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/** Google image edits go to a Gemini image model's generateContent with the images inline (LLMate_work-uef). */
class GoogleImageEditTest {

    @Test
    void sendsPromptImagesAndMaskInlineToGenerateContent() throws Exception {
        List<String> paths = new ArrayList<>();
        List<String> bodies = new ArrayList<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            paths.add(ex.getRequestURI().getPath());
            bodies.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = ("{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"},"
                    + "{\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"QUJD\"}}]}}]}").getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new GoogleGenAiProviderAdapter("k", "http://127.0.0.1:" + srv.getAddress().getPort() + "/v1beta/openai");
            var req = LlmImageEditRequest.builder().model("gemini-2.5-flash-image").prompt("add a hat").n(2)
                    .images(List.of(new ImageUpload("a.png", "image/png", new byte[] {1, 2, 3})))
                    .mask(new ImageUpload("m.png", "image/png", new byte[] {4, 5})).build();
            var r = adapter.editImage(req);
            assertThat(r.getImages()).hasSize(2);
            assertThat(r.getImages().get(0).getB64Json()).isEqualTo("QUJD");
            assertThat(paths.get(0)).isEqualTo("/v1beta/models/gemini-2.5-flash-image:generateContent");
            assertThat(bodies.get(0)).contains("add a hat").contains("mask").contains("AQID").contains("BAU=");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void refusesImagenModelsAndMissingImages() {
        var adapter = new GoogleGenAiProviderAdapter("k", "http://127.0.0.1:1");
        var img = new ImageUpload("a.png", "image/png", new byte[] {1});
        var imagen = LlmImageEditRequest.builder().model("imagen-4.0-generate-001").prompt("x").images(List.of(img)).build();
        assertThatThrownBy(() -> adapter.editImage(imagen)).isInstanceOfSatisfying(LlmException.class,
                e -> assertThat(e.getErrorCode()).isEqualTo(LlmErrorCode.LLM_BAD_REQUEST));
        var none = LlmImageEditRequest.builder().model("gemini-2.5-flash-image").prompt("x").build();
        assertThatThrownBy(() -> adapter.editImage(none)).isInstanceOfSatisfying(LlmException.class,
                e -> assertThat(e.getErrorCode()).isEqualTo(LlmErrorCode.LLM_BAD_REQUEST));
    }
}
