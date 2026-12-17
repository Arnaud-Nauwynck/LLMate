package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmCapability;
import com.llmate.model.LlmImageRequest;
import com.llmate.provider.stability.StabilityProviderAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Stability image generation: endpoint per model, multipart form, base64 answer, one call per image (LLMate_work-1tf). */
class StabilityImageWireTest {

    @Test
    void generatesOneImagePerCallOnTheModelsEndpoint() throws Exception {
        List<String> paths = new ArrayList<>();
        List<String> bodies = new ArrayList<>();
        List<String> auth = new ArrayList<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            paths.add(ex.getRequestURI().getPath());
            auth.add(ex.getRequestHeaders().getFirst("Authorization"));
            bodies.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = "{\"image\":\"QUJD\",\"finish_reason\":\"SUCCESS\",\"seed\":1}".getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new StabilityProviderAdapter(Deployment.builder("d1", "g", "stability", "sd3.5-large")
                    .apiKey("sk-1").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort()).build(), null);
            assertThat(adapter.supports(LlmCapability.IMAGE_GENERATION)).isTrue();
            var r = adapter.generateImage(new LlmImageRequest("stability", "a red fox", null, 2, "1792x1024", null, null, Map.of()));
            assertThat(r.getImages()).hasSize(2);
            assertThat(r.getImages().get(0).getB64Json()).isEqualTo("QUJD");
            assertThat(paths).containsOnly("/v2beta/stable-image/generate/sd3");
            assertThat(auth.get(0)).isEqualTo("Bearer sk-1");
            assertThat(bodies.get(0)).contains("name=\"prompt\"").contains("a red fox").contains("name=\"aspect_ratio\"")
                    .contains("16:9").contains("name=\"model\"").contains("sd3.5-large");

            adapter.generateImage(new LlmImageRequest("stability", "x", "ultra", 1, null, null, null, Map.of()));
            assertThat(paths.get(2)).isEqualTo("/v2beta/stable-image/generate/ultra");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void editsWithAMaskOnTheInpaintEndpointAndWithoutOneAsImageToImage() throws Exception {
        List<String> paths = new ArrayList<>();
        List<String> bodies = new ArrayList<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            paths.add(ex.getRequestURI().getPath());
            bodies.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.ISO_8859_1));
            byte[] out = "{\"image\":\"QUJD\",\"finish_reason\":\"SUCCESS\"}".getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new StabilityProviderAdapter(Deployment.builder("d1", "g", "stability", "core")
                    .apiKey("sk-1").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort()).build(), null);
            var img = new com.llmate.model.LlmImageEditRequest.ImageUpload("a.png", "image/png", new byte[] {1, 2, 3});
            var withMask = adapter.editImage(com.llmate.model.LlmImageEditRequest.builder().model("core").prompt("add a hat")
                    .images(List.of(img)).mask(img).build());
            assertThat(withMask.getImages().get(0).getB64Json()).isEqualTo("QUJD");
            assertThat(paths.get(0)).isEqualTo("/v2beta/stable-image/edit/inpaint");
            assertThat(bodies.get(0)).contains("name=\"image\"").contains("name=\"mask\"").contains("add a hat");

            adapter.editImage(com.llmate.model.LlmImageEditRequest.builder().model("core").prompt("x").images(List.of(img)).build());
            assertThat(paths.get(1)).isEqualTo("/v2beta/stable-image/generate/sd3");
            assertThat(bodies.get(1)).contains("image-to-image").contains("sd3.5-large");
        } finally {
            srv.stop(0);
        }
    }

    /** Variations: sd3 image-to-image from the source with a generic prompt, one call per image (LLMate_work-wrn). */
    @Test
    void variationsAreImageToImageWithAGenericPrompt() throws Exception {
        List<String> paths = new ArrayList<>();
        List<String> bodies = new ArrayList<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            paths.add(ex.getRequestURI().getPath());
            bodies.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.ISO_8859_1));
            byte[] out = "{\"image\":\"QUJD\",\"finish_reason\":\"SUCCESS\"}".getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new StabilityProviderAdapter(Deployment.builder("d1", "g", "stability", "core")
                    .apiKey("sk-1").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort()).build(), null);
            var img = new com.llmate.model.LlmImageEditRequest.ImageUpload("a.png", "image/png", new byte[] {1, 2, 3});
            var r = adapter.varyImage(com.llmate.model.LlmImageEditRequest.builder().model("dall-e-2").n(2)
                    .size("1024x1024").images(List.of(img)).build());
            assertThat(r.getImages()).hasSize(2);
            assertThat(r.getModel()).isEqualTo("sd3.5-large");
            assertThat(paths).containsExactly("/v2beta/stable-image/generate/sd3", "/v2beta/stable-image/generate/sd3");
            assertThat(bodies.get(0)).contains("image-to-image").contains("name=\"strength\"\r\n\r\n0.6")
                    .contains("A variation of this image").contains("filename=\"a.png\"").doesNotContain("aspect_ratio");

            var url = com.llmate.model.LlmImageEditRequest.builder().responseFormat("url").images(List.of(img)).build();
            org.assertj.core.api.Assertions.assertThatThrownBy(() -> adapter.varyImage(url))
                    .isInstanceOf(com.llmate.exception.LlmException.class).hasMessageContaining("b64_json");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void transparentMaskPixelsBecomeWhite() throws Exception {
        var img = new java.awt.image.BufferedImage(2, 1, java.awt.image.BufferedImage.TYPE_INT_ARGB);
        img.setRGB(0, 0, 0x00000000);
        img.setRGB(1, 0, 0xFF000000);
        var bos = new java.io.ByteArrayOutputStream();
        javax.imageio.ImageIO.write(img, "png", bos);
        var out = javax.imageio.ImageIO.read(new java.io.ByteArrayInputStream(StabilityProviderAdapter.whiteWhereTransparent(bos.toByteArray())));
        assertThat(out.getRGB(0, 0) & 0xFFFFFF).isEqualTo(0xFFFFFF);
        assertThat(out.getRGB(1, 0) & 0xFFFFFF).isEqualTo(0);
    }
}
