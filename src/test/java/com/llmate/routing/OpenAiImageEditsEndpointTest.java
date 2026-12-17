package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.model.*;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.openai.OpenAiImageEditsController;
import com.llmate.openai.OpenAiPassthroughController;
import com.llmate.openai.WireIdAffinity;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.routing.RouterTestSupport.Rig;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.springframework.mock.web.MockPart;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** {@code /v1/images/edits}: multipart parts reach the adapter's {@code editImage}; adapters without it answer 400. */
class OpenAiImageEditsEndpointTest {

    /** A fake adapter that edits images and records what it was given. */
    static final class Editor implements LlmProviderAdapter {
        final List<LlmImageEditRequest> calls = new ArrayList<>();

        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.IMAGE_GENERATION); }
        @Override public LlmChatResponse chat(LlmChatRequest r) { throw new UnsupportedOperationException(); }
        @Override public LlmImageResponse editImage(LlmImageEditRequest r) {
            calls.add(r);
            return LlmImageResponse.builder().provider("a").model(r.getModel())
                    .images(List.of(new LlmImageResponse.GeneratedImage(null, "QUJD", null))).build();
        }
    }

    /** A fake adapter that varies images and records what it was given. */
    static final class Varier implements LlmProviderAdapter {
        final List<LlmImageEditRequest> calls = new ArrayList<>();

        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.IMAGE_GENERATION); }
        @Override public LlmChatResponse chat(LlmChatRequest r) { throw new UnsupportedOperationException(); }
        @Override public LlmImageResponse varyImage(LlmImageEditRequest r) {
            calls.add(r);
            return LlmImageResponse.builder().provider("a").model(r.getModel())
                    .images(List.of(new LlmImageResponse.GeneratedImage(null, "QUJD", null))).build();
        }
    }

    /** An adapter that only generates images: image edits are not supported by the default SPI method. */
    static final class NoEdits implements LlmProviderAdapter {
        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.IMAGE_GENERATION); }
        @Override public LlmChatResponse chat(LlmChatRequest r) { throw new UnsupportedOperationException(); }
    }

    private static MockMvc mvc(LlmProviderAdapter adapter) {
        Rig r = new Rig().build();
        r.registry = new com.llmate.provider.ProviderRegistry(List.of(adapter));
        r.router = new LlmRouter(r.registry, r.props);
        r.gateway = new com.llmate.gateway.LlmGateway(r.router, r.registry, List.<com.llmate.filter.LlmRequestFilter>of(),
                new com.llmate.memory.LlmChatMemoryService(), r.props, new RetryPolicy(r.props), RoutingMetrics.none(),
                r.sleeps::add, () -> 0.0);
        var passthrough = new OpenAiPassthroughController(r.gateway, r.props, new WireIdAffinity());
        return MockMvcBuilders.standaloneSetup(new OpenAiImageEditsController(r.gateway, r.props, passthrough))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static MockPart file(String name, String filename, String type, byte[] bytes) {
        var p = new MockPart(name, filename, bytes);
        p.getHeaders().add("Content-Disposition", "form-data; name=\"" + name + "\"; filename=\"" + filename + "\"");
        p.getHeaders().setContentType(org.springframework.http.MediaType.parseMediaType(type));
        return p;
    }

    private static MockPart field(String name, String value) {
        var p = new MockPart(name, value.getBytes(StandardCharsets.UTF_8));
        p.getHeaders().add("Content-Disposition", "form-data; name=\"" + name + "\"");
        return p;
    }

    @Test
    void twoImagesAndAMaskReachTheAdapterAndTheAnswerIsOpenAiShaped() throws Exception {
        Editor a = new Editor();
        mvc(a).perform(multipart("/v1/images/edits")
                        .part(field("model", "a/gpt-image-1"))
                        .part(field("prompt", "add a hat"))
                        .part(field("size", "1024x1024"))
                        .part(field("input_fidelity", "high"))
                        .part(file("image[]", "one.png", "image/png", new byte[] {1, 2}))
                        .part(file("image[]", "two.png", "image/png", new byte[] {3, 4, 5}))
                        .part(file("mask", "mask.png", "image/png", new byte[] {9})))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.data.length()").value(1))
                .andExpect(jsonPath("$.data[0].b64_json").value("QUJD"))
                .andExpect(jsonPath("$.created").isNumber());

        assertThat(a.calls).hasSize(1);
        LlmImageEditRequest r = a.calls.get(0);
        assertThat(r.getModel()).isEqualTo("gpt-image-1");
        assertThat(r.getPrompt()).isEqualTo("add a hat");
        assertThat(r.getSize()).isEqualTo("1024x1024");
        assertThat(r.getInputFidelity()).isEqualTo("high");
        assertThat(r.getImages()).hasSize(2);
        assertThat(r.getImages().get(0).filename()).isEqualTo("one.png");
        assertThat(r.getImages().get(1).bytes()).containsExactly(3, 4, 5);
        assertThat(r.getMask().bytes()).containsExactly(9);
        // the raw multipart reaches an openai-passthrough deployment with its model part rewritten for that deployment
        assertThat(r.getWire().contentType()).startsWith("multipart/form-data; boundary=");
        String wire = new String(r.getWire().body(), StandardCharsets.ISO_8859_1);
        assertThat(wire).contains("\r\n\r\ngpt-image-1\r\n", "filename=\"mask.png\"").doesNotContain("a/gpt-image-1");
    }

    @Test
    void anAdapterWithoutEditsIsRefusedInTheOpenAiShape() throws Exception {
        mvc(new NoEdits()).perform(multipart("/v1/images/edits")
                        .part(field("model", "a/gpt-image-1"))
                        .part(field("prompt", "add a hat"))
                        .part(file("image", "one.png", "image/png", new byte[] {1})))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("model"));
    }

    @Test
    void aVariationReachesTheAdapterWithoutAPromptAndTheAnswerIsOpenAiShaped() throws Exception {
        Varier a = new Varier();
        mvc(a).perform(multipart("/v1/images/variations")
                        .part(field("model", "a/dall-e-2"))
                        .part(field("n", "2"))
                        .part(file("image", "one.png", "image/png", new byte[] {1, 2})))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.data[0].b64_json").value("QUJD"))
                .andExpect(jsonPath("$.created").isNumber());

        assertThat(a.calls).hasSize(1);
        LlmImageEditRequest r = a.calls.get(0);
        assertThat(r.getModel()).isEqualTo("dall-e-2");
        assertThat(r.getPrompt()).isNull();
        assertThat(r.getN()).isEqualTo(2);
        assertThat(r.getImages()).hasSize(1);
        assertThat(r.getMask()).isNull();
        // the raw multipart goes to an openai-passthrough deployment as it arrived (the model part rewritten there)
        String wire = new String(r.getWire().body(), StandardCharsets.ISO_8859_1);
        assertThat(wire).contains("filename=\"one.png\"").doesNotContain("name=\"prompt\"");
    }

    @Test
    void aVariationWithoutAnAdapterIsRefusedInTheOpenAiShape() throws Exception {
        mvc(new NoEdits()).perform(multipart("/v1/images/variations")
                        .part(field("model", "a/dall-e-2"))
                        .part(file("image", "one.png", "image/png", new byte[] {1})))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("model"));
    }

    /** stream=true without an openai-passthrough deployment: edited by the adapter, sent as image_edit.completed (LLMate_work-56m). */
    @Test
    void aStreamedEditOnANonPassthroughAdapterIsSentAsCompletedEvents() throws Exception {
        Editor a = new Editor();
        var res = mvc(a).perform(multipart("/v1/images/edits")
                        .part(field("model", "a/gpt-image-1"))
                        .part(field("prompt", "add a hat"))
                        .part(field("stream", "true"))
                        .part(field("partial_images", "2"))
                        .part(field("size", "1024x1024"))
                        .part(file("image", "one.png", "image/png", new byte[] {1})))
                .andExpect(status().isOk())
                .andReturn().getResponse();
        assertThat(res.getContentType()).startsWith("text/event-stream");
        String body = res.getContentAsString();
        assertThat(body).startsWith("event: image_edit.completed\ndata: {\"type\":\"image_edit.completed\",\"b64_json\":\"QUJD\"")
                .contains("\"size\":\"1024x1024\"", "\"quality\":\"auto\"", "\"output_format\":\"png\"", "\"usage\":")
                .endsWith("\n\n").doesNotContain("partial_image");
        assertThat(a.calls).hasSize(1);
    }

    /** An adapter that serves the passthrough: a streamed edit is relayed as the upstream sends it. */
    static final class WireEditor implements LlmProviderAdapter {
        final List<LlmPassthroughRequest> calls = new ArrayList<>();

        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.IMAGE_GENERATION, LlmCapability.PASSTHROUGH); }
        @Override public LlmChatResponse chat(LlmChatRequest r) { throw new UnsupportedOperationException(); }
        @Override public LlmPassthroughResponse passthrough(LlmPassthroughRequest r) {
            calls.add(r);
            byte[] sse = "event: image_edit.partial_image\ndata: {\"type\":\"image_edit.partial_image\"}\n\n".getBytes(StandardCharsets.UTF_8);
            return new LlmPassthroughResponse(200, "text/event-stream", null, new java.io.ByteArrayInputStream(sse));
        }
    }

    @Test
    void aStreamedEditOnAPassthroughDeploymentIsRelayed() throws Exception {
        WireEditor a = new WireEditor();
        var res = mvc(a).perform(multipart("/v1/images/edits")
                        .part(field("model", "a/gpt-image-1"))
                        .part(field("prompt", "add a hat"))
                        .part(field("stream", "true"))
                        .part(file("image", "one.png", "image/png", new byte[] {1})))
                .andExpect(status().isOk())
                .andReturn().getResponse();
        assertThat(res.getContentAsString()).contains("image_edit.partial_image");
        assertThat(a.calls).hasSize(1);
        assertThat(a.calls.get(0).stream()).isTrue();
    }

    @Test
    void aStreamedVariationWithoutPassthroughIsRefused() throws Exception {
        mvc(new Varier()).perform(multipart("/v1/images/variations")
                        .part(field("model", "a/dall-e-2"))
                        .part(field("stream", "true"))
                        .part(file("image", "one.png", "image/png", new byte[] {1})))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("stream"));
    }

    @Test
    void anEditWithoutImageOrPromptIsA400() throws Exception {
        mvc(new Editor()).perform(multipart("/v1/images/edits")
                        .part(field("model", "a/gpt-image-1"))
                        .part(field("prompt", "add a hat")))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("image"));
    }
}
