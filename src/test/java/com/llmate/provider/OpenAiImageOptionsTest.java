package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.exception.LlmErrorCode;
import com.llmate.exception.LlmException;
import com.llmate.model.LlmImageRequest;
import com.llmate.provider.openai.OpenAiProviderAdapter;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** The image options sent to OpenAI carry what the caller asked for and nothing else. */
class OpenAiImageOptionsTest {

    @Test
    void requestedValuesAreForwarded() {
        var req = new LlmImageRequest(null, "a cat", "gpt-image-1", 2, "1536x1024", "high", null,
                Map.of("response_format", "b64_json", "user", "u1"));
        var o = OpenAiProviderAdapter.imageOptions(req, "dall-e-3");
        assertThat(o.getModel()).isEqualTo("gpt-image-1");
        assertThat(o.getN()).isEqualTo(2);
        assertThat(o.getWidth()).isEqualTo(1536);
        assertThat(o.getHeight()).isEqualTo(1024);
        assertThat(o.getQuality()).isEqualTo("high");
        assertThat(o.getStyle()).isNull();
        assertThat(o.getResponseFormat()).isEqualTo("b64_json");
        assertThat(o.getUser()).isEqualTo("u1");
    }

    @Test
    void absentValuesAreNotInvented() {
        var o = OpenAiProviderAdapter.imageOptions(new LlmImageRequest(null, "p", null, null, "auto", null, null, Map.of()), "dall-e-3");
        assertThat(o.getModel()).isEqualTo("dall-e-3");
        assertThat(o.getWidth()).isNull();
        assertThat(o.getQuality()).isNull();
    }

    @Test
    void wireOnlyImageFieldsAreRefusedOnTheSpringAiPath() {
        for (String field : new String[] {"partial_images", "complexity", "frame_count", "frame_duration_ms", "svg"}) {
            var body = new java.util.LinkedHashMap<String, Object>();
            body.put(field, field.equals("partial_images") ? 2 : true);
            var req = new LlmImageRequest(null, "a cat", "gpt-image-1", 1, null, null, null, Map.of(), body);
            assertThatThrownBy(() -> OpenAiProviderAdapter.refuseWireOnlyImageFields(req))
                    .isInstanceOf(LlmException.class)
                    .satisfies(e -> assertThat(((LlmException) e).getErrorCode()).isEqualTo(LlmErrorCode.LLM_BAD_REQUEST))
                    .hasMessageContaining(field);
        }
    }

    @Test
    void offOrAbsentWireOnlyImageFieldsPass() {
        var body = new java.util.LinkedHashMap<String, Object>();
        body.put("partial_images", 0);
        body.put("svg", false);
        body.put("prompt", "a cat");
        OpenAiProviderAdapter.refuseWireOnlyImageFields(
                new LlmImageRequest(null, "a cat", "gpt-image-1", 1, null, null, null, Map.of(), body));
        OpenAiProviderAdapter.refuseWireOnlyImageFields(
                new LlmImageRequest(null, "a cat", "gpt-image-1", 1, null, null, null, Map.of()));
    }
}
