package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.exception.LlmErrorCode;
import com.llmate.exception.LlmException;
import com.llmate.model.LlmImageRequest;
import com.llmate.provider.googlegenai.GoogleGenAiProviderAdapter;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Google image generation returns bytes only: a URL response_format is refused as a bad request (LLMate_work-gex.8). */
class GoogleImageUrlRefusalTest {

    @Test
    void urlResponseFormatIsRefusedAsBadRequest() {
        var adapter = new GoogleGenAiProviderAdapter("k", "http://127.0.0.1:1");
        var req = new LlmImageRequest("googlegenai", "a cat", "imagen-3.0-generate-002", 1, null, null, null,
                Map.of("response_format", "url"));
        assertThatThrownBy(() -> adapter.generateImage(req))
                .isInstanceOfSatisfying(LlmException.class, e -> org.assertj.core.api.Assertions.assertThat(e.getErrorCode())
                        .isEqualTo(LlmErrorCode.LLM_BAD_REQUEST));
    }
}
