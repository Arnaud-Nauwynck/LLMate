package com.llmate.provider.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.catchThrowableOfType;

import com.llmate.exception.LlmErrorCode;
import com.llmate.exception.LlmException;
import com.llmate.model.LlmImageRequest;
import com.llmate.openai.OpenAiExceptionHandler;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.mockito.Mockito;
import org.springframework.ai.openai.OpenAiImageModel;
import org.springframework.http.ResponseEntity;

/**
 * Image generation with {@code moderation} on the Spring AI path (global openai adapter without a base URL, so no raw
 * client): the Spring AI image options have no moderation level, so the field is refused rather than dropped
 * (round 121, LLMate_work-n9f.3). The image model is never called.
 */
class OpenAiImageModerationSpringAiRefusalTest {

    @Test
    void moderationIsRefusedAsAnOpenAiInvalidRequestWithoutCallingTheModel() {
        OpenAiImageModel imageModel = Mockito.mock(OpenAiImageModel.class);
        // the six-argument constructor wires no base URL: no raw image client, only Spring AI
        var adapter = new OpenAiProviderAdapter(null, null, Optional.of(imageModel), Optional.empty(), Optional.empty(),
                Optional.empty());

        LlmException ex = catchThrowableOfType(LlmException.class, () -> adapter.generateImage(new LlmImageRequest(
                "openai", "a red fox", "dall-e-3", 1, "1024x1024", null, null, Map.of("moderation", "low"), null)));

        assertThat(ex.getErrorCode()).isEqualTo(LlmErrorCode.LLM_BAD_REQUEST);
        assertThat(ex.getMessage()).contains("'moderation'");
        Mockito.verifyNoInteractions(imageModel);

        ResponseEntity<?> answer = new OpenAiExceptionHandler().llm(ex);
        assertThat(answer.getStatusCode().value()).isEqualTo(400);
        @SuppressWarnings("unchecked")
        Map<String, Object> error = (Map<String, Object>) ((Map<String, Object>) answer.getBody()).get("error");
        assertThat(error).containsEntry("type", "invalid_request_error");
        assertThat(error.get("message").toString()).contains("'moderation'");
        assertThat(error).containsKey("code");
    }
}
