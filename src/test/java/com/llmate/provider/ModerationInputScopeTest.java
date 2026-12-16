package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.model.LlmCapability;
import com.llmate.model.LlmModerationRequest;
import com.llmate.provider.mistral.MistralProviderAdapter;
import com.llmate.provider.openaicompat.GenericOpenAiCompatibleAdapter;
import com.llmate.routing.Deployment;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * Scope of moderation by provider (LLMate_work-gex.6): image input is only moderated on OpenAI/Azure omni-moderation;
 * Mistral and the non-Azure OpenAI-compatible adapters refuse it or do not advertise moderation at all.
 */
class ModerationInputScopeTest {

    private static final List<Map<String, Object>> IMAGE_PARTS = List.of(
            Map.of("type", "text", "text", "what is this?"),
            Map.of("type", "image_url", "image_url", Map.of("url", "https://example.com/cat.png")));

    @Test
    void mistralRefusesImageInputWithoutCallingTheUpstream() {
        // baseUrl points at a closed port: the refusal must happen before any HTTP call
        var adapter = new MistralProviderAdapter(Deployment.builder("d1", "g", "mistral", "mistral-moderation-latest")
                .apiKey("k").baseUrl("http://127.0.0.1:9").build());
        var req = LlmModerationRequest.builder().provider("mistral").inputParts(IMAGE_PARTS).build();
        assertThatThrownBy(() -> adapter.moderate(req))
                .isInstanceOf(UnsupportedOperationException.class)
                .hasMessageContaining("does not take image input");
    }

    @Test
    void nonAzureCompatibleAdapterDoesNotAdvertiseModeration() {
        var adapter = new GenericOpenAiCompatibleAdapter(Deployment.builder("d2", "g", "openai-compatible", "m")
                .apiKey("k").baseUrl("http://127.0.0.1:9/v1").build());
        assertThat(adapter.capabilities()).doesNotContain(LlmCapability.MODERATION);
        var req = LlmModerationRequest.builder().provider("openai-compatible").inputParts(IMAGE_PARTS).build();
        assertThatThrownBy(() -> adapter.moderate(req)).isInstanceOf(UnsupportedOperationException.class);
    }
}
