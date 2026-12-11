package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

import com.llmate.model.LlmUsage;
import com.llmate.provider.UsageDetails;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * Audio prompt / completion tokens of chat models (gpt-audio) are billed at LiteLLM's {@code input_cost_per_audio_token}
 * / {@code output_cost_per_audio_token}, the other tokens at the text prices.
 */
class AudioTokenCostTest {

    @Test
    void theOpenAiSdkUsageCarriesTheAudioTokens() {
        var sdk = com.openai.models.completions.CompletionUsage.builder().promptTokens(100).completionTokens(50).totalTokens(150)
                .promptTokensDetails(com.openai.models.completions.CompletionUsage.PromptTokensDetails.builder().audioTokens(40).build())
                .completionTokensDetails(com.openai.models.completions.CompletionUsage.CompletionTokensDetails.builder().audioTokens(30).build())
                .build();
        var u = UsageDetails.apply(LlmUsage.of(100, 50), (Object) sdk);
        assertThat(u.getAudioPromptTokens()).isEqualTo(40);
        assertThat(u.getAudioCompletionTokens()).isEqualTo(30);
        assertThat(u.getPromptTokens()).isEqualTo(100);
    }

    @Test
    void theWireUsageCarriesTheAudioTokens() {
        var r = com.llmate.provider.openaiwire.OpenAiWireMapper.chatResponse(Map.of("choices", java.util.List.of(),
                "usage", Map.of("prompt_tokens", 100, "completion_tokens", 50,
                        "prompt_tokens_details", Map.of("audio_tokens", 40), "completion_tokens_details", Map.of("audio_tokens", 30))), "p", "m");
        assertThat(r.getUsage().getAudioPromptTokens()).isEqualTo(40);
        assertThat(r.getUsage().getAudioCompletionTokens()).isEqualTo(30);
    }

    @Test
    void audioTokensAreBilledAtTheAudioPrices() {
        // gpt-audio: text 2.5 in / 10 out, audio 32 in / 64 out (USD per million tokens)
        var usage = LlmUsage.of(2_000_000, 2_000_000);
        usage.setAudioPromptTokens(1_000_000);
        usage.setAudioCompletionTokens(1_000_000);
        var rig = new RouterTestSupport.Rig().build(new RouterTestSupport.FakeAdapter("openai"));
        double[] price = rig.router.deployments().price(new ProviderResolution(null, "openai", "gpt-audio"))
                .orElseThrow();
        var c = CostCalculator.of(price, usage);
        assertThat(c.input()).isCloseTo(2.5 + 32, within(1e-9));
        assertThat(c.output()).isCloseTo(10 + 64, within(1e-9));
        // without audio tokens: the text price only
        assertThat(CostCalculator.of(price, LlmUsage.of(1_000_000, 0)).total()).isCloseTo(2.5, within(1e-9));
    }

    @Test
    void aPriceWithoutAudioEntriesBillsAudioAtTheTextPrice() {
        var usage = LlmUsage.of(1_000_000, 1_000_000);
        usage.setAudioPromptTokens(500_000);
        usage.setAudioCompletionTokens(500_000);
        assertThat(CostCalculator.of(new double[] {1, 2}, usage).total()).isCloseTo(3, within(1e-9));
    }
}
