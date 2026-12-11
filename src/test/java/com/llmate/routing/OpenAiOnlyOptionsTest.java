package com.llmate.routing;

import static com.llmate.routing.RouterTestSupport.*;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.exception.LlmException;
import com.llmate.exception.LlmFailureKind;
import com.llmate.model.LlmChatRequest;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** OpenAI-only chat options on native targets: 400 UNSUPPORTED_PARAMS, or dropped with drop-params (LLMate_work-a4u.7). */
class OpenAiOnlyOptionsTest {

    private static LlmChatRequest request(String provider) {
        return LlmChatRequest.builder().provider(provider).model("m").userMessage("hi")
                .providerOptions(Map.of("logit_bias", Map.of("50256", -100), "service_tier", "flex", "n", 1)).build();
    }

    @Test
    void anthropicRefusesLogitBiasWithUnsupportedParams() {
        FakeAdapter anthropic = new FakeAdapter("anthropic").thenOk("never");
        Rig rig = new Rig().build(anthropic);

        assertThatThrownBy(() -> rig.gateway.chat(request("anthropic")))
                .isInstanceOf(LlmException.class).hasMessageContaining("logit_bias")
                .satisfies(e -> assertThat(((LlmException) e).failureKind()).isEqualTo(LlmFailureKind.UNSUPPORTED_PARAMS));
        assertThat(anthropic.calls).isEmpty();
    }

    @Test
    void dropParamsRemovesTheOpenAiOnlyOptionsForNativeTargets() {
        FakeAdapter ollama = new FakeAdapter("ollama").thenOk("ok");
        Rig rig = new Rig().configure(p -> p.getRouting().setDropParams(true)).build(ollama);

        rig.gateway.chat(request("ollama"));

        assertThat(ollama.calls).hasSize(1);
        assertThat(ollama.calls.get(0).getProviderOptions()).containsOnlyKeys("n");
    }

    @Test
    void openAiTargetKeepsTheOptions() {
        FakeAdapter openai = new FakeAdapter("openai").thenOk("ok");
        Rig rig = new Rig().build(openai);

        rig.gateway.chat(request("openai"));

        assertThat(openai.calls.get(0).getProviderOptions()).containsKeys("logit_bias", "service_tier");
    }
}
