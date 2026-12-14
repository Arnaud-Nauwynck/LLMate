package com.llmate.gateway;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Map;
import org.junit.jupiter.api.Test;

/** Which tool_choice kinds each native upstream cannot enforce (LiteLLM drops or refuses them). */
class ToolChoiceSupportTest {

    private static final Map<String, Object> NAMED = Map.of("type", "function", "function", Map.of("name", "weather"));

    @Test
    void ollamaCannotEnforceAnyChoiceButAuto() {
        assertThat(TargetPreparation.toolChoiceUnsupported("ollama", "auto")).isFalse();
        assertThat(TargetPreparation.toolChoiceUnsupported("ollama", "required")).isTrue();
        assertThat(TargetPreparation.toolChoiceUnsupported("ollama", "none")).isTrue();
        assertThat(TargetPreparation.toolChoiceUnsupported("ollama", NAMED)).isTrue();
    }

    @Test
    void mistralCannotPinANamedFunctionButKnowsAutoAnyNone() {
        assertThat(TargetPreparation.toolChoiceUnsupported("mistral", NAMED)).isTrue();
        assertThat(TargetPreparation.toolChoiceUnsupported("mistral", "required")).isFalse();
        assertThat(TargetPreparation.toolChoiceUnsupported("mistral", "none")).isFalse();
    }

    @Test
    void anthropicGeminiAndOpenAiEnforceEveryKind() {
        for (String type : new String[] {"anthropic", "googlegenai", "openai"}) {
            assertThat(TargetPreparation.toolChoiceUnsupported(type, "required")).as(type).isFalse();
            assertThat(TargetPreparation.toolChoiceUnsupported(type, NAMED)).as(type).isFalse();
        }
    }

    @Test
    void absentOrUnderstoodNoneOfTheKindsIsNotRefused() {
        assertThat(TargetPreparation.toolChoiceUnsupported("ollama", null)).isFalse();
        // allowed_tools is checked by its own step; a shape this helper does not read is left alone
        assertThat(TargetPreparation.toolChoiceUnsupported("ollama", Map.of("type", "allowed_tools"))).isFalse();
    }
}
