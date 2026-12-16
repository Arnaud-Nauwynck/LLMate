package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Stored prompt templates expand locally (LLMate_work-3lh.9). */
class PromptTemplatesTest {

    private final PromptTemplates t = new PromptTemplates(Map.of("greet",
            Map.of("1", "Hello {{ name }}.", "2", "Dear {{name}}, topic {{topic}}.")));

    private static Map<String, Object> body(Map<String, Object> prompt) {
        return Map.of("model", "m", "input", "hi", "prompt", prompt);
    }

    @Test
    void latestVersionIsUsedWithoutVersionAndVariablesAreSubstituted() {
        Map<String, Object> out = t.expand(body(Map.of("id", "greet",
                "variables", Map.of("name", "Ann", "topic", Map.of("type", "input_text", "text", "cats")))));
        assertThat(out).doesNotContainKey("prompt");
        List<?> input = (List<?>) out.get("input");
        assertThat(input.get(0)).isEqualTo(Map.of("role", "system", "content", "Dear Ann, topic cats."));
        assertThat(input.get(1)).isEqualTo(Map.of("role", "user", "content", "hi"));
    }

    @Test
    void versionIsPinned() {
        Map<String, Object> out = t.expand(body(Map.of("id", "greet", "version", "1", "variables", Map.of("name", "Bo"))));
        assertThat(((Map<?, ?>) ((List<?>) out.get("input")).get(0)).get("content")).isEqualTo("Hello Bo.");
    }

    @Test
    void imageVariableRidesInAUserMessage() {
        Map<String, Object> img = Map.of("type", "input_image", "image_url", "http://x/y.png");
        Map<String, Object> out = t.expand(body(Map.of("id", "greet", "version", "1", "variables", Map.of("name", img))));
        List<?> input = (List<?>) out.get("input");
        assertThat(input).hasSize(3);
        assertThat(((Map<?, ?>) input.get(1)).get("content")).isEqualTo(List.of(img));
    }

    @Test
    void missingVariableAndUnknownVersionAre400() {
        assertThatThrownBy(() -> t.expand(body(Map.of("id", "greet", "version", "1"))))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class).hasMessageContaining("'name'");
        assertThatThrownBy(() -> t.expand(body(Map.of("id", "greet", "version", "9"))))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class);
    }

    @Test
    void unknownIdIsLeftForAWireDeployment() {
        Map<String, Object> b = body(Map.of("id", "pmpt_abc"));
        assertThat(t.expand(b)).isSameAs(b);
    }
}
