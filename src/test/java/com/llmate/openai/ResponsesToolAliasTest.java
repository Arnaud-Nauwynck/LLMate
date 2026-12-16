package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** The dated web_search alias is bridged; tool_search, namespace and programmatic_tool_calling answer a precise 400 (LLMate_work-3lh.7). */
class ResponsesToolAliasTest {

    private static Map<String, Object> body(String toolType) {
        return Map.of("model", "m", "input", "hi", "tools", List.of(Map.of("type", toolType)));
    }

    @Test
    void datedWebSearchAliasIsBridgedLikeWebSearch() {
        assertThat(ResponsesForwarder.hostedTool(body("web_search_2025_08_26"))).isEmpty();
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body("web_search_2025_08_26"), List.of());
        assertThat(chat).containsKey("web_search_options");
    }

    @Test
    void unemulatedToolTypesAnswerAPrecise400() {
        for (String type : List.of("tool_search", "namespace", "programmatic_tool_calling")) {
            assertThatThrownBy(() -> OpenAiResponsesController.toChatBody(body(type), List.of()))
                    .isInstanceOf(OpenAiController.OpenAiBadRequest.class)
                    .hasMessageContaining("'" + type + "' is not supported");
        }
    }
}
