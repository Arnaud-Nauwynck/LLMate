package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Hosted-tool record items of a previous output replay as input without a 400 (LLMate_work-3lh.8). */
class ResponsesHostedToolItemInputTest {

    @Test
    void hostedToolRecordsAreAcceptedAndDropped() {
        List<String> types = List.of("code_interpreter_call", "web_search_call", "file_search_call",
                "image_generation_call", "mcp_call", "mcp_list_tools", "mcp_approval_request", "tool_search_call",
                "tool_search_output", "program", "program_output", "additional_tools", "configuration_update",
                "compaction_trigger");
        for (String type : types) {
            Map<String, Object> body = Map.of("model", "m", "input", List.of(
                    Map.of("type", type, "id", "x_1"),
                    Map.of("role", "user", "content", "hello")));
            Map<String, Object> chat = OpenAiResponsesController.toChatBody(body, List.of());
            assertThat((List<?>) chat.get("messages")).as(type).hasSize(1);
        }
    }
}
