package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** A {@code compaction} input item reaches the chat call as a summary message (LLMate_work-g0c.17). */
class ResponsesCompactionInputTest {

    @Test
    void compactionItemBecomesASummaryMessageBeforeTheFollowingTurn() {
        Map<String, Object> body = Map.of("model", "m", "input", List.of(
                Map.of("type", "compaction", "id", "cmp_1", "encrypted_content", "User asked about weather in Paris."),
                Map.of("role", "user", "content", "and tomorrow?")));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body, List.of());
        List<?> msgs = (List<?>) chat.get("messages");
        assertThat(msgs).hasSize(2);
        assertThat(msgs.get(0)).isEqualTo(Map.of("role", "user", "content", "User asked about weather in Paris."));
        assertThat(((Map<?, ?>) msgs.get(1)).get("content")).isNotNull();
    }

    @Test
    void emptyCompactionItemIsDroppedWithoutError() {
        Map<String, Object> body = Map.of("model", "m", "input", List.of(
                Map.of("type", "compaction", "id", "cmp_2", "encrypted_content", ""),
                Map.of("role", "user", "content", "hello")));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body, List.of());
        assertThat((List<?>) chat.get("messages")).hasSize(1);
    }
}
