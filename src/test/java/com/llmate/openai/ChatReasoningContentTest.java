package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmChatResponse;
import com.llmate.model.LlmChoice;
import com.llmate.model.LlmMessage;
import com.llmate.model.LlmStreamChunk;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** {@code reasoning_content} is returned on blocking chat answers and on stream deltas, and omitted when the model gave none. */
class ChatReasoningContentTest {

    private static LlmChatResponse response(String reasoning) {
        LlmMessage m = LlmMessage.assistant("42");
        m.setReasoningContent(reasoning);
        return LlmChatResponse.builder().id("x").model("m")
                .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason("stop").build())).build();
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> message(LlmChatResponse r) {
        return (Map<String, Object>) ((List<Map<String, Object>>) OpenAiController.chatResponse(r).get("choices"))
                .get(0).get("message");
    }

    @Test
    void blockingAnswerCarriesReasoningContent() {
        assertThat(message(response("Adding six and seven gives 42.")).get("reasoning_content"))
                .isEqualTo("Adding six and seven gives 42.");
    }

    @Test
    void blockingAnswerOmitsReasoningContentWhenNone() {
        assertThat(message(response(null))).doesNotContainKey("reasoning_content");
        assertThat(message(response(""))).doesNotContainKey("reasoning_content");
    }

    private static LlmChatResponse responseWithThinkingBlocks(List<Map<String, Object>> blocks) {
        LlmMessage m = LlmMessage.assistant("42");
        m.setThinkingBlocks(blocks);
        return LlmChatResponse.builder().id("x").model("m")
                .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason("stop").build())).build();
    }

    @Test
    void blockingAnswerCarriesThinkingBlocksToEchoBack() {
        List<Map<String, Object>> blocks = List.of(
                Map.of("type", "thinking", "thinking", "Six times seven.", "signature", "sig-1"),
                Map.of("type", "redacted_thinking", "data", "opaque"));
        assertThat(message(responseWithThinkingBlocks(blocks)).get("thinking_blocks")).isEqualTo(blocks);
    }

    @Test
    void blockingAnswerOmitsThinkingBlocksWhenNone() {
        assertThat(message(response("Adding six and seven gives 42."))).doesNotContainKey("thinking_blocks");
        assertThat(message(responseWithThinkingBlocks(null))).doesNotContainKey("thinking_blocks");
    }

    @SuppressWarnings("unchecked")
    @Test
    void streamDeltaCarriesReasoningContent() {
        LlmStreamChunk thinking = LlmStreamChunk.builder().id("x").model("m").reasoningDelta("Think ").build();
        LlmStreamChunk answer = LlmStreamChunk.builder().id("x").model("m").deltaContent("42").build();
        List<String> frames = OpenAiController.sse(reactor.core.publisher.Flux.just(thinking, answer), "m", false)
                .map(sse -> sse.data()).collectList().block();
        assertThat(frames).hasSize(3); // two chunks, then [DONE]
        assertThat(frames.get(0)).contains("\"reasoning_content\":\"Think \"").doesNotContain("\"content\"");
        assertThat(frames.get(1)).contains("\"content\":\"42\"").doesNotContain("reasoning_content");
    }
}
