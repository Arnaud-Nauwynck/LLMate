package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmChatResponse;
import com.llmate.model.LlmChoice;
import com.llmate.model.LlmMessage;
import com.llmate.model.LlmStreamChunk;
import com.llmate.model.LlmUsage;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import reactor.core.publisher.Flux;

/** Reasoning text of a chat answer becomes a {@code reasoning} output item before the message, on blocking and stream. */
class ResponsesReasoningItemTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    @Test
    void blockingAnswerHasReasoningItemBeforeMessage() {
        LlmMessage m = LlmMessage.assistant("42");
        m.setReasoningContent("Adding six and seven gives 42.");
        LlmChatResponse r = LlmChatResponse.builder().id("x").model("m")
                .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason("stop").build())).build();

        List<Map<String, Object>> out = OpenAiResponsesController.outputOf(r, Set.of());

        assertThat(out).hasSize(2);
        assertThat(out.get(0)).containsEntry("type", "reasoning").containsEntry("status", "completed");
        assertThat(out.get(0).get("content")).isEqualTo(List.of(Map.of("type", "reasoning_text",
                "text", "Adding six and seven gives 42.")));
        assertThat(out.get(0).get("summary")).isEqualTo(List.of());
        assertThat(out.get(1)).containsEntry("type", "message");
    }

    @Test
    void blockingAnswerWithoutReasoningHasNoReasoningItem() {
        LlmChatResponse r = LlmChatResponse.builder().id("x").model("m")
                .choices(List.of(LlmChoice.builder().index(0).message(LlmMessage.assistant("42")).finishReason("stop").build())).build();

        assertThat(OpenAiResponsesController.outputOf(r, Set.of())).extracting(i -> i.get("type")).containsExactly("message");
    }

    @Test
    void signedThinkingBlockBecomesSignedReasoningItemInsteadOfPlainOne() {
        LlmMessage m = LlmMessage.assistant("42");
        m.setReasoningContent("Adding six and seven gives 42.");
        m.setThinkingBlocks(List.of(Map.of("type", "thinking", "thinking", "Adding six and seven gives 42.", "signature", "sig-1")));
        LlmChatResponse r = LlmChatResponse.builder().id("x").model("m")
                .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason("stop").build())).build();

        List<Map<String, Object>> out = OpenAiResponsesController.outputOf(r, Set.of());

        assertThat(out).hasSize(2);
        assertThat(out.get(0)).containsEntry("type", "reasoning").containsEntry("encrypted_content", "sig-1");
        assertThat(out.get(0).get("summary")).isEqualTo(List.of(Map.of("type", "summary_text",
                "text", "Adding six and seven gives 42.")));
        assertThat(out.get(1)).containsEntry("type", "message");
    }

    @Test
    void storedAnswerKeepsSignedReasoningAsThinkingBlocks() {
        List<Map<String, Object>> output = List.of(
                OpenAiResponsesController.reasoningItem("rs_1", "Think.", "completed"),
                Map.of("id", "msg_1", "type", "message", "status", "completed", "role", "assistant",
                        "content", List.of(Map.of("type", "output_text", "text", "42", "annotations", List.of()))));
        Map<String, Object> unsigned = OpenAiResponsesController.answerOf(output);
        assertThat(unsigned).doesNotContainKey("thinking_blocks");

        List<Map<String, Object>> signed = new java.util.ArrayList<>(output);
        Map<String, Object> item = new java.util.HashMap<>(signed.get(0));
        item.put("encrypted_content", "sig-1");
        signed.set(0, item);
        Map<String, Object> answer = OpenAiResponsesController.answerOf(signed);

        assertThat(answer).containsEntry("role", "assistant").containsEntry("content", "42");
        assertThat(answer.get("thinking_blocks")).isEqualTo(List.of(Map.of("type", "thinking", "thinking", "Think.",
                "signature", "sig-1")));
    }

    @Test
    void streamEmitsReasoningTextEventsBeforeMessageEvents() throws Exception {
        Flux<LlmStreamChunk> chunks = Flux.just(
                LlmStreamChunk.builder().id("x").model("m").reasoningDelta("Think ").build(),
                LlmStreamChunk.builder().id("x").model("m").reasoningDelta("hard.").build(),
                LlmStreamChunk.builder().id("x").model("m").deltaContent("42").build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).usage(new LlmUsage(3, 5, 8, 0, 0, 2, null)).build());
        List<Map<String, Object>> events = OpenAiResponsesController.sse(chunks, new HashMap<>(Map.of("model", "m")), "m", "resp_1",
                (resp, answer) -> { }).map(sse -> sse.data()).map(this::parse).collectList().block();

        assertThat(events.stream().map(e -> (String) e.get("type"))).containsExactly(
                "response.created", "response.in_progress",
                "response.output_item.added",
                "response.reasoning_text.delta", "response.reasoning_text.delta",
                "response.reasoning_text.done", "response.output_item.done",
                "response.output_item.added", "response.content_part.added", "response.output_text.delta",
                "response.output_text.done", "response.content_part.done", "response.output_item.done",
                "response.completed");

        Map<String, Object> reasoningDone = events.get(6);
        assertThat(reasoningDone.get("output_index")).isEqualTo(0);
        assertThat(((Map<?, ?>) reasoningDone.get("item")).get("type")).isEqualTo("reasoning");
        assertThat(events.get(7).get("output_index")).isEqualTo(1);

        @SuppressWarnings("unchecked")
        Map<String, Object> completed = (Map<String, Object>) events.get(13).get("response");
        assertThat(((List<?>) completed.get("output")).size()).isEqualTo(2);
        @SuppressWarnings("unchecked")
        Map<String, Object> usage = (Map<String, Object>) completed.get("usage");
        assertThat(((Map<?, ?>) usage.get("output_tokens_details")).get("reasoning_tokens")).isEqualTo(2);
    }

    @Test
    void replayOfRawReasoningItemEmitsReasoningTextEvents() {
        Map<String, Object> resp = new HashMap<>();
        resp.put("id", "resp_1");
        resp.put("output", List.of(OpenAiResponsesController.reasoningTextItem("rs_1", "Think.", "completed")));
        List<String> types = OpenAiResponsesController.replay(resp).map(sse -> sse.data()).map(this::parse)
                .map(e -> (String) e.get("type")).collectList().block();

        assertThat(types).contains("response.reasoning_text.delta", "response.reasoning_text.done");
        assertThat(types).doesNotContain("response.reasoning_summary_text.delta");
    }

    @Test
    void replayOfReasoningItemEmitsSummaryEvents() {
        Map<String, Object> resp = new HashMap<>();
        resp.put("id", "resp_1");
        resp.put("output", List.of(OpenAiResponsesController.reasoningItem("rs_1", "Think.", "completed"),
                Map.of("id", "msg_1", "type", "message", "status", "completed", "role", "assistant",
                        "content", List.of(Map.of("type", "output_text", "text", "42", "annotations", List.of())))));
        List<String> types = OpenAiResponsesController.replay(resp).map(sse -> sse.data()).map(this::parse)
                .map(e -> (String) e.get("type")).collectList().block();

        assertThat(types).contains("response.reasoning_summary_text.delta", "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done");
        assertThat(types.indexOf("response.reasoning_summary_text.done")).isLessThan(types.indexOf("response.output_text.delta"));
    }

    private Map<String, Object> parse(String data) {
        try {
            return JSON.readValue(data, Map.class);
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }
}
