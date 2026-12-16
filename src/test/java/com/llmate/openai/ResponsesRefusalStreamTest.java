package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmStreamChunk;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import reactor.core.publisher.Flux;

/** A streamed refusal reaches the Responses SSE as a refusal content part with refusal.delta / refusal.done events. */
class ResponsesRefusalStreamTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private Map<String, Object> parse(String data) {
        try {
            return JSON.readValue(data, Map.class);
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    private List<Map<String, Object>> stream(Flux<LlmStreamChunk> chunks) {
        return OpenAiResponsesController.sse(chunks, new HashMap<>(Map.of("model", "m")), "m", "resp_1",
                (resp, answer) -> { }).map(sse -> sse.data()).map(this::parse).collectList().block();
    }

    @Test
    void refusalOnlyStreamEmitsRefusalPartAndEvents() {
        Flux<LlmStreamChunk> chunks = Flux.just(
                LlmStreamChunk.builder().id("x").model("m").refusalDelta("I can't ").build(),
                LlmStreamChunk.builder().id("x").model("m").refusalDelta("help.").build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).finishReason("stop").build());
        List<Map<String, Object>> events = stream(chunks);

        assertThat(events.stream().map(e -> (String) e.get("type"))).containsExactly(
                "response.created", "response.in_progress",
                "response.output_item.added", "response.content_part.added",
                "response.refusal.delta", "response.refusal.delta",
                "response.refusal.done", "response.content_part.done", "response.output_item.done",
                "response.completed");

        Map<String, Object> refusalDone = events.get(6);
        assertThat(refusalDone.get("refusal")).isEqualTo("I can't help.");
        assertThat(refusalDone.get("content_index")).isEqualTo(0);

        @SuppressWarnings("unchecked")
        Map<String, Object> completed = (Map<String, Object>) events.get(9).get("response");
        @SuppressWarnings("unchecked")
        Map<String, Object> message = (Map<String, Object>) ((List<?>) completed.get("output")).get(0);
        @SuppressWarnings("unchecked")
        Map<String, Object> part = (Map<String, Object>) ((List<?>) message.get("content")).get(0);
        assertThat(part).containsEntry("type", "refusal").containsEntry("refusal", "I can't help.");
    }

    @Test
    void refusalAfterTextSitsInTheNextContentIndex() {
        Flux<LlmStreamChunk> chunks = Flux.just(
                LlmStreamChunk.builder().id("x").model("m").deltaContent("Sure, ").build(),
                LlmStreamChunk.builder().id("x").model("m").refusalDelta("no.").build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).finishReason("stop").build());
        List<Map<String, Object>> events = stream(chunks);

        Map<String, Object> refusalDelta = events.stream()
                .filter(e -> "response.refusal.delta".equals(e.get("type"))).findFirst().orElseThrow();
        assertThat(refusalDelta.get("content_index")).isEqualTo(1);

        @SuppressWarnings("unchecked")
        Map<String, Object> completed = (Map<String, Object>) events.get(events.size() - 1).get("response");
        @SuppressWarnings("unchecked")
        Map<String, Object> message = (Map<String, Object>) ((List<?>) completed.get("output")).get(0);
        List<?> parts = (List<?>) message.get("content");
        assertThat(parts).hasSize(2);
        assertThat(((Map<?, ?>) parts.get(0)).get("type")).isEqualTo("output_text");
        assertThat(((Map<?, ?>) parts.get(1)).get("type")).isEqualTo("refusal");
        assertThat(((Map<?, ?>) parts.get(1)).get("refusal")).isEqualTo("no.");
    }

    @Test
    void textAfterRefusalGetsItsOwnContentIndex() {
        Flux<LlmStreamChunk> chunks = Flux.just(
                LlmStreamChunk.builder().id("x").model("m").refusalDelta("no.").build(),
                LlmStreamChunk.builder().id("x").model("m").deltaContent("But ").build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).finishReason("stop").build());
        List<Map<String, Object>> events = stream(chunks);

        Map<String, Object> refusalDelta = events.stream()
                .filter(e -> "response.refusal.delta".equals(e.get("type"))).findFirst().orElseThrow();
        Map<String, Object> textDelta = events.stream()
                .filter(e -> "response.output_text.delta".equals(e.get("type"))).findFirst().orElseThrow();
        assertThat(refusalDelta.get("content_index")).isEqualTo(0);
        assertThat(textDelta.get("content_index")).isEqualTo(1);

        @SuppressWarnings("unchecked")
        Map<String, Object> completed = (Map<String, Object>) events.get(events.size() - 1).get("response");
        @SuppressWarnings("unchecked")
        Map<String, Object> message = (Map<String, Object>) ((List<?>) completed.get("output")).get(0);
        List<?> parts = (List<?>) message.get("content");
        assertThat(((Map<?, ?>) parts.get(0)).get("type")).isEqualTo("refusal");
        assertThat(((Map<?, ?>) parts.get(1)).get("type")).isEqualTo("output_text");
    }
}
