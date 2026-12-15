package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmStreamChunk;
import com.llmate.provider.openaiwire.OpenAiWireMapper;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import reactor.core.publisher.Flux;

/** Streamed {@code url_citation} annotations on the Responses bridge (LLMate_work-g0c.10). */
class ResponsesStreamAnnotationsTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String SSE = String.join("\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-search-preview\","
                    + "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Today: news.\"},\"finish_reason\":null}]}",
            "",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-search-preview\","
                    + "\"choices\":[{\"index\":0,\"delta\":{\"annotations\":[{\"type\":\"url_citation\",\"url_citation\":"
                    + "{\"end_index\":11,\"start_index\":0,\"title\":\"News\",\"url\":\"https://example.com/news\"}}]},"
                    + "\"finish_reason\":null}]}",
            "",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-search-preview\","
                    + "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}",
            "",
            "data: [DONE]",
            "");

    @Test
    void annotationsInStreamDeltasAreEmittedAndKeptOnTheFinalText() throws Exception {
        // the frames go through the wire client's chunk mapper, as a wire deployment's stream does
        List<LlmStreamChunk> chunks = new java.util.ArrayList<>();
        for (String line : SSE.split("\n")) {
            if (line.startsWith("data: {")) {
                chunks.add(OpenAiWireMapper.streamChunk(parse(line.substring("data: ".length())), "wire", "gpt-4o-search-preview", "c1"));
            }
        }
        assertThat(chunks.get(1).getAnnotations()).hasSize(1);

        List<Map<String, Object>> events = OpenAiResponsesController.sse(Flux.fromIterable(chunks),
                new HashMap<>(Map.of("model", "gpt-4o-search-preview")), "gpt-4o-search-preview", "resp_1", (resp, answer) -> { })
                .map(e -> parse(e.data())).collectList().block();

        List<String> types = events.stream().map(e -> (String) e.get("type")).toList();
        assertThat(types).containsSubsequence("response.output_text.delta", "response.output_text.annotation.added",
                "response.output_text.done", "response.completed");
        Map<String, Object> added = events.get(types.indexOf("response.output_text.annotation.added"));
        assertThat(added.get("annotation_index")).isEqualTo(0);
        assertThat(added.get("content_index")).isEqualTo(0);
        assertThat(added.get("annotation")).isEqualTo(Map.of("type", "url_citation", "start_index", 0, "end_index", 11,
                "url", "https://example.com/news", "title", "News"));

        Map<String, Object> donePart = castMap((Map<?, ?>) events.get(types.indexOf("response.content_part.done")).get("part"));
        assertThat(donePart.get("annotations")).isEqualTo(List.of(added.get("annotation")));

        Map<String, Object> completed = castMap((Map<?, ?>) events.get(types.size() - 1).get("response"));
        Map<String, Object> message = castMap((Map<?, ?>) ((List<?>) completed.get("output")).get(0));
        Map<String, Object> text = castMap((Map<?, ?>) ((List<?>) message.get("content")).get(0));
        assertThat(text.get("text")).isEqualTo("Today: news.");
        assertThat(text.get("annotations")).isEqualTo(List.of(added.get("annotation")));
    }

    @Test
    void chunkWithoutAnnotationsEmitsNoAnnotationEvent() {
        List<Map<String, Object>> events = OpenAiResponsesController.sse(
                Flux.just(LlmStreamChunk.builder().id("x").model("m").deltaContent("hi").build(),
                        LlmStreamChunk.builder().id("x").model("m").finished(true).build()),
                new HashMap<>(Map.of("model", "m")), "m", "resp_1", (resp, answer) -> { })
                .map(e -> parse(e.data())).collectList().block();

        assertThat(events.stream().map(e -> (String) e.get("type")))
                .doesNotContain("response.output_text.annotation.added");
    }

    private static Map<String, Object> parse(String data) {
        try {
            return JSON.readValue(data, new com.fasterxml.jackson.core.type.TypeReference<Map<String, Object>>() { });
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> castMap(Map<?, ?> m) {
        return (Map<String, Object>) m;
    }
}
