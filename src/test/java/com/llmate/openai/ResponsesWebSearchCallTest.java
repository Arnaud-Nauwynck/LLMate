package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmChatResponse;
import com.llmate.model.LlmChoice;
import com.llmate.model.LlmMessage;
import com.llmate.model.LlmStreamChunk;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.springframework.http.codec.ServerSentEvent;
import reactor.core.publisher.Flux;

/** A bridged web_search is reported as a {@code web_search_call} item before the answer, blocking and streamed. */
class ResponsesWebSearchCallTest {

    private static final Map<String, Object> WEB_SEARCH = Map.of("type", "web_search");
    private static final Map<String, Object> CITATION = Map.of("type", "url_citation",
            "url_citation", Map.of("url", "https://example.com/a", "title", "A", "start_index", 0, "end_index", 5));

    private static LlmChatResponse answer(List<Map<String, Object>> annotations) {
        LlmMessage m = LlmMessage.assistant("Hello");
        m.setAnnotations(annotations);
        return LlmChatResponse.builder().id("x").model("m")
                .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason("stop").build())).build();
    }

    @Test
    void noWebSearchItemWithoutTheTool() {
        Map<String, Object> body = Map.of("tools", List.of(Map.of("type", "function", "name", "f")));
        assertThat(OpenAiResponsesController.webSearchItems(body, answer(List.of(CITATION)))).isEmpty();
    }

    @Test
    void blockingWebSearchPutsCompletedItemBeforeMessageWithoutSourcesByDefault() {
        Map<String, Object> body = Map.of("tools", List.of(WEB_SEARCH));
        List<Map<String, Object>> items = OpenAiResponsesController.webSearchItems(body, answer(List.of(CITATION)));

        assertThat(items).hasSize(1);
        assertThat(items.get(0)).containsEntry("type", "web_search_call").containsEntry("status", "completed")
                .containsEntry("action", Map.of("type", "search"));
        assertThat((String) items.get(0).get("id")).startsWith("ws_");
    }

    @Test
    void sourcesAreTheDistinctCitationUrlsWhenIncluded() {
        Map<String, Object> body = Map.of("tools", List.of(WEB_SEARCH),
                "include", List.of("web_search_call.action.sources"));
        List<Map<String, Object>> annotations = List.of(CITATION, CITATION);

        List<Map<String, Object>> items = OpenAiResponsesController.webSearchItems(body, answer(annotations));

        assertThat(items.get(0).get("action")).isEqualTo(Map.of("type", "search",
                "sources", List.of(Map.of("type", "url", "url", "https://example.com/a"))));
    }

    @Test
    void streamedWebSearchEmitsCallEventsBeforeTheAnswerAtNextIndex() {
        Map<String, Object> req = Map.of("tools", List.of(WEB_SEARCH), "input", "hi");
        Flux<LlmStreamChunk> chunks = Flux.just(
                new LlmStreamChunk("s", "p", "m", "Hel", false, null, null),
                new LlmStreamChunk("s", "p", "m", "lo", true, null, null, null, "stop"));

        List<ServerSentEvent<String>> events = OpenAiResponsesController.webSearchSse(chunks, req, "m", "resp_1",
                (resp, msg) -> { }).collectList().block();

        List<String> types = new ArrayList<>();
        for (ServerSentEvent<String> e : events) {
            types.add(e.event());
        }
        assertThat(types).containsSubsequence("response.created", "response.in_progress",
                "response.output_item.added", "response.web_search_call.in_progress",
                "response.web_search_call.searching", "response.web_search_call.completed",
                "response.output_item.done", "response.output_text.delta", "response.completed");
        // the answer's message is at output index 1, after the web_search_call at 0
        assertThat(events.stream().filter(e -> "response.output_text.delta".equals(e.event())).findFirst().orElseThrow().data())
                .contains("\"output_index\":1");
    }
}
