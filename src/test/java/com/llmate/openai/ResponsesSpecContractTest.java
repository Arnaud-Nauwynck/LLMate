package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmStreamChunk;
import com.llmate.model.LlmToolCall;
import com.llmate.routing.RouterTestSupportAccess;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Assumptions;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import reactor.core.publisher.Flux;

/**
 * Contract (LLMate_work-1od.1): what {@code /v1/responses} emits validates against the full JSON schemas of the OpenAI
 * spec: the blocking body against {@code Response}, and every streamed event against {@code ResponseStreamEvent}.
 * A drift in a field name, type or required key fails here.
 */
class ResponsesSpecContractTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    @BeforeAll
    static void needTheCopiedSpecs() {
        Assumptions.assumeTrue(OpenApiExamples.available(), "openai-spec not copied into src/test/resources");
    }

    private static void assertValid(String schema, JsonNode instance) {
        JsonNode patched = withKnownGaps(instance);
        assertThat(OpenApiSchemaValidator.validate("responses", schema, patched)).as("%s: %s", schema, patched).isEmpty();
    }

    private static void assertEvent(JsonNode event) {
        JsonNode patched = withKnownGaps(event);
        assertThat(OpenApiSchemaValidator.validateMember("responses", "ResponseStreamEvent", patched))
                .as("ResponseStreamEvent: %s", patched).isEmpty();
    }

    /**
     * Fills the spec-required fields LLMate does not emit yet, so the rest of the schema stays enforced. Each gap has a
     * bead and a disabled test below; remove the patch with the fix.
     */
    private static JsonNode withKnownGaps(JsonNode node) {
        JsonNode copy = node.deepCopy();
        patch(copy);
        return copy;
    }

    private static void patch(JsonNode n) {
        // no known gaps left to fill
        n.forEach(ResponsesSpecContractTest::patch);
    }

    @Test
    void responseCarriesAccessPrograms() {
        var events = stream(Flux.just(LlmStreamChunk.builder().id("x").model("m").finished(true).build()));
        assertThat(events.get(0).path("response").has("access_programs")).isTrue();
    }

    @Test
    void usageCarriesCacheWriteTokens() {
        var events = stream(Flux.just(LlmStreamChunk.done("x", "p", "m", new com.llmate.model.LlmUsage(10, 2, 12, 3, 4, 0))));
        JsonNode done = events.get(events.size() - 1);
        assertThat(done.path("response").path("usage").path("input_tokens_details").path("cache_write_tokens").asInt()).isEqualTo(4);
    }

    @Test
    void outputTextPartCarriesLogprobs() {
        var events = stream(Flux.just(LlmStreamChunk.builder().id("x").model("m").deltaContent("a").build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).build()));
        JsonNode done = events.stream().filter(e -> e.path("type").asText().equals("response.content_part.done"))
                .findFirst().orElseThrow();
        assertThat(done.path("part").has("logprobs")).isTrue();
    }

    @Test
    void blockingResponseConformsToTheResponseSchema() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "hello");
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"instructions\":\"be brief\",\"input\":\"hi\"}"))
                .andExpect(request().asyncStarted()).andReturn();
        String body = m.perform(asyncDispatch(started)).andReturn().getResponse().getContentAsString();
        assertValid("Response", JSON.readTree(body));
    }

    @Test
    void streamedTextEventsConformToResponseStreamEvent() {
        List<JsonNode> events = stream(Flux.just(
                LlmStreamChunk.builder().id("x").model("m").deltaContent("Hel").build(),
                LlmStreamChunk.builder().id("x").model("m").deltaContent("lo").build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).build()));
        assertThat(types(events)).contains("response.created", "response.output_text.delta", "response.completed");
        events.forEach(ResponsesSpecContractTest::assertEvent);
    }

    @Test
    void streamedFunctionCallEventsConformToResponseStreamEvent() {
        List<JsonNode> events = stream(Flux.just(
                LlmStreamChunk.builder().id("x").model("m").toolCalls(List.of(new LlmToolCall(
                        "call_1", "get_weather", "{\"city\":\"Paris\"}"))).build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).build()));
        assertThat(types(events)).contains("response.output_item.added", "response.completed");
        events.forEach(ResponsesSpecContractTest::assertEvent);
    }

    @Test
    void streamedReasoningRefusalAnnotationAndUsageEventsConform() {
        List<JsonNode> events = stream(Flux.just(
                LlmStreamChunk.builder().id("x").model("m").reasoningDelta("thinking").build(),
                LlmStreamChunk.builder().id("x").model("m").deltaContent("Today: news.").build(),
                LlmStreamChunk.builder().id("x").model("m").annotations(List.of(Map.of("type", "url_citation",
                        "url_citation", Map.of("start_index", 0, "end_index", 5, "title", "News",
                                "url", "https://example.com/")))).build(),
                LlmStreamChunk.builder().id("y").model("m").refusalDelta("I cannot.").build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).finishReason("stop")
                        .usage(new com.llmate.model.LlmUsage(3, 4, 7, 0, 0)).build()));
        assertThat(types(events)).contains("response.reasoning_text.delta", "response.refusal.delta");
        events.forEach(ResponsesSpecContractTest::assertEvent);
    }

    @Test
    void streamedAudioEventsConformToResponseStreamEvent() {
        List<JsonNode> events = stream(Flux.just(
                LlmStreamChunk.builder().id("x").model("m").audioDelta(Map.of("id", "audio_1", "data", "UklGRg==", "transcript", "Hi")).build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).finishReason("stop").build()));
        assertThat(types(events)).contains("response.audio.delta", "response.audio.transcript.delta",
                "response.audio.transcript.done", "response.audio.done", "response.completed");
        events.forEach(ResponsesSpecContractTest::assertEvent);
    }

    @Test
    void replayedImageGenerationCallEventsConform() {
        Map<String, Object> item = new HashMap<>();
        item.put("id", "ig_1");
        item.put("type", "image_generation_call");
        item.put("status", "completed");
        item.put("result", "iVBORw0KGgo=");
        item.put("output_format", "png");
        item.put("background", "opaque");
        item.put("quality", "medium");
        item.put("size", "1024x1024");
        item.put("revised_prompt", "a cat");
        List<JsonNode> events = replayed(item);
        assertThat(types(events)).containsSubsequence("response.output_item.added", "response.image_generation_call.in_progress",
                "response.image_generation_call.generating", "response.image_generation_call.completed",
                "response.output_item.done");
        events.forEach(ResponsesSpecContractTest::assertEvent);
    }

    @Test
    void replayedCodeInterpreterCallEventsConform() {
        Map<String, Object> item = new HashMap<>();
        item.put("id", "ci_1");
        item.put("type", "code_interpreter_call");
        item.put("status", "completed");
        item.put("code", "print(2 + 2)");
        item.put("container_id", "cntr_1");
        item.put("outputs", List.of(Map.of("type", "logs", "logs", "4\n")));
        List<JsonNode> events = replayed(item);
        assertThat(types(events)).containsSubsequence("response.output_item.added",
                "response.code_interpreter_call.in_progress", "response.code_interpreter_call_code.delta",
                "response.code_interpreter_call_code.done", "response.code_interpreter_call.interpreting",
                "response.code_interpreter_call.completed", "response.output_item.done");
        JsonNode added = events.stream().filter(e -> e.path("type").asText().equals("response.output_item.added")).findFirst().orElseThrow();
        assertThat(added.path("item").path("status").asText()).isEqualTo("in_progress");
        assertThat(added.path("item").path("code").asText()).isEmpty();
        assertThat(events.stream().filter(e -> e.path("type").asText().equals("response.code_interpreter_call_code.done"))
                .findFirst().orElseThrow().path("code").asText()).isEqualTo("print(2 + 2)");
        events.forEach(ResponsesSpecContractTest::assertEvent);
    }

    @Test
    void replayedToolSearchCallEventsConform() {
        Map<String, Object> item = new HashMap<>();
        item.put("id", "tsc_1");
        item.put("type", "tool_search_call");
        item.put("call_id", "call_1");
        item.put("execution", "client");
        item.put("arguments", Map.of("query", "weather"));
        item.put("status", "completed");
        List<JsonNode> events = replayed(item);
        assertThat(types(events)).containsSubsequence("response.output_item.added", "response.output_item.done");
        events.forEach(ResponsesSpecContractTest::assertEvent);
    }

    @Test
    void replayedServerToolSearchOutputEventsConform() {
        Map<String, Object> item = new HashMap<>();
        item.put("id", "tso_1");
        item.put("type", "tool_search_output");
        item.put("call_id", "call_1");
        item.put("execution", "server");
        item.put("tools", List.of(Map.of("type", "function", "name", "get_weather", "description", "w",
                "parameters", Map.of("type", "object", "properties", Map.of()), "strict", false, "defer_loading", true)));
        item.put("status", "completed");
        List<JsonNode> events = replayed(item);
        assertThat(types(events)).containsSubsequence("response.output_item.added", "response.output_item.done");
        events.forEach(ResponsesSpecContractTest::assertEvent);
    }

    private static List<JsonNode> replayed(Map<String, Object> item) {
        Map<String, Object> resp = new HashMap<>();
        resp.put("id", "resp_1");
        resp.put("object", "response");
        resp.put("access_programs", null);
        resp.put("model", "m");
        resp.put("status", "completed");
        resp.put("created_at", 1);
        resp.put("output", List.of(item));
        resp.put("tools", List.of());
        resp.put("tool_choice", "auto");
        resp.put("parallel_tool_calls", true);
        resp.put("metadata", Map.of());
        resp.put("store", true);
        resp.put("truncation", "disabled");
        resp.put("text", Map.of("format", Map.of("type", "text")));
        resp.put("instructions", "");
        resp.put("temperature", 1);
        resp.put("top_p", 1);
        resp.put("error", null);
        resp.put("incomplete_details", null);
        resp.put("usage", null);
        return OpenAiResponsesController.replayEvents(resp).stream()
                .map(e -> { try { return JSON.readTree(e.data()); } catch (Exception ex) { throw new IllegalStateException(ex); } })
                .toList();
    }

    private static List<String> types(List<JsonNode> events) {
        return events.stream().map(e -> e.path("type").asText()).toList();
    }

    private static List<JsonNode> stream(Flux<LlmStreamChunk> chunks) {
        List<JsonNode> out = new ArrayList<>();
        OpenAiResponsesController.sse(chunks, new HashMap<>(Map.of("model", "m")), "m", "resp_1", (resp, answer) -> { })
                .map(e -> e.data()).collectList().block().forEach(d -> {
                    try {
                        out.add(JSON.readTree(d));
                    } catch (Exception ex) {
                        throw new IllegalStateException(ex);
                    }
                });
        return out;
    }
}
