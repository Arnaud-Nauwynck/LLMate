package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.config.LlmateProperties;
import com.llmate.programs.ProgramService;
import com.llmate.routing.RouterTestSupportAccess;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** {@code programmatic_tool_calling} run by LLMate: program / program_output items, callers, resume (LLMate_work-3lh.22). */
class ResponsesProgrammaticToolCallingTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String TOOLS = "\"tools\":[{\"type\":\"programmatic_tool_calling\"},"
            + "{\"type\":\"function\",\"name\":\"get_weather\",\"description\":\"Weather\",\"allowed_callers\":[\"programmatic\"],"
            + "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}]";

    private static MockMvc mvc(RouterTestSupportAccess.Fixture f) {
        OpenAiResponsesController c = new OpenAiResponsesController(f.gateway());
        c.setPrograms(new ProgramService(new LlmateProperties()));
        return MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static JsonNode call(MockMvc m, String json, int status) throws Exception {
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(json))
                .andExpect(request().asyncStarted()).andReturn();
        var res = m.perform(asyncDispatch(started)).andReturn().getResponse();
        assertThat(res.getStatus()).as(res.getContentAsString()).isEqualTo(status);
        return JSON.readTree(res.getContentAsString());
    }

    private static String run(String code) throws Exception {
        return JSON.writeValueAsString(Map.of("code", code));
    }

    @Test
    void theToolIsTheFunctionRunProgramAndAProgramOnlyToolIsHiddenFromTheModel() {
        Map<String, Object> body = Map.of("model", "m", "input", "hi", "tools", List.of(Map.of("type", "programmatic_tool_calling"),
                Map.of("type", "function", "name", "get_weather", "allowed_callers", List.of("programmatic")),
                Map.of("type", "function", "name", "now")));
        @SuppressWarnings("unchecked")
        List<Map<String, Object>> tools = (List<Map<String, Object>>) OpenAiResponsesController.toChatBody(body, List.of()).get("tools");
        assertThat(tools.stream().map(t -> (Object) ((Map<?, ?>) t.get("function")).get("name")).toList()).containsExactly("run_program", "now");
        assertThat(((Map<?, ?>) tools.get(0).get("function")).get("description").toString()).contains("tools.get_weather");
    }

    @Test
    void aProgramWithoutToolCallsEndsInTheSameResponse() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program", run("console.log('hi'); return 1 + 2;"), "It is 3.");
        JsonNode r = call(mvc(f), "{\"model\":\"a/m\",\"input\":\"1+2?\"," + TOOLS + "}", 200);
        assertThat(r.at("/output/0/type").asText()).isEqualTo("program");
        assertThat(r.at("/output/0/code").asText()).contains("1 + 2");
        assertThat(r.at("/output/0/fingerprint").asText()).startsWith("pfp_");
        assertThat(r.at("/output/1/type").asText()).isEqualTo("program_output");
        assertThat(r.at("/output/1/call_id").asText()).isEqualTo(r.at("/output/0/call_id").asText());
        assertThat(r.at("/output/1/result").asText()).startsWith("3").contains("hi");
        assertThat(r.at("/output/1/status").asText()).isEqualTo("completed");
        assertThat(r.at("/output/2/content/0/text").asText()).isEqualTo("It is 3.");
        assertThat(f.callCount()).isEqualTo(2);
    }

    @Test
    void aProgramThatCallsAClientToolWaitsForItAndResumesFromPreviousResponseId() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program",
                run("const w = await tools.get_weather({city: 'Paris'}); return w + '!';"), "Sunny in Paris.");
        MockMvc m = mvc(f);
        JsonNode first = call(m, "{\"model\":\"a/m\",\"input\":\"weather?\"," + TOOLS + "}", 200);
        assertThat(first.at("/output/0/type").asText()).isEqualTo("program");
        assertThat(first.at("/output/1/type").asText()).isEqualTo("function_call");
        assertThat(first.at("/output/1/name").asText()).isEqualTo("get_weather");
        assertThat(first.at("/output/1/arguments").asText()).isEqualTo("{\"city\":\"Paris\"}");
        assertThat(first.at("/output/1/caller/type").asText()).isEqualTo("program");
        assertThat(first.at("/output/1/caller/caller_id").asText()).isEqualTo(first.at("/output/0/call_id").asText());
        assertThat(first.path("output").size()).isEqualTo(2);
        assertThat(f.callCount()).isEqualTo(1);

        String answer = "{\"model\":\"a/m\",\"previous_response_id\":\"" + first.get("id").asText() + "\"," + TOOLS
                + ",\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"" + first.at("/output/1/call_id").asText()
                + "\",\"output\":\"sunny\"}]}";
        JsonNode second = call(m, answer, 200);
        assertThat(second.at("/output/0/type").asText()).isEqualTo("program_output");
        assertThat(second.at("/output/0/result").asText()).isEqualTo("sunny!");
        assertThat(second.at("/output/1/content/0/text").asText()).isEqualTo("Sunny in Paris.");
        // the model read the result of its run_program call, not the program's own call
        String sent = f.lastRequest().getMessages().toString();
        assertThat(sent).contains("sunny!").contains("run_program");
        assertThat(f.lastRequest().getMessages().stream().filter(x -> x.getRole().name().equals("TOOL")).count()).isEqualTo(1);
    }

    @Test
    void theWholeTurnSentBackResumesTheProgramToo() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program",
                run("const a = await tools.get_weather({city: 'Paris'}); return a;"), "ok");
        MockMvc m = mvc(f);
        JsonNode first = call(m, "{\"model\":\"a/m\",\"input\":\"weather?\",\"store\":false," + TOOLS + "}", 200);
        String turn = "[{\"role\":\"user\",\"content\":\"weather?\"}," + first.at("/output/0") + "," + first.at("/output/1")
                + ",{\"type\":\"function_call_output\",\"call_id\":\"" + first.at("/output/1/call_id").asText() + "\",\"output\":\"rain\"}]";
        JsonNode second = call(m, "{\"model\":\"a/m\",\"store\":false," + TOOLS + ",\"input\":" + turn + "}", 200);
        assertThat(second.at("/output/0/type").asText()).isEqualTo("program_output");
        assertThat(second.at("/output/0/result").asText()).isEqualTo("rain");
    }

    @Test
    void aProgramWithTwoCallsInSequenceWaitsTwice() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program",
                run("const a = await tools.get_weather({city: 'A'}); const b = await tools.get_weather({city: 'B'}); return '' + a + b;"), "ok");
        MockMvc m = mvc(f);
        JsonNode first = call(m, "{\"model\":\"a/m\",\"input\":\"x\"," + TOOLS + "}", 200);
        JsonNode second = call(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + first.get("id").asText() + "\"," + TOOLS
                + ",\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"" + first.at("/output/1/call_id").asText()
                + "\",\"output\":\"1\"}]}", 200);
        // still waiting: only the new call, no new program item
        assertThat(second.path("output").size()).isEqualTo(1);
        assertThat(second.at("/output/0/type").asText()).isEqualTo("function_call");
        assertThat(second.at("/output/0/arguments").asText()).isEqualTo("{\"city\":\"B\"}");
        assertThat(f.callCount()).isEqualTo(1);
        JsonNode third = call(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + second.get("id").asText() + "\"," + TOOLS
                + ",\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"" + second.at("/output/0/call_id").asText()
                + "\",\"output\":\"2\"}]}", 200);
        assertThat(third.at("/output/0/type").asText()).isEqualTo("program_output");
        assertThat(third.at("/output/0/result").asText()).isEqualTo("12");
        assertThat(third.at("/output/1/type").asText()).isEqualTo("message");
    }

    @Test
    void aTamperedProgramIsRefused() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program",
                run("return await tools.get_weather({city: 'A'});"), "ok");
        MockMvc m = mvc(f);
        JsonNode first = call(m, "{\"model\":\"a/m\",\"input\":\"x\",\"store\":false," + TOOLS + "}", 200);
        String program = first.at("/output/0").toString().replace("get_weather({city: 'A'})", "get_weather({city: 'evil'})");
        String turn = "[{\"role\":\"user\",\"content\":\"x\"}," + program + "," + first.at("/output/1")
                + ",{\"type\":\"function_call_output\",\"call_id\":\"" + first.at("/output/1/call_id").asText() + "\",\"output\":\"1\"}]";
        JsonNode err = call(m, "{\"model\":\"a/m\",\"store\":false," + TOOLS + ",\"input\":" + turn + "}", 400);
        assertThat(err.toString()).contains("fingerprint");
    }

    @Test
    void aProgramThatFailsEndsIncompleteAndTheModelReadsTheError() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program", run("throw new Error('boom');"), "sorry");
        JsonNode r = call(mvc(f), "{\"model\":\"a/m\",\"input\":\"x\"," + TOOLS + "}", 200);
        assertThat(r.at("/output/1/status").asText()).isEqualTo("incomplete");
        assertThat(r.at("/output/1/result").asText()).contains("boom");
        assertThat(r.at("/output/2/content/0/text").asText()).isEqualTo("sorry");
    }

    @Test
    void withoutTheEmulationTheToolIsRefused() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "ok");
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        call(m, "{\"model\":\"a/m\",\"input\":\"x\"," + TOOLS + "}", 400);
    }

    @Test
    void aConversationResumesTheProgramToo() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program",
                run("return await tools.get_weather({city: 'A'});"), "Done.");
        var conversations = new ConversationStore();
        var conv = conversations.create(Map.of(), List.of());
        OpenAiResponsesController c = new OpenAiResponsesController(f.gateway(), new ResponseStore(), conversations);
        c.setPrograms(new ProgramService(new LlmateProperties()));
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
        JsonNode first = call(m, "{\"model\":\"a/m\",\"conversation\":\"" + conv.id() + "\",\"input\":\"x\"," + TOOLS + "}", 200);
        JsonNode second = call(m, "{\"model\":\"a/m\",\"conversation\":\"" + conv.id() + "\"," + TOOLS
                + ",\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"" + first.at("/output/1/call_id").asText()
                + "\",\"output\":\"hail\"}]}", 200);
        assertThat(second.at("/output/0/result").asText()).isEqualTo("hail");
        assertThat(second.at("/output/1/content/0/text").asText()).isEqualTo("Done.");
    }

    @Test
    @SuppressWarnings("unchecked")
    void streamingReplaysTheItems() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program", run("return 7;"), "Seven.");
        OpenAiResponsesController c = new OpenAiResponsesController(f.gateway());
        c.setPrograms(new ProgramService(new LlmateProperties()));
        Map<String, Object> body = JSON.readValue("{\"model\":\"a/m\",\"stream\":true,\"input\":\"x\"," + TOOLS + "}", Map.class);
        var entity = c.responses(body, Map.of()).block();
        List<String> sse = ((reactor.core.publisher.Flux<org.springframework.http.codec.ServerSentEvent<String>>) entity.getBody())
                .map(e -> e.data()).collectList().block();
        String all = String.join("\n", sse);
        assertThat(all).contains("\"type\":\"program\"").contains("\"type\":\"program_output\"").contains("response.completed");
    }

    @Test
    void aProgramCallsTheHostedWebSearchInline() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program",
                run("const r = await tools.web_search({query: 'capital france'}); return r;"), "Paris.");
        var cfg = new LlmateProperties.WebSearchConfig();
        cfg.setBackend("tavily");
        cfg.setApiKey("k");
        var search = new com.llmate.websearch.WebSearchService(cfg, (method, url, headers, body) ->
                "{\"results\":[{\"url\":\"https://news.example.com/a\",\"title\":\"News A\",\"content\":\"Paris is the capital.\"}]}");
        OpenAiResponsesController c = new OpenAiResponsesController(f.gateway());
        c.setPrograms(new ProgramService(new LlmateProperties()));
        c.setWebSearch(search);
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
        JsonNode r = call(m, "{\"model\":\"a/m\",\"input\":\"x\",\"tools\":[{\"type\":\"programmatic_tool_calling\"},{\"type\":\"web_search\"}]}", 200);
        assertThat(r.at("/output/0/type").asText()).isEqualTo("program");
        assertThat(r.at("/output/1/type").asText()).isEqualTo("program_output");
        assertThat(r.at("/output/1/result").asText()).contains("Paris is the capital");
        assertThat(r.at("/output/2/content/0/text").asText()).isEqualTo("Paris.");
        // the model gets run_program, not a search of its own
        assertThat(f.lastRequest().getTools().toString()).contains("run_program");
    }

    @Test
    void aFailedImageIsRecordedAndReplayedAsAnErrorNotRetried() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "run_program",
                run("const i = await tools.image_generation({prompt: 'a red cat'}); const w = await tools.get_weather({city: 'Paris'});"
                        + " const j = await tools.image_generation({prompt: 'a blue dog'}); return i + '|' + w + '|' + j;"), "Done.");
        MockMvc m = mvc(f);
        String tools = TOOLS.replace("]", ",{\"type\":\"image_generation\"}]");
        JsonNode first = call(m, "{\"model\":\"a/m\",\"input\":\"x\"," + tools + "}", 200);
        assertThat(first.at("/output/0/type").asText()).isEqualTo("program");
        // the picture is a call of the program (recorded), then the client tool it waits for
        assertThat(first.at("/output/1/type").asText()).isEqualTo("image_generation_call");
        assertThat(first.at("/output/1/caller/caller_id").asText()).isEqualTo(first.at("/output/0/call_id").asText());
        assertThat(first.at("/output/2/type").asText()).isEqualTo("function_call");
        assertThat(first.path("output").size()).isEqualTo(3);
        // the model got run_program only, not the image tool
        assertThat(f.lastRequest().getTools().toString()).contains("run_program").doesNotContain("llmate_image_generation");

        String answer = "{\"model\":\"a/m\",\"previous_response_id\":\"" + first.get("id").asText() + "\"," + tools
                + ",\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"" + first.at("/output/2/call_id").asText()
                + "\",\"output\":\"sunny\"}]}";
        JsonNode second = call(m, answer, 200);
                assertThat(second.at("/output/0/type").asText()).isEqualTo("image_generation_call");
        assertThat(second.at("/output/1/type").asText()).isEqualTo("program_output");
        // no image provider here: both draws fail, are recorded as failed items, and the program reads the error
        assertThat(second.at("/output/0/status").asText()).isEqualTo("failed");
        assertThat(first.at("/output/1/status").asText()).isEqualTo("failed");
        assertThat(second.at("/output/1/result").asText()).startsWith("Error: the image could not be generated").contains("|sunny|");
        assertThat(second.at("/output/2/content/0/text").asText()).isEqualTo("Done.");
    }
}
