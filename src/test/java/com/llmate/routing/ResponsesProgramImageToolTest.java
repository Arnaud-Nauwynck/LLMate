package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.config.LlmateProperties;
import com.llmate.model.*;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.openai.OpenAiResponsesController;
import com.llmate.programs.ProgramService;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.routing.RouterTestSupport.Rig;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** A program calling the hosted image_generation inline: drawn once, recorded as an item, replayed on resume (LLMate_work-322). */
class ResponsesProgramImageToolTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    static final class Adapter implements LlmProviderAdapter {
        final AtomicInteger drawn = new AtomicInteger();
        final List<LlmChatRequest> chats = new ArrayList<>();
        private final String code;

        Adapter(String code) {
            this.code = code;
        }

        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.CHAT, LlmCapability.IMAGE_GENERATION); }
        @Override public LlmChatResponse chat(LlmChatRequest r) {
            chats.add(r);
            boolean writes = r.getTools() != null && r.getTools().toString().contains("run_program")
                    && r.getMessages().stream().noneMatch(m -> m.getRole() == MessageRole.TOOL);
            LlmMessage m = writes
                    ? new LlmMessage(MessageRole.ASSISTANT, "", List.of(new LlmToolCall("call_1", "run_program", code)), null, null)
                    : LlmMessage.assistant("Done.");
            return LlmChatResponse.builder().id("c").provider("a").model(r.getModel())
                    .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason(writes ? "tool_calls" : "stop").build())).build();
        }
        @Override public LlmImageResponse generateImage(LlmImageRequest r) {
            drawn.incrementAndGet();
            return LlmImageResponse.builder().provider("a").model(r.getModel())
                    .images(List.of(new LlmImageResponse.GeneratedImage(null, "QUJD", r.getPrompt()))).build();
        }
    }

    private static final String TOOLS = "\"tools\":[{\"type\":\"programmatic_tool_calling\"},{\"type\":\"image_generation\",\"model\":\"a/img\"},"
            + "{\"type\":\"function\",\"name\":\"get_weather\",\"allowed_callers\":[\"programmatic\"],"
            + "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}]";

    private static JsonNode call(MockMvc m, String json) throws Exception {
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(json))
                .andExpect(request().asyncStarted()).andReturn();
        var res = m.perform(asyncDispatch(started)).andReturn().getResponse();
        assertThat(res.getStatus()).as(res.getContentAsString()).isEqualTo(200);
        return JSON.readTree(res.getContentAsString());
    }

    @Test
    void imagesAreDrawnOnceAndAResumeReplaysThem() throws Exception {
        String code = JSON.writeValueAsString(java.util.Map.of("code",
                "const i = await tools.image_generation({prompt: 'a red cat'}); const w = await tools.get_weather({city: 'Paris'});"
                        + " const j = await tools.image_generation({prompt: 'a blue dog'}); return i + '|' + w + '|' + j;"));
        Adapter adapter = new Adapter(code);
        Rig r = new Rig().build();
        r.registry = new com.llmate.provider.ProviderRegistry(List.of(adapter));
        r.router = new LlmRouter(r.registry, r.props);
        r.gateway = new com.llmate.gateway.LlmGateway(r.router, r.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), r.props, new RetryPolicy(r.props), RoutingMetrics.none(),
                r.sleeps::add, () -> 0.0);
        OpenAiResponsesController c = new OpenAiResponsesController(r.gateway);
        c.setPrograms(new ProgramService(new LlmateProperties()));
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();

        JsonNode first = call(m, "{\"model\":\"a/chat\",\"input\":\"x\"," + TOOLS + "}");
        assertThat(first.at("/output/0/type").asText()).isEqualTo("program");
        assertThat(first.at("/output/1/type").asText()).isEqualTo("image_generation_call");
        assertThat(first.at("/output/1/result").asText()).isEqualTo("QUJD");
        assertThat(first.at("/output/1/caller/caller_id").asText()).isEqualTo(first.at("/output/0/call_id").asText());
        assertThat(first.at("/output/2/type").asText()).isEqualTo("function_call");
        assertThat(first.path("output").size()).isEqualTo(3);
        assertThat(adapter.drawn.get()).isEqualTo(1);
        // the model got run_program only, not an image tool of its own
        assertThat(adapter.chats.get(0).getTools().toString()).contains("run_program").doesNotContain("llmate_image_generation");

        String answer = "{\"model\":\"a/chat\",\"previous_response_id\":\"" + first.get("id").asText() + "\"," + TOOLS
                + ",\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"" + first.at("/output/2/call_id").asText()
                + "\",\"output\":\"sunny\"}]}";
        JsonNode second = call(m, answer);
        // only the second picture is drawn on the resume; the first is replayed from its item
        assertThat(adapter.drawn.get()).isEqualTo(2);
        assertThat(second.at("/output/0/type").asText()).isEqualTo("image_generation_call");
        assertThat(second.at("/output/1/type").asText()).isEqualTo("program_output");
        assertThat(second.at("/output/1/result").asText()).startsWith("Image generated").contains("|sunny|Image generated");
        assertThat(second.at("/output/2/content/0/text").asText()).isEqualTo("Done.");
    }

    @Test
    void codeRunsInOneContainerAndAResumeReplaysItWithoutRunningAgain() throws Exception {
        String code = JSON.writeValueAsString(java.util.Map.of("code",
                "const a = await tools.code_interpreter({code: 'print(1)'}); const w = await tools.get_weather({city: 'Paris'});"
                        + " const b = await tools.code_interpreter({code: 'print(2)'}); return a + '|' + w + '|' + b;"));
        Adapter adapter = new Adapter(code);
        var sandbox = new ResponsesCodeInterpreterToolTest.FakeSandbox();
        Rig r = new Rig().build();
        r.registry = new com.llmate.provider.ProviderRegistry(List.of(adapter));
        r.router = new LlmRouter(r.registry, r.props);
        r.gateway = new com.llmate.gateway.LlmGateway(r.router, r.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), r.props, new RetryPolicy(r.props), RoutingMetrics.none(),
                r.sleeps::add, () -> 0.0);
        r.props.getCodeInterpreter().setEnabled(true);
        r.props.getCodeInterpreter().setBackend("fake");
        OpenAiResponsesController c = new OpenAiResponsesController(r.gateway);
        c.setPrograms(new ProgramService(new LlmateProperties()));
        c.setCodeInterpreter(new com.llmate.codeinterpreter.CodeInterpreterService(r.props, List.of(sandbox), System::currentTimeMillis, false));
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
        String tools = TOOLS.replace("{\"type\":\"image_generation\",\"model\":\"a/img\"}",
                "{\"type\":\"code_interpreter\",\"container\":{\"type\":\"auto\"}}");

        JsonNode first = call(m, "{\"model\":\"a/chat\",\"input\":\"x\"," + tools + "}");
        assertThat(first.at("/output/1/type").asText()).isEqualTo("code_interpreter_call");
        assertThat(first.at("/output/1/code").asText()).isEqualTo("print(1)");
        assertThat(first.at("/output/1/caller/caller_id").asText()).isEqualTo(first.at("/output/0/call_id").asText());
        assertThat(first.at("/output/2/type").asText()).isEqualTo("function_call");
        assertThat(sandbox.codes).containsExactly("print(1)");
        assertThat(adapter.chats.get(0).getTools().toString()).contains("run_program").doesNotContain("llmate_python");

        String answer = "{\"model\":\"a/chat\",\"previous_response_id\":\"" + first.get("id").asText() + "\"," + tools
                + ",\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"" + first.at("/output/2/call_id").asText()
                + "\",\"output\":\"sunny\"}]}";
        JsonNode second = call(m, answer);
        assertThat(sandbox.codes).containsExactly("print(1)", "print(2)");
        assertThat(sandbox.created).hasSize(1);
        assertThat(second.at("/output/0/container_id").asText()).isEqualTo(first.at("/output/1/container_id").asText());
        assertThat(second.at("/output/1/result").asText()).isEqualTo("4|sunny|4");
    }

    private MockMvc codeMvc(Adapter adapter, ResponsesCodeInterpreterToolTest.FakeSandbox sandbox) {
        Rig r = new Rig().build();
        r.registry = new com.llmate.provider.ProviderRegistry(List.of(adapter));
        r.router = new LlmRouter(r.registry, r.props);
        r.gateway = new com.llmate.gateway.LlmGateway(r.router, r.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), r.props, new RetryPolicy(r.props), RoutingMetrics.none(),
                r.sleeps::add, () -> 0.0);
        r.props.getCodeInterpreter().setEnabled(true);
        r.props.getCodeInterpreter().setBackend("fake");
        OpenAiResponsesController c = new OpenAiResponsesController(r.gateway);
        c.setPrograms(new ProgramService(new LlmateProperties()));
        c.setCodeInterpreter(new com.llmate.codeinterpreter.CodeInterpreterService(r.props, List.of(sandbox), System::currentTimeMillis, false));
        return MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    @Test
    void shellSharesTheContainerWithCodeAndIsReplayedOnResume() throws Exception {
        String code = JSON.writeValueAsString(java.util.Map.of("code",
                "const a = await tools.shell({commands: ['ls']}); const w = await tools.get_weather({city: 'Paris'});"
                        + " const b = await tools.code_interpreter({code: 'print(3)'}); return a + '|' + w + '|' + b;"));
        Adapter adapter = new Adapter(code);
        var sandbox = new ResponsesCodeInterpreterToolTest.FakeSandbox();
        MockMvc m = codeMvc(adapter, sandbox);
        String tools = TOOLS.replace("{\"type\":\"image_generation\",\"model\":\"a/img\"}",
                "{\"type\":\"code_interpreter\",\"container\":{\"type\":\"auto\"}},{\"type\":\"shell\",\"environment\":{\"type\":\"container_auto\"}}");
        JsonNode first = call(m, "{\"model\":\"a/chat\",\"input\":\"x\"," + tools + "}");
        assertThat(first.at("/output/1/type").asText()).isEqualTo("shell_call");
        assertThat(first.at("/output/1/caller/caller_id").asText()).isEqualTo(first.at("/output/0/call_id").asText());
        assertThat(first.at("/output/2/type").asText()).isEqualTo("shell_call_output");
        assertThat(first.at("/output/3/type").asText()).isEqualTo("function_call");
        assertThat(sandbox.shells).containsExactly("ls");
        String answer = "{\"model\":\"a/chat\",\"previous_response_id\":\"" + first.get("id").asText() + "\"," + tools
                + ",\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"" + first.at("/output/3/call_id").asText()
                + "\",\"output\":\"sunny\"}]}";
        JsonNode second = call(m, answer);
        assertThat(sandbox.shells).containsExactly("ls");
        assertThat(sandbox.codes).containsExactly("print(3)");
        assertThat(sandbox.created).hasSize(1);
        assertThat(second.at("/output/1/result").asText()).contains("$ ls").contains("|sunny|4");
    }

    @Test
    void toolSearchFindsDeferredToolsInsideAProgram() throws Exception {
        String code = JSON.writeValueAsString(java.util.Map.of("code",
                "const r = await tools.tool_search({query: 'weather'}); return r;"));
        Adapter adapter = new Adapter(code);
        MockMvc m = codeMvc(adapter, new ResponsesCodeInterpreterToolTest.FakeSandbox());
        JsonNode r = call(m, "{\"model\":\"a/chat\",\"input\":\"x\",\"tools\":[{\"type\":\"programmatic_tool_calling\"},"
                + "{\"type\":\"tool_search\"},{\"type\":\"function\",\"name\":\"get_weather\",\"description\":\"weather of a city\","
                + "\"defer_loading\":true,\"allowed_callers\":[\"programmatic\"]}]}");
        assertThat(r.at("/output/1/type").asText()).isEqualTo("tool_search_call");
        assertThat(r.at("/output/1/caller/caller_id").asText()).isEqualTo(r.at("/output/0/call_id").asText());
        assertThat(r.at("/output/2/type").asText()).isEqualTo("tool_search_output");
        assertThat(r.at("/output/3/type").asText()).isEqualTo("program_output");
        assertThat(r.at("/output/3/result").asText()).contains("get_weather");
    }
}
