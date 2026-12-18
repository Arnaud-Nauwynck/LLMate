package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.codeinterpreter.CodeInterpreterService;
import com.llmate.codeinterpreter.CodeSandbox;
import com.llmate.model.*;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.openai.OpenAiResponsesController;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.routing.ResponsesCodeInterpreterToolTest.FakeSandbox;
import com.llmate.routing.RouterTestSupport.Rig;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CopyOnWriteArrayList;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.test.web.servlet.ResultActions;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** The Responses hosted shell tool (environment container_auto / container_reference) run in the sandbox (LLMate_work-3lh.18). */
class ResponsesHostedShellTest {

    /** The model calls {@code shell} with the given arguments once, then answers. */
    static final class Adapter implements LlmProviderAdapter {
        final List<LlmChatRequest> requests = new CopyOnWriteArrayList<>();
        String arguments = "{\"commands\":[\"ls\",\"cat a.txt\"]}";

        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.CHAT); }
        @Override public LlmChatResponse chat(LlmChatRequest r) {
            requests.add(r);
            boolean withTool = r.getTools() != null && !r.getTools().isEmpty();
            long results = r.getMessages().stream().filter(m -> m.getRole() == MessageRole.TOOL).count();
            LlmMessage m = withTool && results < 1
                    ? new LlmMessage(MessageRole.ASSISTANT, "", List.of(new LlmToolCall("call_1", "shell", arguments)), null, null)
                    : LlmMessage.assistant("Done.");
            return LlmChatResponse.builder().id("c").provider("a").model(r.getModel())
                    .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason(m.hasToolCalls() ? "tool_calls" : "stop").build()))
                    .build();
        }
    }

    private final Adapter adapter = new Adapter();
    private final FakeSandbox sandbox = new FakeSandbox();
    private final Rig rig = new Rig().build();
    private CodeInterpreterService service;

    private MockMvc mvc() {
        rig.registry = new com.llmate.provider.ProviderRegistry(List.of(adapter));
        rig.router = new LlmRouter(rig.registry, rig.props);
        rig.gateway = new com.llmate.gateway.LlmGateway(rig.router, rig.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), rig.props, new RetryPolicy(rig.props), RoutingMetrics.none(),
                rig.sleeps::add, () -> 0.0);
        var controller = new OpenAiResponsesController(rig.gateway);
        rig.props.getCodeInterpreter().setEnabled(true);
        rig.props.getCodeInterpreter().setBackend("fake");
        service = new CodeInterpreterService(rig.props, List.of(sandbox), () -> 1_000_000L, false);
        controller.setCodeInterpreter(service);
        return MockMvcBuilders.standaloneSetup(controller).setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static final String BODY = "{\"model\":\"a/chat\",\"input\":\"list files\",\"tools\":[{\"type\":\"shell\","
            + "\"environment\":%s}]%s}";

    private static ResultActions run(MockMvc m, String body) throws Exception {
        MvcResult res = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(body))
                .andExpect(request().asyncStarted()).andReturn();
        return m.perform(asyncDispatch(res));
    }

    @Test
    void runsTheCommandsInTheContainerAndReportsShellItems() throws Exception {
        run(mvc(), BODY.formatted("{\"type\":\"container_auto\",\"memory_limit\":\"4g\"}", "")).andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].type").value("shell_call"))
                .andExpect(jsonPath("$.output[0].call_id").value("call_1"))
                .andExpect(jsonPath("$.output[0].action.commands[1]").value("cat a.txt"))
                .andExpect(jsonPath("$.output[0].environment.type").value("container_reference"))
                .andExpect(jsonPath("$.output[0].environment.container_id").value("cntr_0_4g"))
                .andExpect(jsonPath("$.output[1].type").value("shell_call_output"))
                .andExpect(jsonPath("$.output[1].status").value("completed"))
                .andExpect(jsonPath("$.output[1].output[0].stdout").value("ran ls\n"))
                .andExpect(jsonPath("$.output[1].output[1].outcome.type").value("exit"))
                .andExpect(jsonPath("$.output[1].output[1].outcome.exit_code").value(0))
                .andExpect(jsonPath("$.output[2].type").value("message"))
                .andExpect(jsonPath("$.output.length()").value(3));
        assertThat(sandbox.shells).containsExactly("ls", "cat a.txt");
        assertThat(sandbox.lastMaxOutput).isEqualTo(16000);
        // the model read the transcript of the commands as the function result
        assertThat(adapter.requests.get(1).getMessages()).anySatisfy(msg -> {
            assertThat(msg.getRole()).isEqualTo(MessageRole.TOOL);
            assertThat(msg.getContent()).isEqualTo("$ ls\nran ls\n[exit code 0]\n$ cat a.txt\nran cat a.txt\n[exit code 0]");
        });
        assertThat(service.liveContainers()).isEqualTo(1);
    }

    @Test
    void timeoutAndOutputLimitFollowTheModelWithinTheGatewayCaps() throws Exception {
        adapter.arguments = "{\"commands\":[\"sleep 99\"],\"timeout_ms\":2500,\"max_output_length\":200000}";
        sandbox.shellAnswer = c -> new CodeSandbox.CommandResult("", "", null, true);
        run(mvc(), BODY.formatted("{\"type\":\"container_auto\"}", "")).andExpect(status().isOk())
                .andExpect(jsonPath("$.output[1].status").value("incomplete"))
                .andExpect(jsonPath("$.output[1].output[0].outcome.type").value("timeout"));
        assertThat(sandbox.lastShellTimeout.toSeconds()).isEqualTo(3);
        assertThat(sandbox.lastMaxOutput).isEqualTo(16000);
        assertThat(adapter.requests.get(1).getMessages()).anySatisfy(msg -> assertThat(msg.getContent())
                .isEqualTo("$ sleep 99\n[timed out after 3 seconds]"));
    }

    @Test
    void containerReferenceReusesTheOwnersContainer() throws Exception {
        MockMvc m = mvc();
        String id = service.create(CodeInterpreterService.ANONYMOUS, null);
        run(m, BODY.formatted("{\"type\":\"container_reference\",\"container_id\":\"" + id + "\"}", "")).andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].environment.container_id").value(id));
        assertThat(sandbox.created).hasSize(1);
        run(m, BODY.formatted("{\"type\":\"container_reference\",\"container_id\":\"cntr_nope\"}", "")).andExpect(status().isNotFound());
    }

    @Test
    void filesTheCommandsWriteAreRecordedAsContainerFiles() throws Exception {
        sandbox.shellWrites = java.util.Map.of("/mnt/data/report.txt", new byte[] {1, 2, 3});
        MockMvc m = mvc();
        run(m, BODY.formatted("{\"type\":\"container_auto\"}", "")).andExpect(status().isOk());
        String id = sandbox.created.get(0);
        assertThat(service.filesByPath(id)).containsKey("/mnt/data/report.txt");
        assertThat(service.filesByPath(id).get("/mnt/data/report.txt").bytes()).isEqualTo(3);
    }

    @Test
    void networkPolicyAndSkillsAreRefused() throws Exception {
        MockMvc m = mvc();
        run(m, BODY.formatted("{\"type\":\"container_auto\",\"network_policy\":{\"type\":\"allowlist\",\"allowed_domains\":[\"x.org\"]}}", ""))
                .andExpect(status().isBadRequest());
        run(m, BODY.formatted("{\"type\":\"container_auto\",\"skills\":[{\"type\":\"skill_reference\",\"skill_id\":\"s\"}]}", ""))
                .andExpect(status().isBadRequest());
    }

    @Test
    void shellAndCodeInterpreterShareOneContainer() throws Exception {
        String body = "{\"model\":\"a/chat\",\"input\":\"x\",\"tools\":[{\"type\":\"code_interpreter\",\"container\":{\"type\":\"auto\"}},"
                + "{\"type\":\"shell\",\"environment\":{\"type\":\"container_auto\"}}]}";
        run(mvc(), body).andExpect(status().isOk()).andExpect(jsonPath("$.output[0].type").value("shell_call"))
                .andExpect(jsonPath("$.output[0].environment.container_id").value("cntr_0_1g"));
        assertThat(sandbox.created).hasSize(1);
    }

    @Test
    void aLocalShellStaysTheClients() throws Exception {
        MockMvc m = mvc();
        run(m, BODY.formatted("{\"type\":\"local\"}", "")).andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].type").value("shell_call"))
                .andExpect(jsonPath("$.output[0].environment.type").value("local"));
        assertThat(sandbox.shells).isEmpty();
        assertThat(sandbox.created).isEmpty();
    }

    @Test
    @SuppressWarnings("unchecked")
    void streamReplaysTheItems() throws Exception {
        var controller = new OpenAiResponsesController(mvcGateway());
        controller.setCodeInterpreter(service);
        var events = controller.responses(new java.util.LinkedHashMap<>(new com.fasterxml.jackson.databind.ObjectMapper()
                .readValue(BODY.formatted("{\"type\":\"container_auto\"}", ",\"stream\":true"), java.util.Map.class)), java.util.Map.of())
                .block();
        @SuppressWarnings("unchecked")
        var flux = (reactor.core.publisher.Flux<org.springframework.http.codec.ServerSentEvent<String>>) ((org.springframework.http.ResponseEntity<Object>) events).getBody();
        String all = String.join("\n", flux.map(e -> e.event() + " " + e.data()).collectList().block());
        assertThat(all).contains("shell_call_output").contains("response.completed");
    }

    private com.llmate.gateway.LlmGateway mvcGateway() {
        mvc();
        return rig.gateway;
    }
}
