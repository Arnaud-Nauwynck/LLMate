package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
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
import com.llmate.routing.RouterTestSupport.Rig;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CopyOnWriteArrayList;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.test.web.servlet.ResultActions;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** The Responses code_interpreter tool on a model no wire deployment serves: run in the sandbox (LLMate_work-3lh.5.1). */
class ResponsesCodeInterpreterToolTest {

    /** A sandbox that records what it is asked and answers canned results. */
    static final class FakeSandbox implements CodeSandbox {
        final List<String> created = new CopyOnWriteArrayList<>();
        final List<String> destroyed = new CopyOnWriteArrayList<>();
        final List<String> codes = new CopyOnWriteArrayList<>();
        ExecResult result = new ExecResult("4\n", List.of(), null, false);
        /** Wall-clock milliseconds one execution takes (advances the test clock). */
        long execMs;
        java.util.concurrent.atomic.AtomicLong clock;

        @Override public String name() { return "fake"; }
        @Override public String create(String memoryLimit) {
            String id = "cntr_" + created.size() + "_" + memoryLimit;
            created.add(id);
            return id;
        }
        /** Files of each container (path to bytes). */
        final java.util.Map<String, java.util.Map<String, byte[]>> files = new java.util.concurrent.ConcurrentHashMap<>();
        /** Files every execution writes (path to bytes), reported in its result. */
        java.util.Map<String, byte[]> writes = java.util.Map.of();

        @Override public ExecResult exec(String containerId, String code, Duration timeout) {
            codes.add(code);
            if (clock != null) {
                clock.addAndGet(execMs);
            }
            if (writes.isEmpty()) {
                return result;
            }
            List<FileInfo> written = new ArrayList<>();
            writes.forEach((p, b) -> {
                files.computeIfAbsent(containerId, k -> new java.util.concurrent.ConcurrentSkipListMap<>()).put(p, b);
                written.add(new FileInfo(p, b.length));
            });
            return new ExecResult(result.logs(), result.pngImages(), result.error(), result.timedOut(), written);
        }
        /** Shell commands asked for, and what each answers (default: its text as stdout, exit code 0). */
        final List<String> shells = new CopyOnWriteArrayList<>();
        java.util.function.Function<String, CommandResult> shellAnswer = c -> new CommandResult("ran " + c + "\n", "", 0, false);
        int lastMaxOutput;
        Duration lastShellTimeout;

        /** Files every shell call writes (path to bytes), reported in its result. */
        java.util.Map<String, byte[]> shellWrites = java.util.Map.of();

        @Override public ShellResult shell(String containerId, List<String> commands, Duration timeout, int maxOutput) {
            shells.addAll(commands);
            lastMaxOutput = maxOutput;
            lastShellTimeout = timeout;
            List<FileInfo> written = new ArrayList<>();
            shellWrites.forEach((p, b) -> {
                files.computeIfAbsent(containerId, k -> new java.util.concurrent.ConcurrentSkipListMap<>()).put(p, b);
                written.add(new FileInfo(p, b.length));
            });
            return new ShellResult(commands.stream().map(shellAnswer).toList(), written);
        }
        @Override public void destroy(String containerId) { destroyed.add(containerId); files.remove(containerId); }
        @Override public List<FileInfo> listFiles(String id) {
            return files.getOrDefault(id, java.util.Map.of()).entrySet().stream()
                    .map(e -> new FileInfo(e.getKey(), e.getValue().length)).toList();
        }
        @Override public void writeFile(String id, String path, byte[] data) {
            files.computeIfAbsent(id, k -> new java.util.concurrent.ConcurrentSkipListMap<>()).put(path, data);
        }
        @Override public byte[] readFile(String id, String path) { return files.getOrDefault(id, java.util.Map.of()).get(path); }
        @Override public void deleteFile(String id, String path) { files.getOrDefault(id, new java.util.HashMap<>()).remove(path); }
    }

    /** With the tool, the model runs code until {@code callsBeforeAnswer} results came back; then (or without tools) it answers. */
    static final class Adapter implements LlmProviderAdapter {
        final List<LlmChatRequest> requests = new CopyOnWriteArrayList<>();
        int callsBeforeAnswer = 1;

        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.CHAT); }
        @Override public LlmChatResponse chat(LlmChatRequest r) {
            requests.add(r);
            boolean withTool = r.getTools() != null && !r.getTools().isEmpty();
            long results = r.getMessages().stream().filter(m -> m.getRole() == MessageRole.TOOL).count();
            LlmMessage m = withTool && results < callsBeforeAnswer
                    ? new LlmMessage(MessageRole.ASSISTANT, "", List.of(new LlmToolCall("call_" + results, "llmate_python",
                            "{\"code\":\"print(2+2)\"}")), null, null)
                    : LlmMessage.assistant("The answer is 4.");
            return LlmChatResponse.builder().id("c").provider("a").model(r.getModel())
                    .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason(m.hasToolCalls() ? "tool_calls" : "stop").build()))
                    .build();
        }
    }

    private final Adapter adapter = new Adapter();
    private final FakeSandbox sandbox = new FakeSandbox();
    private final Rig rig = new Rig().build();
    private final java.util.concurrent.atomic.AtomicLong clock = new java.util.concurrent.atomic.AtomicLong(1_000_000);
    private CodeInterpreterService service;
    private com.llmate.gateway.LlmGateway gatewaySpy;

    private MockMvc mvc(boolean enabled) {
        rig.registry = new com.llmate.provider.ProviderRegistry(List.of(adapter));
        rig.router = new LlmRouter(rig.registry, rig.props);
        rig.gateway = new com.llmate.gateway.LlmGateway(rig.router, rig.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), rig.props, new RetryPolicy(rig.props), RoutingMetrics.none(),
                rig.sleeps::add, () -> 0.0);
        gatewaySpy = org.mockito.Mockito.spy(rig.gateway);
        var controller = new OpenAiResponsesController(gatewaySpy);
        if (enabled) {
            rig.props.getCodeInterpreter().setEnabled(true);
            rig.props.getCodeInterpreter().setBackend("fake");
            sandbox.clock = clock;
            service = new CodeInterpreterService(rig.props, List.of(sandbox), clock::get, false);
            controller.setCodeInterpreter(service);
        }
        return MockMvcBuilders.standaloneSetup(controller).setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static final String BODY = "{\"model\":\"a/chat\",\"input\":\"what is 2+2?\",\"tools\":[{\"type\":\"code_interpreter\","
            + "\"container\":%s}]%s}";

    private static ResultActions run(MockMvc m, String body) throws Exception {
        return run(m, body, null);
    }

    /** {@code key}: the Authorization header (the container owner), or none. */
    private static ResultActions run(MockMvc m, String body, String key) throws Exception {
        var req = post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(body);
        if (key != null) {
            req.header("Authorization", "Bearer " + key);
        }
        MvcResult res = m.perform(req).andExpect(request().asyncStarted()).andReturn();
        return m.perform(asyncDispatch(res));
    }

    @Test
    void runsTheCodeInTheSandboxAndAnswers() throws Exception {
        run(mvc(true), BODY.formatted("{\"type\":\"auto\"}", "")).andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].type").value("code_interpreter_call"))
                .andExpect(jsonPath("$.output[0].status").value("completed"))
                .andExpect(jsonPath("$.output[0].code").value("print(2+2)"))
                .andExpect(jsonPath("$.output[0].container_id").value("cntr_0_1g"))
                .andExpect(jsonPath("$.output[0].outputs").doesNotExist())
                .andExpect(jsonPath("$.output[1].type").value("message"))
                .andExpect(jsonPath("$.output[1].content[0].text").value("The answer is 4."))
                .andExpect(jsonPath("$.output.length()").value(2));
        assertThat(sandbox.codes).containsExactly("print(2+2)");
        // the container outlives the response (reusable until it expires) and its price is spend of the answering deployment
        assertThat(sandbox.destroyed).isEmpty();
        assertThat(service.liveContainers()).isEqualTo(1);
        org.mockito.Mockito.verify(gatewaySpy).recordSpendOfServed(org.mockito.ArgumentMatchers.anyString(),
                org.mockito.ArgumentMatchers.eq(0.03));
        // the model saw the tool as a function and the sandbox's logs as its result
        assertThat(adapter.requests.get(0).getTools()).anySatisfy(t -> assertThat(t.toString()).contains("llmate_python"));
        assertThat(adapter.requests.get(1).getMessages()).anySatisfy(msg -> {
            assertThat(msg.getRole()).isEqualTo(MessageRole.TOOL);
            assertThat(msg.getContent()).isEqualTo("4\n");
        });
    }

    @Test
    void outputsWithIncludeCarryLogsErrorsAndImages() throws Exception {
        sandbox.result = new CodeSandbox.ExecResult("partial\n", List.of("iVBO"), "ZeroDivisionError: division by zero", false);
        run(mvc(true), BODY.formatted("{\"type\":\"auto\",\"memory_limit\":\"4g\"}", ",\"include\":[\"code_interpreter_call.outputs\"]"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].container_id").value("cntr_0_4g"))
                .andExpect(jsonPath("$.output[0].outputs[0].type").value("logs"))
                .andExpect(jsonPath("$.output[0].outputs[0].logs").value("partial\nZeroDivisionError: division by zero"))
                .andExpect(jsonPath("$.output[0].outputs[1].type").value("image"))
                .andExpect(jsonPath("$.output[0].outputs[1].url").value("data:image/png;base64,iVBO"));
        assertThat(adapter.requests.get(1).getMessages()).anySatisfy(msg -> assertThat(msg.getContent())
                .isEqualTo("partial\nError: ZeroDivisionError: division by zero\n[1 image(s) displayed to the user]"));
    }

    @Test
    void maxToolCallsStopsTheLoopAndAsksForTheAnswerWithoutTheTool() throws Exception {
        adapter.callsBeforeAnswer = 5;
        run(mvc(true), BODY.formatted("{\"type\":\"auto\"}", ",\"max_tool_calls\":2")).andExpect(status().isOk())
                .andExpect(jsonPath("$.output.length()").value(3))
                .andExpect(jsonPath("$.output[2].content[0].text").value("The answer is 4."));
        assertThat(sandbox.codes).hasSize(2);
        assertThat(sandbox.created).hasSize(1);
        assertThat(adapter.requests.get(adapter.requests.size() - 1).getTools()).isNullOrEmpty();
    }

    @Test
    void timedOutRunIsIncomplete() throws Exception {
        sandbox.result = new CodeSandbox.ExecResult("", List.of(), null, true);
        run(mvc(true), BODY.formatted("{\"type\":\"auto\"}", "")).andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].status").value("incomplete"));
        assertThat(adapter.requests.get(1).getMessages()).anySatisfy(msg -> assertThat(msg.getContent())
                .isEqualTo("Execution stopped after 60 seconds."));
        // the executor ends after a timeout: the container is gone
        assertThat(sandbox.destroyed).containsExactly("cntr_0_1g");
        assertThat(service.liveContainers()).isZero();
    }

    @Test
    void aContainerIsReusedByItsOwnerOnlyAndOthersGet404() throws Exception {
        MockMvc m = mvc(true);
        run(m, BODY.formatted("{\"type\":\"auto\",\"memory_limit\":\"4g\"}", ""), "key-a").andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].container_id").value("cntr_0_4g"));
        run(m, BODY.formatted("\"cntr_0_4g\"", ""), "key-a").andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].container_id").value("cntr_0_4g"));
        assertThat(sandbox.created).containsExactly("cntr_0_4g");
        assertThat(sandbox.codes).hasSize(2);
        for (String other : new String[] {"key-b", null}) {
            run(m, BODY.formatted("\"cntr_0_4g\"", ""), other).andExpect(status().isNotFound())
                    .andExpect(jsonPath("$.error.param").value("tools"));
        }
        run(m, BODY.formatted("\"cntr_unknown\"", ""), "key-a").andExpect(status().isNotFound());
        assertThat(sandbox.codes).hasSize(2);
    }

    @Test
    void idleAndOldContainersExpire() throws Exception {
        MockMvc m = mvc(true);
        run(m, BODY.formatted("{\"type\":\"auto\"}", ""), "k").andExpect(status().isOk());
        clock.addAndGet(1_199_000);
        assertThat(service.reap()).isZero();
        run(m, BODY.formatted("\"cntr_0_1g\"", ""), "k").andExpect(status().isOk());   // used: idle time starts again
        clock.addAndGet(1_199_000);
        assertThat(service.reap()).isZero();
        clock.addAndGet(1_000);
        assertThat(service.reap()).isEqualTo(1);
        assertThat(sandbox.destroyed).containsExactly("cntr_0_1g");
        run(m, BODY.formatted("\"cntr_0_1g\"", ""), "k").andExpect(status().isNotFound());

        // max lifetime, however busy
        rig.props.getCodeInterpreter().setMaxLifetimeSeconds(1800);
        run(m, BODY.formatted("{\"type\":\"auto\"}", ""), "k").andExpect(status().isOk());
        for (int i = 0; i < 3; i++) {
            clock.addAndGet(600_000);
            service.reap();
        }
        assertThat(sandbox.destroyed).containsExactly("cntr_0_1g", "cntr_1_1g");
    }

    @Test
    void containerCapsPerKeyAndGlobalAreA429() throws Exception {
        rig.props.getCodeInterpreter().setMaxContainersPerKey(1);
        rig.props.getCodeInterpreter().setMaxContainers(2);
        MockMvc m = mvc(true);
        run(m, BODY.formatted("{\"type\":\"auto\"}", ""), "a").andExpect(status().isOk());
        run(m, BODY.formatted("{\"type\":\"auto\"}", ""), "a").andExpect(status().isTooManyRequests())
                .andExpect(jsonPath("$.error.message").value(org.hamcrest.Matchers.containsString("API key")));
        run(m, BODY.formatted("\"cntr_0_1g\"", ""), "a").andExpect(status().isOk());       // reusing is fine
        run(m, BODY.formatted("{\"type\":\"auto\"}", ""), "b").andExpect(status().isOk());
        run(m, BODY.formatted("{\"type\":\"auto\"}", ""), "c").andExpect(status().isTooManyRequests())
                .andExpect(jsonPath("$.error.message").value(org.hamcrest.Matchers.containsString("gateway")));
        assertThat(service.liveContainers()).isEqualTo(2);
    }

    @Test
    void sandboxSecondsPerMinuteIsA429UntilTheMinutePassed() throws Exception {
        rig.props.getCodeInterpreter().setSandboxSecondsPerMinute(60);
        sandbox.execMs = 40_000;
        MockMvc m = mvc(true);
        run(m, BODY.formatted("{\"type\":\"auto\"}", ""), "a").andExpect(status().isOk());
        run(m, BODY.formatted("\"cntr_0_1g\"", ""), "a").andExpect(status().isOk());
        run(m, BODY.formatted("\"cntr_0_1g\"", ""), "a").andExpect(status().isTooManyRequests());
        run(m, BODY.formatted("{\"type\":\"auto\"}", ""), "b").andExpect(status().isOk());   // per key
        clock.addAndGet(61_000);
        run(m, BODY.formatted("\"cntr_0_1g\"", ""), "a").andExpect(status().isOk());
    }

    @Test
    void disabledIsStillRefused() throws Exception {
        run(mvc(false), BODY.formatted("{\"type\":\"auto\"}", "")).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("tools"));
        assertThat(adapter.requests).isEmpty();
    }

    @Test
    void refusesWhatTheSandboxDoesNotOffer() throws Exception {
        MockMvc m = mvc(true);
        for (String container : List.of("{\"type\":\"auto\",\"file_ids\":[\"file-1\"]}",
                "{\"type\":\"auto\",\"network_policy\":{\"type\":\"allowlist\",\"allowed_domains\":[\"pypi.org\"]}}",
                "{\"type\":\"auto\",\"memory_limit\":\"16g\"}")) {
            run(m, BODY.formatted(container, "")).andExpect(status().isBadRequest())
                    .andExpect(jsonPath("$.error.param").value("tools"));
        }
        assertThat(sandbox.created).isEmpty();
        assertThat(adapter.requests).isEmpty();
    }

    @Test
    void serviceNeedsItsBackendAndCutsLongOutput() {
        rig.props.getCodeInterpreter().setBackend("kubernetes");
        assertThatThrownBy(() -> new CodeInterpreterService(rig.props, List.of(sandbox), clock::get, false))
                .isInstanceOf(IllegalStateException.class).hasMessageContaining("kubernetes");
        rig.props.getCodeInterpreter().setBackend("fake");
        rig.props.getCodeInterpreter().setMaxOutputChars(3);
        rig.props.getCodeInterpreter().setMaxImages(1);
        sandbox.result = new CodeSandbox.ExecResult("abcdef", new ArrayList<>(List.of("i1", "i2")), null, false);
        var r = new CodeInterpreterService(rig.props, List.of(sandbox), clock::get, false).exec("c", "x");
        assertThat(r.logs()).startsWith("abc\n[output truncated");
        assertThat(r.pngImages()).containsExactly("i1");
    }
}
