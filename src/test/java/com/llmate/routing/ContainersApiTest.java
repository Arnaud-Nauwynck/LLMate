package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.content;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.codeinterpreter.CodeInterpreterService;
import com.llmate.model.*;
import com.llmate.openai.OpenAiContainersController;
import com.llmate.openai.OpenAiController;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.openai.OpenAiFileFetcher;
import com.llmate.openai.OpenAiPassthroughController;
import com.llmate.openai.OpenAiResponsesController;
import com.llmate.openai.WireIdAffinity;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.routing.ResponsesCodeInterpreterToolTest.FakeSandbox;
import com.llmate.routing.RouterTestSupport.Rig;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.test.web.servlet.ResultActions;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/**
 * The containers API ({@code /v1/containers} and its files) on the code_interpreter sandbox, {@code file_ids} and
 * {@code container_file_citation} in {@code /v1/responses} (LLMate_work-3lh.5.4).
 */
class ContainersApiTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    /** Runs one llmate_python call, then answers naming the file the code wrote; records the tools it was given. */
    static final class Adapter implements LlmProviderAdapter {
        final List<LlmChatRequest> requests = new CopyOnWriteArrayList<>();
        String answer = "Saved it to [out.csv](sandbox:/mnt/data/out.csv).";

        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.CHAT); }
        @Override public LlmChatResponse chat(LlmChatRequest r) {
            requests.add(r);
            boolean withTool = r.getTools() != null && !r.getTools().isEmpty();
            boolean ran = r.getMessages().stream().anyMatch(m -> m.getRole() == MessageRole.TOOL);
            LlmMessage m = withTool && !ran
                    ? new LlmMessage(MessageRole.ASSISTANT, "", List.of(new LlmToolCall("call_0", "llmate_python",
                            "{\"code\":\"df.to_csv('/mnt/data/out.csv')\"}")), null, null)
                    : LlmMessage.assistant(answer);
            return LlmChatResponse.builder().id("c").provider("a").model(r.getModel())
                    .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason(m.hasToolCalls() ? "tool_calls" : "stop").build()))
                    .build();
        }
    }

    private final Adapter adapter = new Adapter();
    private final FakeSandbox sandbox = new FakeSandbox();
    private final Rig rig = new Rig().build();
    private final AtomicLong clock = new AtomicLong(1_000_000_000L);
    private final Map<String, OpenAiFileFetcher.Fetched> uploaded = new java.util.HashMap<>();
    private OpenAiPassthroughController passthrough;
    private CodeInterpreterService service;
    private com.llmate.gateway.LlmGateway gatewaySpy;

    private MockMvc mvc() {
        rig.registry = new com.llmate.provider.ProviderRegistry(List.of(adapter));
        rig.router = new LlmRouter(rig.registry, rig.props);
        rig.gateway = new com.llmate.gateway.LlmGateway(rig.router, rig.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), rig.props, new RetryPolicy(rig.props), RoutingMetrics.none(),
                rig.sleeps::add, () -> 0.0);
        rig.props.getCodeInterpreter().setEnabled(true);
        rig.props.getCodeInterpreter().setBackend("fake");
        sandbox.clock = clock;
        service = new CodeInterpreterService(rig.props, List.of(sandbox), clock::get, false);
        // the files of /v1/files as an openai-passthrough deployment would return them
        OpenAiFileFetcher fetcher = new OpenAiFileFetcher(rig.gateway, rig.props, new WireIdAffinity()) {
            @Override
            public Fetched fetch(String fileId, long maxBytes, String param) {
                Fetched f = uploaded.get(fileId);
                if (f == null) {
                    throw new OpenAiController.OpenAiNotFound("No file found with id '" + fileId + "'.", param);
                }
                return f;
            }
        };
        gatewaySpy = org.mockito.Mockito.spy(rig.gateway);
        var responses = new OpenAiResponsesController(gatewaySpy);
        responses.setCodeInterpreter(service);
        responses.setFileFetcher(fetcher);
        var beans = new org.springframework.beans.factory.support.StaticListableBeanFactory();
        if (passthrough != null) {
            beans.addBean("passthrough", passthrough);
        }
        var containers = new OpenAiContainersController(service, fetcher, beans.getBeanProvider(OpenAiPassthroughController.class),
                rig.props, new WireIdAffinity());
        return MockMvcBuilders.standaloneSetup(containers, responses).setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static <B extends org.springframework.test.web.servlet.request.AbstractMockHttpServletRequestBuilder<B>> B as(
            B b, String key) {
        return key == null ? b : b.header("Authorization", "Bearer " + key);
    }

    private static String create(MockMvc m, String key, String body) throws Exception {
        String out = m.perform(as(post("/v1/containers"), key).contentType(MediaType.APPLICATION_JSON).content(body))
                .andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
        return JSON.readTree(out).path("id").asText();
    }

    @Test
    void createsListsGetsAndDeletesContainersOfTheirOwnerOnly() throws Exception {
        MockMvc m = mvc();
        m.perform(as(post("/v1/containers"), "a").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"name\":\"analysis\",\"memory_limit\":\"4g\",\"expires_after\":{\"anchor\":\"last_active_at\",\"minutes\":5}}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("container"))
                .andExpect(jsonPath("$.id").value("cntr_0_4g"))
                .andExpect(jsonPath("$.name").value("analysis"))
                .andExpect(jsonPath("$.status").value("running"))
                .andExpect(jsonPath("$.memory_limit").value("4g"))
                .andExpect(jsonPath("$.created_at").value(1_000_000))
                .andExpect(jsonPath("$.expires_after.anchor").value("last_active_at"))
                .andExpect(jsonPath("$.expires_after.minutes").value(5))
                .andExpect(jsonPath("$.network_policy.type").value("disabled"));
        clock.addAndGet(1000);
        String second = create(m, "a", "{\"name\":\"two\"}");
        create(m, "b", "{\"name\":\"theirs\"}");

        m.perform(as(get("/v1/containers"), "a")).andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("list"))
                .andExpect(jsonPath("$.data.length()").value(2))
                .andExpect(jsonPath("$.data[0].id").value(second))          // newest first
                .andExpect(jsonPath("$.data[0].expires_after.minutes").value(20))
                .andExpect(jsonPath("$.has_more").value(false));
        m.perform(as(get("/v1/containers?order=asc&limit=1"), "a"))
                .andExpect(jsonPath("$.data[0].id").value("cntr_0_4g")).andExpect(jsonPath("$.has_more").value(true));
        m.perform(as(get("/v1/containers/cntr_0_4g"), "a")).andExpect(status().isOk()).andExpect(jsonPath("$.name").value("analysis"));
        m.perform(as(get("/v1/containers/cntr_0_4g"), "b")).andExpect(status().isNotFound());
        m.perform(as(delete("/v1/containers/cntr_0_4g"), "b")).andExpect(status().isNotFound());
        m.perform(as(delete("/v1/containers/cntr_0_4g"), "a")).andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("container.deleted")).andExpect(jsonPath("$.deleted").value(true));
        assertThat(sandbox.destroyed).containsExactly("cntr_0_4g");
        m.perform(as(get("/v1/containers/cntr_0_4g"), "a")).andExpect(status().isNotFound());

        // its own idle timeout: 5 minutes unused and it is gone, the 20-minute one lives on
        String quick = create(m, "a", "{\"name\":\"q\",\"expires_after\":{\"anchor\":\"last_active_at\",\"minutes\":1}}");
        clock.addAndGet(61_000);
        assertThat(service.reap()).isEqualTo(1);
        assertThat(sandbox.destroyed).contains(quick).doesNotContain(second);
    }

    @Test
    void refusesBadCreations() throws Exception {
        MockMvc m = mvc();
        for (String body : List.of("{}", "{\"name\":\"x\",\"memory_limit\":\"64g\"}",
                "{\"name\":\"x\",\"expires_after\":{\"anchor\":\"created_at\",\"minutes\":5}}",
                "{\"name\":\"x\",\"expires_after\":{\"minutes\":61}}",
                "{\"name\":\"x\",\"network_policy\":{\"type\":\"allowlist\"}}", "{\"name\":\"x\",\"skills\":[{\"type\":\"skill_reference\"}]}")) {
            m.perform(as(post("/v1/containers"), "a").contentType(MediaType.APPLICATION_JSON).content(body))
                    .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.type").value("invalid_request_error"));
        }
        m.perform(as(post("/v1/containers"), "a").contentType(MediaType.APPLICATION_JSON)
                .content("{\"name\":\"x\",\"file_ids\":[\"file-missing\"]}")).andExpect(status().isNotFound());
        assertThat(sandbox.created).isEmpty();
    }

    @Test
    void filesInAndOut() throws Exception {
        MockMvc m = mvc();
        uploaded.put("file-1", new OpenAiFileFetcher.Fetched("data.csv", "a,b\n1,2\n".getBytes(StandardCharsets.UTF_8)));
        String id = create(m, "a", "{\"name\":\"x\",\"file_ids\":[\"file-1\"]}");
        assertThat(sandbox.files.get(id)).containsOnlyKeys("/mnt/data/data.csv");

        String up = m.perform(as(multipart("/v1/containers/" + id + "/files")
                        .file(new MockMultipartFile("file", "../../notes.txt", "text/plain", "hello".getBytes(StandardCharsets.UTF_8))), "a"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("container.file"))
                .andExpect(jsonPath("$.container_id").value(id))
                .andExpect(jsonPath("$.path").value("/mnt/data/notes.txt"))       // the name only: no way out of /mnt/data
                .andExpect(jsonPath("$.bytes").value(5))
                .andExpect(jsonPath("$.source").value("user"))
                .andReturn().getResponse().getContentAsString();
        String notes = JSON.readTree(up).path("id").asText();
        assertThat(notes).startsWith("cfile_");
        m.perform(as(post("/v1/containers/" + id + "/files"), "a").contentType(MediaType.APPLICATION_JSON).content("{\"file_id\":\"file-1\"}"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.path").value("/mnt/data/data.csv"));

        // the code wrote a file: listed as the assistant's
        sandbox.writeFile(id, "/mnt/data/plot.png", new byte[] {1, 2, 3});
        String list = m.perform(as(get("/v1/containers/" + id + "/files?order=asc"), "a")).andExpect(status().isOk())
                .andExpect(jsonPath("$.data.length()").value(3))
                .andReturn().getResponse().getContentAsString();
        var plot = java.util.stream.StreamSupport.stream(JSON.readTree(list).path("data").spliterator(), false)
                .filter(f -> f.path("path").asText().equals("/mnt/data/plot.png")).findFirst().orElseThrow();
        assertThat(plot.path("source").asText()).isEqualTo("assistant");
        assertThat(plot.path("bytes").asLong()).isEqualTo(3);

        m.perform(as(get("/v1/containers/" + id + "/files/" + notes), "a")).andExpect(status().isOk())
                .andExpect(jsonPath("$.path").value("/mnt/data/notes.txt"));
        m.perform(as(get("/v1/containers/" + id + "/files/" + notes + "/content"), "a")).andExpect(status().isOk())
                .andExpect(content().bytes("hello".getBytes(StandardCharsets.UTF_8)))
                .andExpect(header().string("Content-Disposition", org.hamcrest.Matchers.containsString("notes.txt")));
        m.perform(as(get("/v1/containers/" + id + "/files/" + notes + "/content"), "b")).andExpect(status().isNotFound());
        m.perform(as(get("/v1/containers/" + id + "/files/cfile_nope"), "a")).andExpect(status().isNotFound())
                .andExpect(jsonPath("$.error.param").value("file_id"));
        m.perform(as(delete("/v1/containers/" + id + "/files/" + notes), "a")).andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("container.file.deleted"));
        assertThat(sandbox.files.get(id)).doesNotContainKey("/mnt/data/notes.txt");

        // a file removed by the code drops out of the list
        sandbox.deleteFile(id, "/mnt/data/plot.png");
        m.perform(as(get("/v1/containers/" + id + "/files"), "a")).andExpect(jsonPath("$.data.length()").value(1));

        // too large
        rig.props.getCodeInterpreter().setMaxFileBytes(4);
        m.perform(as(multipart("/v1/containers/" + id + "/files")
                .file(new MockMultipartFile("file", "big.bin", null, new byte[5])), "a")).andExpect(status().isBadRequest());
    }

    private static ResultActions respond(MockMvc m, String body, String key) throws Exception {
        MvcResult res = m.perform(as(post("/v1/responses"), key).contentType(MediaType.APPLICATION_JSON).content(body))
                .andExpect(request().asyncStarted()).andReturn();
        return m.perform(asyncDispatch(res));
    }

    @Test
    void responsesCopyFileIdsInTellTheModelAndCiteTheFilesTheCodeWrote() throws Exception {
        MockMvc m = mvc();
        uploaded.put("file-1", new OpenAiFileFetcher.Fetched("data.csv", "a,b\n1,2\n".getBytes(StandardCharsets.UTF_8)));
        sandbox.writes = Map.of("/mnt/data/out.csv", "x\n".getBytes(StandardCharsets.UTF_8));
        String out = respond(m, "{\"model\":\"a/chat\",\"input\":\"clean it\",\"tools\":[{\"type\":\"code_interpreter\","
                + "\"container\":{\"type\":\"auto\",\"file_ids\":[\"file-1\"]}}]}", "a")
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].type").value("code_interpreter_call"))
                .andExpect(jsonPath("$.output[1].content[0].annotations[0].type").value("container_file_citation"))
                .andExpect(jsonPath("$.output[1].content[0].annotations[0].filename").value("out.csv"))
                .andExpect(jsonPath("$.output[1].content[0].annotations[0].start_index").value(22))
                .andExpect(jsonPath("$.output[1].content[0].annotations[0].end_index").value(22 + "sandbox:/mnt/data/out.csv".length()))
                .andReturn().getResponse().getContentAsString();
        var a = JSON.readTree(out).path("output").path(1).path("content").path(0).path("annotations").path(0);
        String container = a.path("container_id").asText();
        assertThat(container).isEqualTo(JSON.readTree(out).path("output").path(0).path("container_id").asText());
        assertThat(sandbox.files.get(container)).containsKeys("/mnt/data/data.csv", "/mnt/data/out.csv");
        // the model was told which files the container holds
        assertThat(adapter.requests.get(0).getTools().toString()).contains("/mnt/data/data.csv (8 bytes)");

        // the cited file is readable through the containers API
        m.perform(as(get("/v1/containers/" + container + "/files/" + a.path("file_id").asText() + "/content"), "a"))
                .andExpect(status().isOk()).andExpect(content().bytes("x\n".getBytes(StandardCharsets.UTF_8)));
        m.perform(as(get("/v1/containers/" + container + "/files/" + a.path("file_id").asText()), "a"))
                .andExpect(jsonPath("$.source").value("assistant"));

        // an answer that does not name the file: no citation
        adapter.answer = "Done.";
        respond(m, "{\"model\":\"a/chat\",\"input\":\"again\",\"tools\":[{\"type\":\"code_interpreter\",\"container\":\""
                + container + "\"}]}", "a").andExpect(status().isOk())
                .andExpect(jsonPath("$.output[1].content[0].annotations").isEmpty());
        // an unknown file id fails before anything runs
        int before = adapter.requests.size();
        respond(m, "{\"model\":\"a/chat\",\"input\":\"x\",\"tools\":[{\"type\":\"code_interpreter\","
                + "\"container\":{\"type\":\"auto\",\"file_ids\":[\"file-nope\"]}}]}", "a").andExpect(status().isNotFound());
        assertThat(adapter.requests).hasSize(before);
    }

    @Test
    void anUnknownIdIsForwardedWhenAPassthroughDeploymentCanServeIt() throws Exception {
        MockMvc m = mvc();
        m.perform(as(get("/v1/containers/cntr_openai"), "a")).andExpect(status().isNotFound());   // no passthrough
        passthrough = org.mockito.Mockito.mock(OpenAiPassthroughController.class);
        org.mockito.Mockito.when(passthrough.forward(org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any()))
                .thenReturn(ResponseEntity.ok().contentType(MediaType.APPLICATION_JSON)
                        .body("{\"id\":\"cntr_openai\",\"object\":\"container\"}".getBytes(StandardCharsets.UTF_8)));
        rig.props.getOpenaiPassthrough().setDefaultModel("openai/gpt");
        m = mvc();
        m.perform(as(get("/v1/containers/cntr_openai/files"), "a")).andExpect(status().isOk())
                .andExpect(jsonPath("$.id").value("cntr_openai"));
        String mine = create(m, "a", "{\"name\":\"mine\"}");
        m.perform(as(get("/v1/containers/" + mine), "a")).andExpect(jsonPath("$.name").value("mine"));   // own ids stay here
        org.mockito.Mockito.verify(passthrough, org.mockito.Mockito.times(1))
                .forward(org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any());
    }

    /** A container made with /v1/containers is paid by the first response that runs code in it, once (LLMate_work-hv2). */
    @Test
    void aContainerMadeThroughTheApiIsChargedOnceByTheFirstResponseUsingIt() throws Exception {
        MockMvc m = mvc();
        String id = create(m, "a", "{\"name\":\"x\"}");
        org.mockito.Mockito.verify(gatewaySpy, org.mockito.Mockito.never())
                .recordSpendOfServed(org.mockito.ArgumentMatchers.anyString(), org.mockito.ArgumentMatchers.anyDouble());
        String body = "{\"model\":\"a/chat\",\"input\":\"x\",\"tools\":[{\"type\":\"code_interpreter\",\"container\":\""
                + id + "\"}]}";
        respond(m, body, "a").andExpect(status().isOk()).andExpect(jsonPath("$.output[0].container_id").value(id));
        respond(m, body, "a").andExpect(status().isOk());
        org.mockito.Mockito.verify(gatewaySpy, org.mockito.Mockito.times(1))
                .recordSpendOfServed(org.mockito.ArgumentMatchers.anyString(), org.mockito.ArgumentMatchers.eq(0.03));
        // a container made by a response is charged there, and not again when reused
        String made = respond(m, "{\"model\":\"a/chat\",\"input\":\"x\",\"tools\":[{\"type\":\"code_interpreter\","
                + "\"container\":{\"type\":\"auto\"}}]}", "a").andReturn().getResponse().getContentAsString();
        String second = JSON.readTree(made).path("output").path(0).path("container_id").asText();
        respond(m, body.replace(id, second), "a").andExpect(status().isOk());
        org.mockito.Mockito.verify(gatewaySpy, org.mockito.Mockito.times(2))
                .recordSpendOfServed(org.mockito.ArgumentMatchers.anyString(), org.mockito.ArgumentMatchers.eq(0.03));
    }
}
