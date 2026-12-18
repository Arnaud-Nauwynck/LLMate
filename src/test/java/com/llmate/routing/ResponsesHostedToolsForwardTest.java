package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.config.LlmateProperties;
import com.llmate.model.*;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.openai.OpenAiResponsesController;
import com.llmate.openai.ResponseStore;
import com.llmate.openai.ConversationStore;
import com.llmate.openai.WireIdAffinity;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.provider.ProviderClientFactory;
import com.llmate.provider.ProviderRegistry;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** /v1/responses with built-in tools (code_interpreter...) goes raw to an openai-passthrough deployment (R3). */
class ResponsesHostedToolsForwardTest {

    static final class Wire implements LlmProviderAdapter {
        final List<LlmPassthroughRequest> calls = new ArrayList<>();
        final Set<LlmCapability> caps;
        String id = "w";
        String answer = """
            {"id":"resp_up1","object":"response","status":"completed","output":[{"type":"code_interpreter_call"}],
             "usage":{"input_tokens":1000,"output_tokens":500,"total_tokens":1500}}""";
        String events = """
            event: response.created
            data: {"type":"response.created","response":{"id":"resp_up2","status":"in_progress"}}

            event: response.completed
            data: {"type":"response.completed","response":{"id":"resp_up2","status":"completed","usage":{"input_tokens":10,"output_tokens":5}}}

            """;

        Wire(Set<LlmCapability> caps) {
            this.caps = caps;
        }

        @Override public String providerId() { return id; }
        @Override public Set<LlmCapability> capabilities() { return caps; }
        @Override public LlmChatResponse chat(LlmChatRequest r) { throw new UnsupportedOperationException(); }
        @Override public LlmPassthroughResponse passthrough(LlmPassthroughRequest r) {
            calls.add(r);
            if (r.stream()) {
                return new LlmPassthroughResponse(200, "text/event-stream", null,
                        new java.io.ByteArrayInputStream(events.getBytes(StandardCharsets.UTF_8)));
            }
            String body = r.method().equals("POST") && r.path().equals("/responses") ? answer
                    : "{\"id\":\"resp_up1\",\"object\":\"response\",\"read\":\"" + r.method() + " " + r.path() + "\"}";
            return new LlmPassthroughResponse(200, "application/json", body.getBytes(StandardCharsets.UTF_8));
        }
    }

    private static MockMvc mvc(Wire w) {
        return mvc(w, new ConversationStore());
    }

    private static MockMvc mvc(Wire w, ConversationStore conversations) {
        LlmateProperties props = new LlmateProperties();
        var e = new LlmateProperties.ModelEntry();
        e.setName("g");
        e.setModel("gpt-5");
        e.setBaseUrl("http://x");
        props.setModelList(List.of(e));
        ProviderClientFactory factory = new ProviderClientFactory() {
            @Override public String providerType() { return "openai-compatible"; }
            @Override public LlmProviderAdapter create(Deployment d) { w.id = d.id(); return w; }
        };
        ProviderRegistry registry = new ProviderRegistry(List.of());
        DeploymentRegistry dr = new DeploymentRegistry(props, registry, List.of(factory), () -> 0.1);
        LlmRouter router = new LlmRouter(registry, props, dr);
        var gateway = new com.llmate.gateway.LlmGateway(router, registry, List.of(), new com.llmate.memory.LlmChatMemoryService(),
                props, new RetryPolicy(props), RoutingMetrics.none(), d -> { }, () -> 0.0);
        var c = new OpenAiResponsesController(gateway, new ResponseStore(), conversations);
        return MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    @Test
    void newCreateFieldsReachTheWireDeploymentRawAndTheBridgeAcceptsTheHarmlessOnes() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.PASSTHROUGH, LlmCapability.CHAT));
        MockMvc m = mvc(w);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"plot sin(x)","tools":[{"type":"code_interpreter","container":{"type":"auto"}}],
                 "context_management":[{"type":"compaction","compact_threshold":1000}],
                 "prompt_cache_options":{"retention":"24h"},"storage_routing":{"region":"eu"},
                 "stream_options":{"include_obfuscation":false},"background_options":{"completion_window":"2h"}}"""))
                .andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk());
        String sent = new String(w.calls.get(0).body(), StandardCharsets.UTF_8);
        assertThat((Integer) com.jayway.jsonpath.JsonPath.read(sent, "$.context_management[0].compact_threshold")).isEqualTo(1000);
        assertThat((String) com.jayway.jsonpath.JsonPath.read(sent, "$.prompt_cache_options.retention")).isEqualTo("24h");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(sent, "$.storage_routing.region")).isEqualTo("eu");
        assertThat((Boolean) com.jayway.jsonpath.JsonPath.read(sent, "$.stream_options.include_obfuscation")).isFalse();
        assertThat((String) com.jayway.jsonpath.JsonPath.read(sent, "$.background_options.completion_window")).isEqualTo("2h");
    }

    @Test
    void codeInterpreterIsForwardedAndItsIdReadBackUpstream() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.PASSTHROUGH, LlmCapability.CHAT));
        MockMvc m = mvc(w);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"plot sin(x)","tools":[{"type":"code_interpreter","container":{"type":"auto"}}]}"""))
                .andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk())
                .andExpect(jsonPath("$.id").value("resp_up1"))
                .andExpect(jsonPath("$.output[0].type").value("code_interpreter_call"));
        LlmPassthroughRequest c = w.calls.get(0);
        assertThat(c.path()).isEqualTo("/responses");
        assertThat(new String(c.body(), StandardCharsets.UTF_8)).contains("\"model\":\"gpt-5\"", "\"code_interpreter\"");

        m.perform(get("/v1/responses/resp_up1")).andExpect(status().isOk())
                .andExpect(jsonPath("$.read").value("GET /responses/resp_up1"));
        m.perform(get("/v1/responses/resp_up1/input_items?limit=5")).andExpect(status().isOk())
                .andExpect(jsonPath("$.read").value("GET /responses/resp_up1/input_items"));
        assertThat(w.calls.get(2).query()).isEqualTo("limit=5");
        m.perform(delete("/v1/responses/resp_up1")).andExpect(status().isOk())
                .andExpect(jsonPath("$.read").value("DELETE /responses/resp_up1"));

        // a follow-up naming the upstream response goes upstream too, even without built-in tools
        var next = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"g\",\"input\":\"again\",\"previous_response_id\":\"resp_up1\"}")).andReturn();
        m.perform(asyncDispatch(next)).andExpect(status().isOk());
        assertThat(w.calls.get(w.calls.size() - 1).path()).isEqualTo("/responses");

        // unknown ids stay a local 404
        m.perform(get("/v1/responses/resp_nope")).andExpect(status().isNotFound());
    }

    @Test
    void streamIsRelayedEventByEvent() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.PASSTHROUGH, LlmCapability.CHAT));
        MockMvc m = mvc(w);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"draw","stream":true,"tools":[{"type":"image_generation"}]}""")).andReturn();
        var res = m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn().getResponse();
        assertThat(res.getContentType()).startsWith("text/event-stream");
        String out = res.getContentAsString();
        for (int i = 0; i < 100 && !out.contains("response.completed"); i++) {
            Thread.sleep(20);
            out = res.getContentAsString();
        }
        assertThat(out).contains("event:response.created", "\"id\":\"resp_up2\"", "event:response.completed");
        assertThat(w.calls.get(0).stream()).isTrue();
        m.perform(get("/v1/responses/resp_up2")).andExpect(status().isOk());
    }

    /** An upstream audio answer: its response.audio.* events reach the client unchanged, the audio fields go up raw. */
    @Test
    void upstreamAudioEventsAreRelayedUnchanged() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.PASSTHROUGH, LlmCapability.CHAT));
        w.events = """
            event: response.created
            data: {"type":"response.created","response":{"id":"resp_up3","status":"in_progress"}}

            event: response.audio.delta
            data: {"type":"response.audio.delta","response_id":"resp_up3","delta":"UklGRg==","sequence_number":1}

            event: response.audio.transcript.delta
            data: {"type":"response.audio.transcript.delta","response_id":"resp_up3","delta":"Hi","sequence_number":2}

            event: response.audio.done
            data: {"type":"response.audio.done","response_id":"resp_up3","sequence_number":3}

            event: response.completed
            data: {"type":"response.completed","response":{"id":"resp_up3","status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}

            """;
        MockMvc m = mvc(w);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"say hi","stream":true,"modalities":["text","audio"],
                 "audio":{"voice":"alloy","format":"wav"},"tools":[{"type":"image_generation"}]}""")).andReturn();
        var res = m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn().getResponse();
        String out = res.getContentAsString();
        for (int i = 0; i < 100 && !out.contains("response.completed"); i++) {
            Thread.sleep(20);
            out = res.getContentAsString();
        }
        assertThat(out).contains("event:response.audio.delta",
                "data: {\"type\":\"response.audio.delta\",\"response_id\":\"resp_up3\",\"delta\":\"UklGRg==\",\"sequence_number\":1}",
                "event:response.audio.transcript.delta", "event:response.audio.done");
        String sent = new String(w.calls.get(0).body(), StandardCharsets.UTF_8);
        assertThat(com.jayway.jsonpath.JsonPath.<List<Object>>read(sent, "$.modalities")).containsExactly("text", "audio");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(sent, "$.audio.voice")).isEqualTo("alloy");
    }

    @Test
    void forwardedCallAppendsItsItemsToTheConversation() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.PASSTHROUGH, LlmCapability.CHAT));
        ConversationStore conversations = new ConversationStore();
        String convId = conversations.create(Map.of(), List.of()).id();
        MockMvc m = mvc(w, conversations);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"plot sin(x)","conversation":"%s",
                 "tools":[{"type":"code_interpreter","container":{"type":"auto"}}]}""".formatted(convId))).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk())
                .andExpect(jsonPath("$.id").value("resp_up1"));

        // the upstream does not know LLMate's conversation id: it is not forwarded
        assertThat(new String(w.calls.get(0).body(), StandardCharsets.UTF_8)).doesNotContain("conv_");
        List<Map<String, Object>> items = conversations.load(convId).orElseThrow().items();
        assertThat(items).extracting(i -> i.get("type")).containsExactly("message", "code_interpreter_call");
    }

    @Test
    void forwardedStreamAppendsItsItemsToTheConversation() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.PASSTHROUGH, LlmCapability.CHAT));
        ConversationStore conversations = new ConversationStore();
        String convId = conversations.create(Map.of(), List.of()).id();
        MockMvc m = mvc(w, conversations);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"draw","stream":true,"conversation":"%s","tools":[{"type":"image_generation"}]}"""
                .formatted(convId))).andReturn();
        var res = m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn().getResponse();
        for (int i = 0; i < 100 && conversations.load(convId).orElseThrow().items().isEmpty(); i++) {
            Thread.sleep(20);
        }
        assertThat(res.getContentAsString()).contains("response.completed");
        assertThat(conversations.load(convId).orElseThrow().items()).hasSize(1);
    }

    @Test
    void forwardedCallOnAnUnknownConversationIsNotFound() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.PASSTHROUGH, LlmCapability.CHAT));
        MockMvc m = mvc(w);
        m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"x","conversation":"conv_nope","tools":[{"type":"image_generation"}]}"""))
                .andExpect(status().isNotFound());
        assertThat(w.calls).isEmpty();
    }

    @Test
    void storedPromptTemplateIsForwardedRaw() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.PASSTHROUGH, LlmCapability.CHAT));
        MockMvc m = mvc(w);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"x","prompt":{"id":"pmpt_1","version":"2","variables":{"name":"Ada"}}}"""))
                .andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk())
                .andExpect(jsonPath("$.id").value("resp_up1"));
        LlmPassthroughRequest c = w.calls.get(0);
        assertThat(c.path()).isEqualTo("/responses");
        assertThat(new String(c.body(), StandardCharsets.UTF_8)).contains("\"prompt\"", "\"pmpt_1\"", "\"variables\"");
    }

    @Test
    void storedPromptTemplateWithoutAWireDeploymentIsRefused() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.CHAT));
        MockMvc m = mvc(w);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"x","prompt":{"id":"pmpt_1"}}""")).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("prompt"));
        assertThat(w.calls).isEmpty();
    }

    @Test
    void withoutAWireDeploymentTheToolIsRefused() throws Exception {
        Wire w = new Wire(Set.of(LlmCapability.CHAT));
        MockMvc m = mvc(w);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("""
                {"model":"g","input":"x","tools":[{"type":"code_interpreter"}]}""")).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("tools"));
        assertThat(w.calls).isEmpty();
    }
}
