package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.model.LlmToolCall;
import com.llmate.routing.RouterTestSupportAccess;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Client-executed {@code tool_search}, {@code defer_loading} functions and tools loaded by the input (LLMate_work-3lh.16). */
class ResponsesToolSearchTest {

    private static Map<String, Object> searchTool() {
        return Map.of("type", "tool_search", "execution", "client", "description", "Find tools by keyword.",
                "parameters", Map.of("type", "object", "properties", Map.of("query", Map.of("type", "string"))));
    }

    private static Map<String, Object> deferred(String name) {
        return Map.of("type", "function", "name", name, "description", "Deferred " + name, "defer_loading", true,
                "parameters", Map.of("type", "object", "properties", Map.of()));
    }

    private static Map<String, Object> body(List<Object> tools, Object input) {
        Map<String, Object> b = new HashMap<>();
        b.put("model", "m");
        b.put("input", input);
        b.put("tools", tools);
        return b;
    }

    @SuppressWarnings("unchecked")
    private static List<String> chatToolNames(Map<String, Object> chat) {
        Object tools = chat.get("tools");
        return tools == null ? List.of() : ((List<Map<String, Object>>) tools).stream()
                .map(t -> (String) ((Map<String, Object>) t.get("function")).get("name")).toList();
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> messages(Map<String, Object> chat) {
        return (List<Map<String, Object>>) chat.get("messages");
    }

    @Test
    void aClientToolSearchIsAFunctionAndDeferredFunctionsAreHeldBack() {
        Map<String, Object> b = body(List.of(searchTool(), deferred("get_weather"),
                Map.of("type", "function", "name", "now", "parameters", Map.of("type", "object"))), "hi");
        assertThat(ResponsesForwarder.hostedTool(b)).isEmpty();
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(b, List.of());
        assertThat(chatToolNames(chat)).containsExactly("tool_search", "now");
        @SuppressWarnings("unchecked")
        Map<String, Object> fn = (Map<String, Object>) ((Map<String, Object>) ((List<Object>) chat.get("tools")).get(0)).get("function");
        assertThat(fn.get("description")).isEqualTo("Find tools by keyword.");
        assertThat(((Map<?, ?>) fn.get("parameters")).get("properties")).isEqualTo(Map.of("query", Map.of("type", "string")));
    }

    @Test
    @SuppressWarnings("unchecked")
    void aServerToolSearchIsAKeywordSearchFunction() {
        for (Map<String, Object> t : List.<Map<String, Object>>of(Map.of("type", "tool_search"),
                Map.of("type", "tool_search", "execution", "server"))) {
            Map<String, Object> chat = OpenAiResponsesController.toChatBody(body(List.of(t, deferred("get_weather")), "hi"), List.of());
            assertThat(chatToolNames(chat)).containsExactly("tool_search");
            Map<String, Object> fn = (Map<String, Object>) ((Map<String, Object>) ((List<Object>) chat.get("tools")).get(0)).get("function");
            assertThat(((Map<String, Object>) ((Map<String, Object>) fn.get("parameters")).get("properties"))).containsKey("query");
        }
        // a hosted tool for a wire deployment, bridged once emulation is allowed
        Map<String, Object> b = body(List.of(Map.of("type", "tool_search")), "hi");
        assertThat(ResponsesForwarder.hostedTool(b)).contains("tool_search");
        assertThat(ResponsesForwarder.hostedTool(b, true)).isEmpty();
    }

    @Test
    void deferredFunctionsOfANamespaceAreHeldBackToo() {
        Map<String, Object> ns = Map.of("type", "namespace", "name", "crm", "tools", List.of(
                Map.of("type", "function", "name", "lookup"), deferred("archive")));
        assertThat(chatToolNames(OpenAiResponsesController.toChatBody(body(List.of(ns), "hi"), List.of())))
                .containsExactly("crm__lookup");
    }

    @Test
    void toolsLoadedByTheInputReachTheChatRequestWithoutTheirDeferral() {
        Map<String, Object> loaded = Map.of("type", "tool_search_output", "call_id", "c1", "execution", "client",
                "tools", List.of(deferred("get_weather"), deferred("now")));
        Map<String, Object> more = Map.of("type", "additional_tools", "role", "developer", "tools", List.of(deferred("get_time")));
        Map<String, Object> b = body(List.of(searchTool(), Map.of("type", "function", "name", "now")),
                List.of(Map.of("role", "user", "content", "weather?"), loaded, more));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(b, List.of());
        // "now" is listed by the request already: not added twice
        assertThat(chatToolNames(chat)).containsExactly("tool_search", "now", "get_weather", "get_time");
    }

    @Test
    void aCallOfTheToolSearchFunctionIsAToolSearchCallItem() {
        Map<String, Object> b = body(List.of(searchTool()), "hi");
        Map<String, Object> item = OpenAiResponsesController.toolCallItem(new LlmToolCall("call_9", "tool_search",
                "{\"query\":\"weather\"}"), "completed", OpenAiResponsesController.customToolNames(b));
        assertThat(item.get("type")).isEqualTo("tool_search_call");
        assertThat(item.get("id").toString()).startsWith("tsc_");
        assertThat(item.get("call_id")).isEqualTo("call_9");
        assertThat(item.get("execution")).isEqualTo("client");
        assertThat(item.get("arguments")).isEqualTo(Map.of("query", "weather"));
        assertThat(item.get("status")).isEqualTo("completed");
        // with no client tool_search in the request, a function of that name is a plain call
        assertThat(OpenAiResponsesController.toolCallItem(new LlmToolCall("c", "tool_search", "{}"), "completed",
                OpenAiResponsesController.customToolNames(body(List.of(), "hi"))).get("type")).isEqualTo("function_call");
    }

    @Test
    @SuppressWarnings("unchecked")
    void aToolSearchCallAndItsOutputAreReplayedAsAToolCallAndItsResult() {
        Map<String, Object> call = Map.of("type", "tool_search_call", "id", "tsc_1", "call_id", "c1", "execution", "client",
                "arguments", Map.of("query", "weather"));
        Map<String, Object> output = Map.of("type", "tool_search_output", "call_id", "c1", "execution", "client", "tools",
                List.of(deferred("get_weather"), Map.of("type", "namespace", "name", "crm",
                        "tools", List.of(Map.of("type", "function", "name", "lookup")))));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body(List.of(searchTool()),
                List.of(Map.of("role", "user", "content", "weather?"), call, output)), List.of());
        List<Map<String, Object>> m = messages(chat);
        Map<String, Object> tc = ((List<Map<String, Object>>) m.get(1).get("tool_calls")).get(0);
        assertThat(((Map<String, Object>) tc.get("function")).get("name")).isEqualTo("tool_search");
        assertThat(((Map<String, Object>) tc.get("function")).get("arguments")).isEqualTo("{\"query\":\"weather\"}");
        assertThat(tc.get("id")).isEqualTo("c1");
        assertThat(m.get(2).get("role")).isEqualTo("tool");
        assertThat(m.get(2).get("tool_call_id")).isEqualTo("c1");
        assertThat(m.get(2).get("content")).isEqualTo("Loaded tools: get_weather, crm__lookup.");
        assertThat(chatToolNames(chat)).containsExactly("tool_search", "get_weather", "crm__lookup");
    }

    @Test
    void aServerSearchRecordInTheInputIsDropped() {
        Map<String, Object> record = Map.of("type", "tool_search_call", "id", "tsc_1", "execution", "server", "arguments", Map.of());
        Map<String, Object> out = Map.of("type", "tool_search_output", "execution", "server", "tools", List.of());
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body(List.of(), List.of(
                Map.of("role", "user", "content", "hi"), record, out)), List.of());
        assertThat(messages(chat)).hasSize(1);
    }

    @Test
    void aLoadedNamespaceFunctionIsCalledBackWithItsNamespace() {
        Map<String, Object> ns = Map.of("type", "namespace", "name", "crm", "tools", List.of(Map.of("type", "function", "name", "lookup")));
        Map<String, Object> b = body(List.of(searchTool()), List.of(Map.of("role", "user", "content", "x"),
                Map.of("type", "tool_search_output", "call_id", "c1", "execution", "client", "tools", List.of(ns))));
        Map<String, Object> item = OpenAiResponsesController.toolCallItem(new LlmToolCall("c2", "crm__lookup", "{}"), "completed",
                OpenAiResponsesController.customToolNames(b));
        assertThat(item.get("type")).isEqualTo("function_call");
        assertThat(item.get("namespace")).isEqualTo("crm");
        assertThat(item.get("name")).isEqualTo("lookup");
    }

    // ── tools loaded by earlier turns (LLMate_work-3lh.20) ──

    private static final String TOOLS = "\"tools\":[{\"type\":\"tool_search\",\"execution\":\"client\"},"
            + "{\"type\":\"function\",\"name\":\"get_weather\",\"defer_loading\":true}]";

    private static String call(MockMvc m, String json) throws Exception {
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(json))
                .andExpect(request().asyncStarted()).andReturn();
        return m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
    }

    private static String idOf(String response) {
        return com.jayway.jsonpath.JsonPath.read(response, "$.id");
    }

    @Test
    void toolsLoadedByAnEarlierResponseOfTheChainStayLoaded() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "ok");
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        // turn 1 loads get_weather
        String first = call(m, "{\"model\":\"a/m\"," + TOOLS + ",\"input\":[{\"role\":\"user\",\"content\":\"weather?\"},"
                + "{\"type\":\"tool_search_output\",\"call_id\":\"c1\",\"execution\":\"client\",\"tools\":["
                + "{\"type\":\"function\",\"name\":\"get_weather\",\"defer_loading\":true}]}]}");
        assertThat(f.lastRequest().getTools().toString()).contains("get_weather");
        // turn 2 sends only new input and the same (deferred) tools: still loaded; so is turn 3, two hops on
        String second = call(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + idOf(first) + "\"," + TOOLS + ",\"input\":\"and Rome?\"}");
        assertThat(f.lastRequest().getTools().toString()).contains("get_weather");
        call(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + idOf(second) + "\"," + TOOLS + ",\"input\":\"and Oslo?\"}");
        assertThat(f.lastRequest().getTools().toString()).contains("get_weather");
        // a fresh request does not have it
        call(m, "{\"model\":\"a/m\"," + TOOLS + ",\"input\":\"hello\"}");
        assertThat(f.lastRequest().getTools().toString()).doesNotContain("get_weather");
    }

    @Test
    void toolsLoadedInAConversationStayLoaded() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "ok");
        var conversations = new ConversationStore();
        var conv = conversations.create(Map.of(), List.of(Map.of("type", "tool_search_output", "id", "tso_1", "call_id", "c1",
                "execution", "client", "tools", List.of(deferred("get_weather")))));
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway(), new ResponseStore(), conversations))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        call(m, "{\"model\":\"a/m\",\"conversation\":\"" + conv.id() + "\"," + TOOLS + ",\"input\":\"weather?\"}");
        assertThat(f.lastRequest().getTools().toString()).contains("get_weather");
    }

    // ── server-executed tool_search (LLMate_work-3lh.17) ──

    private static Map<String, Object> fn(String name, String description) {
        return Map.of("type", "function", "name", name, "description", description, "defer_loading", true);
    }

    @Test
    @SuppressWarnings("unchecked")
    void searchRanksByDistinctWordsGroupsNamespacesAndHonoursTheLimit() {
        Map<String, Object> crm = Map.of("type", "namespace", "name", "crm", "description", "Customer records", "tools", List.of(
                fn("lookup_contact", "Find a customer by email"), fn("archive", "Archive a record"),
                Map.of("type", "function", "name", "always_here", "description", "customer email")));
        Map<String, Object> b = body(List.of(Map.of("type", "tool_search"), fn("get_weather", "Weather forecast for a city"),
                fn("send_email", "Send an email to a customer"), crm), "hi");
        List<Map<String, Object>> found = OpenAiResponsesController.searchDeferredTools(b, "customer email", 5);
        // lookup_contact and send_email match both words, archive only "customer" (the namespace description); always_here is not deferred
        assertThat(found).hasSize(2);
        assertThat(found.stream().map(t -> (String) t.get("name")).toList()).containsExactlyInAnyOrder("send_email", "crm");
        Map<String, Object> ns = found.stream().filter(t -> "namespace".equals(t.get("type"))).findFirst().orElseThrow();
        assertThat(((List<Map<String, Object>>) ns.get("tools")).stream().map(t -> t.get("name")).toList()).containsExactly("lookup_contact", "archive");
        assertThat(OpenAiResponsesController.searchDeferredTools(b, "weather", 5)).extracting(t -> t.get("name")).containsExactly("get_weather");
        assertThat(OpenAiResponsesController.searchDeferredTools(b, "customer email", 1)).hasSize(1);
        assertThat(OpenAiResponsesController.searchDeferredTools(b, "zzz", 5)).isEmpty();
        assertThat(OpenAiResponsesController.searchDeferredTools(b, "", 5)).isEmpty();
    }

    private MockMvc mvc(RouterTestSupportAccess.Fixture f) {
        return MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    @Test
    void theModelSearchesThenAnswersWithTheToolsLoaded() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "tool_search", "{\"query\":\"weather\"}", "It is sunny.");
        String out = call(mvc(f), "{\"model\":\"a/m\",\"input\":\"weather in Paris?\",\"tools\":[{\"type\":\"tool_search\"},"
                + "{\"type\":\"function\",\"name\":\"get_weather\",\"description\":\"Weather forecast\",\"defer_loading\":true},"
                + "{\"type\":\"function\",\"name\":\"send_email\",\"description\":\"Send an email\",\"defer_loading\":true}]}");
        var json = new com.fasterxml.jackson.databind.ObjectMapper().readTree(out);
        assertThat(json.path("output").size()).isEqualTo(3);
        assertThat(json.at("/output/0/type").asText()).isEqualTo("tool_search_call");
        assertThat(json.at("/output/0/execution").asText()).isEqualTo("server");
        assertThat(json.at("/output/0/arguments/query").asText()).isEqualTo("weather");
        assertThat(json.at("/output/1/type").asText()).isEqualTo("tool_search_output");
        assertThat(json.at("/output/1/execution").asText()).isEqualTo("server");
        assertThat(json.at("/output/1/call_id").asText()).isEqualTo(json.at("/output/0/call_id").asText());
        assertThat(json.at("/output/1/tools").size()).isEqualTo(1);
        assertThat(json.at("/output/1/tools/0/name").asText()).isEqualTo("get_weather");
        assertThat(json.at("/output/2/type").asText()).isEqualTo("message");
        assertThat(json.at("/output/2/content/0/text").asText()).isEqualTo("It is sunny.");
        assertThat(f.callCount()).isEqualTo(2);
        // the answering round saw the tool it found, not the one it did not
        assertThat(f.lastRequest().getTools().toString()).contains("get_weather").doesNotContain("send_email");
    }

    @Test
    void theSearchIsStreamedAsEventsAndDoesNotMixWithOtherEmulatedTools() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "tool_search", "{\"query\":\"weather\"}", "ok");
        MockMvc m = mvc(f);
        Map<String, Object> body = new com.fasterxml.jackson.databind.ObjectMapper().readValue("{\"model\":\"a/m\",\"stream\":true,"
                + "\"input\":\"x\",\"tools\":[{\"type\":\"tool_search\"},{\"type\":\"function\",\"name\":\"get_weather\","
                + "\"description\":\"weather\",\"defer_loading\":true}]}", Map.class);
        var entity = new OpenAiResponsesController(f.gateway()).responses(body, Map.of()).block();
        @SuppressWarnings("unchecked")
        List<String> sse = ((reactor.core.publisher.Flux<org.springframework.http.codec.ServerSentEvent<String>>) entity.getBody())
                .map(e -> e.data()).collectList().block();
        String all = String.join("\n", sse);
        assertThat(all).contains("\"type\":\"tool_search_call\"").contains("\"type\":\"tool_search_output\"")
                .contains("response.completed");
        var started2 = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content("{\"model\":\"a/m\",\"input\":\"x\","
                + "\"tools\":[{\"type\":\"tool_search\"},{\"type\":\"mcp\",\"server_label\":\"s\",\"server_url\":\"http://x\"}]}"))
                .andReturn();
        // mcp with tool_search: refused (async or immediately)
        if (started2.getRequest().isAsyncStarted()) {
            m.perform(asyncDispatch(started2)).andExpect(status().isBadRequest());
        } else {
            assertThat(started2.getResponse().getStatus()).isEqualTo(400);
        }
    }

    @Test
    void aSearchOfAnEarlierTurnKeepsItsToolsLoaded() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "tool_search", "{\"query\":\"weather\"}", "ok");
        MockMvc m = mvc(f);
        String tools = "\"tools\":[{\"type\":\"tool_search\"},{\"type\":\"function\",\"name\":\"get_weather\","
                + "\"description\":\"weather\",\"defer_loading\":true}]";
        String first = call(m, "{\"model\":\"a/m\"," + tools + ",\"input\":\"x\"}");
        call(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + idOf(first) + "\"," + tools + ",\"input\":\"again\"}");
        assertThat(f.lastRequest().getTools().toString()).contains("get_weather");
    }
}
