package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.jayway.jsonpath.JsonPath;
import com.llmate.mcp.McpRegistry;
import com.llmate.routing.RouterTestSupportAccess;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** {@code mcp} tools of {@code /v1/responses} executed by the gateway against a fake streamable-HTTP MCP server. */
class OpenAiResponsesMcpTest {

    @Test
    void maxToolCallsCapsTheMcpLoopAndTheExtraCallsAreIgnored() throws Exception {
        List<String> methods = new ArrayList<>();
        ObjectMapper om = new ObjectMapper();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/mcp", ex -> {
            Map<?, ?> req = om.readValue(ex.getRequestBody(), Map.class);
            String method = (String) req.get("method");
            methods.add(method);
            String result = switch (method) {
                case "initialize" -> "{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{}}";
                case "tools/list" -> "{\"tools\":[{\"name\":\"add\",\"inputSchema\":{\"type\":\"object\"}}]}";
                case "tools/call" -> "{\"content\":[{\"type\":\"text\",\"text\":\"42\"}]}";
                default -> null;
            };
            if (result == null) {
                ex.sendResponseHeaders(202, -1);
            } else {
                byte[] b = ("{\"jsonrpc\":\"2.0\",\"id\":" + req.get("id") + ",\"result\":" + result + "}").getBytes();
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, b.length);
                ex.getResponseBody().write(b);
            }
            ex.close();
        });
        srv.start();
        try {
            // the fake model asks for calc__add on every answer
            var f = RouterTestSupportAccess.scriptedToolAlways("a", "calc__add", "{\"a\":1}");
            var props = new com.llmate.config.LlmateProperties();
            var s = new com.llmate.config.LlmateProperties.McpServer();
            s.setName("calc");
            s.setUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/mcp");
            props.getMcp().getServers().add(s);
            var c = new OpenAiResponsesController(f.gateway());
            c.setMcp(new McpRegistry(props));
            MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
            String tool = "{\"type\":\"mcp\",\"server_label\":\"calc\",\"server_url\":\"llmate_mcp/calc\",\"require_approval\":\"never\"}";
            var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                    .content("{\"model\":\"a/m\",\"input\":\"loop\",\"max_tool_calls\":2,\"tools\":[" + tool + "]}"))
                    .andExpect(request().asyncStarted()).andReturn();
            String out = m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
            assertThat(methods.stream().filter("tools/call"::equals).count()).isEqualTo(2);
            assertThat(f.callCount()).isEqualTo(3);
            assertThat((String) JsonPath.read(out, "$.status")).isEqualTo("completed");
            assertThat((Integer) JsonPath.read(out, "$.max_tool_calls")).isEqualTo(2);
            List<String> types = JsonPath.read(out, "$.output[*].type");
            assertThat(types).containsExactly("mcp_list_tools", "mcp_call", "mcp_call", "message");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void requireApprovalAlwaysEmitsApprovalRequestAndRunsNoTool() throws Exception {
        List<String> methods = new ArrayList<>();
        ObjectMapper om = new ObjectMapper();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/mcp", ex -> {
            Map<?, ?> req = om.readValue(ex.getRequestBody(), Map.class);
            String method = (String) req.get("method");
            methods.add(method);
            String result = switch (method) {
                case "initialize" -> "{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{}}";
                case "tools/list" -> "{\"tools\":[{\"name\":\"add\",\"inputSchema\":{\"type\":\"object\"}}]}";
                case "tools/call" -> "{\"content\":[{\"type\":\"text\",\"text\":\"42\"}]}";
                default -> null;
            };
            if (result == null) {
                ex.sendResponseHeaders(202, -1);
            } else {
                byte[] b = ("{\"jsonrpc\":\"2.0\",\"id\":" + req.get("id") + ",\"result\":" + result + "}").getBytes();
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, b.length);
                ex.getResponseBody().write(b);
            }
            ex.close();
        });
        srv.start();
        try {
            var f = RouterTestSupportAccess.scriptedToolThenText("a", "calc__add", "{\"a\":1}", "The sum is 42");
            var props = new com.llmate.config.LlmateProperties();
            var s = new com.llmate.config.LlmateProperties.McpServer();
            s.setName("calc");
            s.setUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/mcp");
            props.getMcp().getServers().add(s);
            var c = new OpenAiResponsesController(f.gateway());
            c.setMcp(new McpRegistry(props));
            MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
            String tool = "{\"type\":\"mcp\",\"server_label\":\"calc\",\"server_url\":\"llmate_mcp/calc\",\"require_approval\":\"always\"}";
            var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                    .content("{\"model\":\"a/m\",\"input\":\"1+1?\",\"tools\":[" + tool + "]}"))
                    .andExpect(request().asyncStarted()).andReturn();
            String out = m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
            assertThat((String) JsonPath.read(out, "$.status")).isEqualTo("completed");
            List<String> types = JsonPath.read(out, "$.output[*].type");
            assertThat(types).containsExactly("mcp_list_tools", "mcp_approval_request");
            assertThat((String) JsonPath.read(out, "$.output[1].id")).startsWith("mcpr_");
            assertThat((String) JsonPath.read(out, "$.output[1].server_label")).isEqualTo("calc");
            assertThat((String) JsonPath.read(out, "$.output[1].name")).isEqualTo("add");
            assertThat((String) JsonPath.read(out, "$.output[1].arguments")).isEqualTo("{\"a\":1}");
            assertThat(methods).doesNotContain("tools/call");
            assertThat(f.callCount()).isEqualTo(1);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void requireApprovalRuleForms() {
        assertThat(OpenAiResponsesController.needsApproval("always", "add")).isTrue();
        assertThat(OpenAiResponsesController.needsApproval(null, "add")).isTrue();
        assertThat(OpenAiResponsesController.needsApproval("never", "add")).isFalse();
        Map<String, Object> exempt = Map.of("never", Map.of("tool_names", List.of("add")));
        assertThat(OpenAiResponsesController.needsApproval(exempt, "add")).isFalse();
        assertThat(OpenAiResponsesController.needsApproval(exempt, "hidden")).isTrue();
        assertThat(OpenAiResponsesController.validRequireApproval("bogus")).isFalse();
        assertThat(OpenAiResponsesController.validRequireApproval(Map.of("sometimes", Map.of()))).isFalse();
        assertThat(OpenAiResponsesController.validRequireApproval(exempt)).isTrue();
    }

    /** A fake streamable-HTTP MCP server with one tool {@code add}; the methods it receives are recorded. */
    private static HttpServer fakeMcp(List<String> methods) throws Exception {
        ObjectMapper om = new ObjectMapper();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/mcp", ex -> {
            Map<?, ?> req = om.readValue(ex.getRequestBody(), Map.class);
            String method = (String) req.get("method");
            methods.add(method);
            String result = switch (method) {
                case "initialize" -> "{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{}}";
                case "tools/list" -> "{\"tools\":[{\"name\":\"add\",\"inputSchema\":{\"type\":\"object\"}},"
                        + "{\"name\":\"mul\",\"inputSchema\":{\"type\":\"object\"}}]}";
                case "tools/call" -> "{\"content\":[{\"type\":\"text\",\"text\":\"42\"}]}";
                default -> null;
            };
            if (result == null) {
                ex.sendResponseHeaders(202, -1);
            } else {
                byte[] b = ("{\"jsonrpc\":\"2.0\",\"id\":" + req.get("id") + ",\"result\":" + result + "}").getBytes();
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, b.length);
                ex.getResponseBody().write(b);
            }
            ex.close();
        });
        srv.start();
        return srv;
    }

    @Test
    void autoApprovedCallOfARoundWithGatedCallsRunsWithTheAnswer() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            // one round asks for a gated add and an auto-approved mul
            var calls = List.of(new com.llmate.model.LlmToolCall("call_1", "calc__add", "{\"a\":1}"),
                    new com.llmate.model.LlmToolCall("call_2", "calc__mul", "{\"a\":2}"));
            var f = RouterTestSupportAccess.scriptedToolCallsThenText("a", calls, "The sum is 42");
            MockMvc m = mcpMvc(f.gateway(), srv);
            String tool = "{\"type\":\"mcp\",\"server_label\":\"calc\",\"server_url\":\"llmate_mcp/calc\","
                    + "\"require_approval\":{\"never\":{\"tool_names\":[\"mul\"]}}}";
            String first = text(send(m, "{\"model\":\"a/m\",\"input\":\"1+1?\",\"tools\":[" + tool + "]}"));
            assertThat((List<String>) JsonPath.read(first, "$.output[*].type")).containsExactly("mcp_list_tools",
                    "mcp_approval_request");
            String requestId = JsonPath.read(first, "$.output[1].id");
            String firstId = JsonPath.read(first, "$.id");
            assertThat(methods).doesNotContain("tools/call");

            String second = text(send(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + firstId + "\",\"input\":[{\"type\":"
                    + "\"mcp_approval_response\",\"approval_request_id\":\"" + requestId + "\",\"approve\":true}],\"tools\":["
                    + tool + "]}"));
            assertThat((List<String>) JsonPath.read(second, "$.output[*].type")).containsExactly("mcp_list_tools", "mcp_call",
                    "mcp_call", "message");
            assertThat((String) JsonPath.read(second, "$.output[1].name")).isEqualTo("add");
            assertThat((String) JsonPath.read(second, "$.output[2].name")).isEqualTo("mul");
            assertThat(methods.stream().filter("tools/call"::equals).count()).isEqualTo(2);
            assertThat(f.callCount()).isEqualTo(2);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void autoApprovedCallOfARoundWithOwnFunctionCallsRunsAndIsReturned() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            // one round asks for the model's own function weather and an auto-approved mcp mul: the mul runs, the function goes back
            var calls = List.of(new com.llmate.model.LlmToolCall("call_1", "weather", "{}"),
                    new com.llmate.model.LlmToolCall("call_2", "calc__mul", "{\"a\":2}"));
            var f = RouterTestSupportAccess.scriptedToolCallsThenText("a", calls, "unused");
            MockMvc m = mcpMvc(f.gateway(), srv);
            String tool = "{\"type\":\"mcp\",\"server_label\":\"calc\",\"server_url\":\"llmate_mcp/calc\","
                    + "\"require_approval\":{\"never\":{\"tool_names\":[\"mul\"]}}}";
            String first = text(send(m, "{\"model\":\"a/m\",\"input\":\"2*2?\",\"tools\":[" + tool + "]}"));
            List<String> types = JsonPath.read(first, "$.output[*].type");
            assertThat(types).contains("mcp_call", "function_call");
            assertThat(types.indexOf("mcp_call")).isLessThan(types.indexOf("function_call"));
            assertThat((List<String>) JsonPath.read(first, "$.output[?(@.type=='mcp_call')].name")).containsExactly("mul");
            assertThat(methods.stream().filter("tools/call"::equals).count()).isEqualTo(1);
            assertThat(f.callCount()).isEqualTo(1);
        } finally {
            srv.stop(0);
        }
    }

    private static MockMvc mcpMvc(com.llmate.gateway.LlmGateway gateway, HttpServer srv) {
        return mcpMvc(gateway, srv, new ConversationStore());
    }

    private static MockMvc mcpMvc(com.llmate.gateway.LlmGateway gateway, HttpServer srv, ConversationStore conversations) {
        var props = new com.llmate.config.LlmateProperties();
        var s = new com.llmate.config.LlmateProperties.McpServer();
        s.setName("calc");
        s.setUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/mcp");
        props.getMcp().getServers().add(s);
        var c = new OpenAiResponsesController(gateway, new ResponseStore(), conversations);
        c.setMcp(new McpRegistry(props));
        return MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    /** Posts to {@code /v1/responses}; a request that fails before the answer starts (a 400) comes back without async. */
    private static org.springframework.test.web.servlet.MvcResult send(MockMvc m, String body) throws Exception {
        var res = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(body)).andReturn();
        return res.getRequest().isAsyncStarted() ? m.perform(asyncDispatch(res)).andReturn() : res;
    }

    private static String text(org.springframework.test.web.servlet.MvcResult res) throws Exception {
        assertThat(res.getResponse().getStatus()).isEqualTo(200);
        return res.getResponse().getContentAsString();
    }

    private static final String APPROVAL_TOOL = "{\"type\":\"mcp\",\"server_label\":\"calc\",\"server_url\":\"llmate_mcp/calc\","
            + "\"require_approval\":\"always\"}";

    @Test
    void approvedCallRunsOnTheNextRequestAndTheModelAnswersWithIt() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            var f = RouterTestSupportAccess.scriptedToolThenText("a", "calc__add", "{\"a\":1}", "The sum is 42");
            MockMvc m = mcpMvc(f.gateway(), srv);
            String first = text(send(m, "{\"model\":\"a/m\",\"input\":\"1+1?\",\"tools\":[" + APPROVAL_TOOL + "]}"));
            assertThat((String) JsonPath.read(first, "$.output[1].type")).isEqualTo("mcp_approval_request");
            String requestId = JsonPath.read(first, "$.output[1].id");
            String firstId = JsonPath.read(first, "$.id");
            assertThat(methods).doesNotContain("tools/call");

            String second = text(send(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + firstId + "\",\"input\":[{\"type\":"
                    + "\"mcp_approval_response\",\"approval_request_id\":\"" + requestId + "\",\"approve\":true}],\"tools\":["
                    + APPROVAL_TOOL + "]}"));
            List<String> types = JsonPath.read(second, "$.output[*].type");
            assertThat(types).containsExactly("mcp_list_tools", "mcp_call", "message");
            assertThat((String) JsonPath.read(second, "$.output[1].output")).isEqualTo("42");
            assertThat((String) JsonPath.read(second, "$.output[2].content[0].text")).isEqualTo("The sum is 42");
            assertThat(methods.stream().filter("tools/call"::equals).count()).isEqualTo(1);
            assertThat(f.callCount()).isEqualTo(2);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void approvalAnsweredInAConversationRunsTheCall() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            var f = RouterTestSupportAccess.scriptedToolThenText("a", "calc__add", "{\"a\":1}", "The sum is 42");
            var conversations = new ConversationStore();
            String convId = conversations.create(Map.of(), List.of()).id();
            MockMvc m = mcpMvc(f.gateway(), srv, conversations);
            String first = text(send(m, "{\"model\":\"a/m\",\"conversation\":\"" + convId + "\",\"input\":\"1+1?\",\"tools\":["
                    + APPROVAL_TOOL + "]}"));
            assertThat((String) JsonPath.read(first, "$.output[1].type")).isEqualTo("mcp_approval_request");
            String requestId = JsonPath.read(first, "$.output[1].id");
            assertThat(methods).doesNotContain("tools/call");

            String second = text(send(m, "{\"model\":\"a/m\",\"conversation\":\"" + convId + "\",\"input\":[{\"type\":"
                    + "\"mcp_approval_response\",\"approval_request_id\":\"" + requestId + "\",\"approve\":true}],\"tools\":["
                    + APPROVAL_TOOL + "]}"));
            assertThat((String) JsonPath.read(second, "$.output[1].output")).isEqualTo("42");
            assertThat((String) JsonPath.read(second, "$.output[2].content[0].text")).isEqualTo("The sum is 42");
            assertThat(methods.stream().filter("tools/call"::equals).count()).isEqualTo(1);
            // answered: the next turn of the conversation waits for nothing
            String third = text(send(m, "{\"model\":\"a/m\",\"conversation\":\"" + convId + "\",\"input\":\"thanks\",\"tools\":["
                    + APPROVAL_TOOL + "]}"));
            assertThat((String) JsonPath.read(third, "$.status")).isEqualTo("completed");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void refusedCallRunsNothingAndTheModelIsToldSo() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            var f = RouterTestSupportAccess.scriptedToolThenText("a", "calc__add", "{\"a\":1}", "I could not add them");
            MockMvc m = mcpMvc(f.gateway(), srv);
            String first = text(send(m, "{\"model\":\"a/m\",\"input\":\"1+1?\",\"tools\":[" + APPROVAL_TOOL + "]}"));
            String requestId = JsonPath.read(first, "$.output[1].id");
            String firstId = JsonPath.read(first, "$.id");

            String second = text(send(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + firstId + "\",\"input\":[{\"type\":"
                    + "\"mcp_approval_response\",\"approval_request_id\":\"" + requestId + "\",\"approve\":false}],\"tools\":["
                    + APPROVAL_TOOL + "]}"));
            List<String> types = JsonPath.read(second, "$.output[*].type");
            assertThat(types).containsExactly("mcp_list_tools", "message");
            assertThat(methods).doesNotContain("tools/call");
            assertThat(f.callCount()).isEqualTo(2);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void pendingApprovalMustBeAnsweredBeforeTheNextRequest() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            var f = RouterTestSupportAccess.scriptedToolThenText("a", "calc__add", "{\"a\":1}", "unused");
            MockMvc m = mcpMvc(f.gateway(), srv);
            String first = text(send(m, "{\"model\":\"a/m\",\"input\":\"1+1?\",\"tools\":[" + APPROVAL_TOOL + "]}"));
            String firstId = JsonPath.read(first, "$.id");
            var refused = send(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + firstId + "\",\"input\":\"more\",\"tools\":["
                    + APPROVAL_TOOL + "]}");
            assertThat(refused.getResponse().getStatus()).isEqualTo(400);
            assertThat(f.callCount()).isEqualTo(1);
        } finally {
            srv.stop(0);
        }
    }

    private static OpenAiResponsesController mcpController(com.llmate.gateway.LlmGateway gateway, HttpServer srv) {
        var props = new com.llmate.config.LlmateProperties();
        var s = new com.llmate.config.LlmateProperties.McpServer();
        s.setName("calc");
        s.setUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/mcp");
        props.getMcp().getServers().add(s);
        var c = new OpenAiResponsesController(gateway);
        c.setMcp(new McpRegistry(props));
        return c;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> parse(String json) throws Exception {
        return (Map<String, Object>) new ObjectMapper().readValue(json, Map.class);
    }

    /** The events of a streamed {@code /v1/responses}, taken from the controller (MockMvc keeps only the first SSE frames). */
    @SuppressWarnings("unchecked")
    private static List<org.springframework.http.codec.ServerSentEvent<String>> streamEvents(OpenAiResponsesController c, String json)
            throws Exception {
        ResponseEntity<Object> re = c.responses(parse(json), Map.of()).block();
        return ((reactor.core.publisher.Flux<org.springframework.http.codec.ServerSentEvent<String>>) re.getBody())
                .collectList().block();
    }

    private static final String NEVER_TOOL = "{\"type\":\"mcp\",\"server_label\":\"calc\",\"server_url\":\"llmate_mcp/calc\","
            + "\"require_approval\":\"never\"}";

    @Test
    void streamedMcpCallsGoBeforeTheAnswerDeltasAndTheStreamEndsCompleted() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            var f = RouterTestSupportAccess.streamingToolThenText("a", "calc__add", "{\"a\":1}", "The ", "sum ", "is 42");
            var events = streamEvents(mcpController(f.gateway(), srv),
                    "{\"model\":\"a/m\",\"input\":\"1+1?\",\"stream\":true,\"tools\":[" + NEVER_TOOL + "]}");
            List<String> names = events.stream().map(org.springframework.http.codec.ServerSentEvent::event).toList();
            assertThat(names.get(0)).isEqualTo("response.created");
            int call = names.indexOf("response.mcp_call.completed");
            assertThat(call).isPositive();
            assertThat(names.indexOf("response.output_text.delta")).isGreaterThan(call);
            assertThat(names.stream().filter("response.output_text.delta"::equals).count()).isEqualTo(3);
            assertThat(names.get(names.size() - 1)).isEqualTo("response.completed");
            String last = events.get(events.size() - 1).data();
            List<String> types = JsonPath.read(last, "$.response.output[*].type");
            assertThat(types).containsExactly("mcp_list_tools", "mcp_call", "message");
            assertThat((String) JsonPath.read(last, "$.response.output[1].output")).isEqualTo("42");
            assertThat(methods.stream().filter("tools/call"::equals).count()).isEqualTo(1);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void streamedAnswerDeltasArriveAsTheModelSendsThem() throws Exception {
        HttpServer srv = fakeMcp(new ArrayList<>());
        try {
            var f = RouterTestSupportAccess.streamingToolThenDeltas("a", "calc__add", "{\"a\":1}", 150, "one ", "two ", "three");
            List<Long> seen = new ArrayList<>();
            var c = mcpController(f.gateway(), srv);
            ResponseEntity<Object> re = c.responses(parse(
                    "{\"model\":\"a/m\",\"input\":\"1+1?\",\"stream\":true,\"tools\":[" + NEVER_TOOL + "]}"), Map.of())
                    .block();
            ((reactor.core.publisher.Flux<org.springframework.http.codec.ServerSentEvent<String>>) re.getBody())
                    .doOnNext(e -> {
                        if ("response.output_text.delta".equals(e.event())) {
                            seen.add(System.nanoTime());
                        }
                    }).collectList().block();
            assertThat(seen).hasSize(3);
            for (int i = 1; i < seen.size(); i++) {
                // the gap is the model's, so the deltas are not held back until the answer is complete
                assertThat((seen.get(i) - seen.get(i - 1)) / 1_000_000).isGreaterThanOrEqualTo(100);
            }
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void backgroundMcpCallIsQueuedThenCompletedWithItsMcpCallItems() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            var f = RouterTestSupportAccess.scriptedToolThenText("a", "calc__add", "{\"a\":1}", "The sum is 42");
            MockMvc m = MockMvcBuilders.standaloneSetup(mcpController(f.gateway(), srv))
                    .setControllerAdvice(new OpenAiExceptionHandler()).build();
            String first = text(send(m, "{\"model\":\"a/m\",\"input\":\"1+1?\",\"background\":true,\"tools\":[" + NEVER_TOOL + "]}"));
            assertThat((String) JsonPath.read(first, "$.status")).isEqualTo("queued");
            String id = JsonPath.read(first, "$.id");
            String last = "";
            for (int i = 0; i < 100; i++) {
                last = m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get("/v1/responses/" + id))
                        .andReturn().getResponse().getContentAsString();
                if ("completed".equals(JsonPath.read(last, "$.status"))) {
                    break;
                }
                Thread.sleep(50);
            }
            assertThat((String) JsonPath.read(last, "$.status")).isEqualTo("completed");
            assertThat((Boolean) JsonPath.read(last, "$.background")).isTrue();
            List<String> types = JsonPath.read(last, "$.output[*].type");
            assertThat(types).containsExactly("mcp_list_tools", "mcp_call", "message");
            assertThat((String) JsonPath.read(last, "$.output[1].output")).isEqualTo("42");
            assertThat(methods.stream().filter("tools/call"::equals).count()).isEqualTo(1);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void streamedAutoApprovedCallOfARoundWithOwnFunctionCallsRunsAndIsStreamed() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            // one streamed round asks for the model's own function weather and for an auto-approved mcp mul
            var calls = List.of(new com.llmate.model.LlmToolCall("call_1", "weather", "{}"),
                    new com.llmate.model.LlmToolCall("call_2", "calc__mul", "{\"a\":2}"));
            var f = RouterTestSupportAccess.streamingToolCallsThenText("a", calls, "unused");
            String tool = "{\"type\":\"mcp\",\"server_label\":\"calc\",\"server_url\":\"llmate_mcp/calc\","
                    + "\"require_approval\":{\"never\":{\"tool_names\":[\"mul\"]}}}";
            var events = streamEvents(mcpController(f.gateway(), srv),
                    "{\"model\":\"a/m\",\"input\":\"2*2?\",\"stream\":true,\"tools\":[" + tool + "]}");
            String last = events.get(events.size() - 1).data();
            List<String> types = JsonPath.read(last, "$.response.output[*].type");
            assertThat(types).contains("function_call", "mcp_call");
            assertThat(types.indexOf("function_call")).isLessThan(types.indexOf("mcp_call"));
            assertThat((List<String>) JsonPath.read(last, "$.response.output[?(@.type=='mcp_call')].name")).containsExactly("mul");
            assertThat(methods.stream().filter("tools/call"::equals).count()).isEqualTo(1);
            assertThat(events.get(events.size() - 1).event()).isEqualTo("response.completed");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void streamedGatedCallIsNotDroppedWhenTheRoundAlsoHasOwnFunctionCalls() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            // one streamed round asks for the model's own function weather and for the gated mcp add
            var calls = List.of(new com.llmate.model.LlmToolCall("call_1", "weather", "{}"),
                    new com.llmate.model.LlmToolCall("call_2", "calc__add", "{\"a\":1}"));
            var f = RouterTestSupportAccess.streamingToolCallsThenText("a", calls, "unused");
            var events = streamEvents(mcpController(f.gateway(), srv),
                    "{\"model\":\"a/m\",\"input\":\"1+1?\",\"stream\":true,\"tools\":[" + APPROVAL_TOOL + "]}");
            String last = events.get(events.size() - 1).data();
            List<String> types = JsonPath.read(last, "$.response.output[*].type");
            assertThat(types).containsExactly("mcp_list_tools", "function_call", "mcp_approval_request");
            assertThat((String) JsonPath.read(last, "$.response.output[2].name")).isEqualTo("add");
            assertThat(methods).doesNotContain("tools/call");
            assertThat(events.get(events.size() - 1).event()).isEqualTo("response.completed");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void streamedRequireApprovalEndsWithTheApprovalRequestAndRunsNoTool() throws Exception {
        List<String> methods = new ArrayList<>();
        HttpServer srv = fakeMcp(methods);
        try {
            var f = RouterTestSupportAccess.streamingToolThenText("a", "calc__add", "{\"a\":1}", "unused");
            var events = streamEvents(mcpController(f.gateway(), srv),
                    "{\"model\":\"a/m\",\"input\":\"1+1?\",\"stream\":true,\"tools\":[" + APPROVAL_TOOL + "]}");
            String last = events.get(events.size() - 1).data();
            List<String> types = JsonPath.read(last, "$.response.output[*].type");
            assertThat(types).containsExactly("mcp_list_tools", "mcp_approval_request");
            assertThat((String) JsonPath.read(last, "$.response.output[1].name")).isEqualTo("add");
            assertThat(methods).doesNotContain("tools/call");
            assertThat(events.get(events.size() - 1).event()).isEqualTo("response.completed");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void mcpToolAuthorizationReachesTheServerOnListAndCall() throws Exception {
        List<String> authorizations = new ArrayList<>();
        ObjectMapper om = new ObjectMapper();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/mcp", ex -> {
            Map<?, ?> req = om.readValue(ex.getRequestBody(), Map.class);
            String method = (String) req.get("method");
            authorizations.add(String.valueOf(ex.getRequestHeaders().getFirst("Authorization")));
            String result = switch (method) {
                case "initialize" -> "{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{}}";
                case "tools/list" -> "{\"tools\":[{\"name\":\"add\",\"inputSchema\":{\"type\":\"object\"}}]}";
                case "tools/call" -> "{\"content\":[{\"type\":\"text\",\"text\":\"42\"}]}";
                default -> null;
            };
            if (result == null) {
                ex.sendResponseHeaders(202, -1);
            } else {
                byte[] b = ("{\"jsonrpc\":\"2.0\",\"id\":" + req.get("id") + ",\"result\":" + result + "}").getBytes();
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, b.length);
                ex.getResponseBody().write(b);
            }
            ex.close();
        });
        srv.start();
        try {
            var f = RouterTestSupportAccess.scriptedToolThenText("a", "calc__add", "{\"a\":1}", "The sum is 42");
            var props = new com.llmate.config.LlmateProperties();
            var s = new com.llmate.config.LlmateProperties.McpServer();
            s.setName("calc");
            s.setUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/mcp");
            props.getMcp().getServers().add(s);
            var c = new OpenAiResponsesController(f.gateway());
            c.setMcp(new McpRegistry(props));
            MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
            String tool = "{\"type\":\"mcp\",\"server_label\":\"calc\",\"server_url\":\"llmate_mcp/calc\",\"require_approval\":\"never\","
                    + "\"authorization\":\"tok-123\"}";
            var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                    .content("{\"model\":\"a/m\",\"input\":\"1+1?\",\"tools\":[" + tool + "]}"))
                    .andExpect(request().asyncStarted()).andReturn();
            String out = m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
            assertThat((String) JsonPath.read(out, "$.output[1].output")).isEqualTo("42");
            assertThat(authorizations).hasSizeGreaterThanOrEqualTo(2);
            assertThat(authorizations).allMatch("Bearer tok-123"::equals);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void mcpToolsAreListedCalledAndTheAnswerFollows() throws Exception {
        List<String> methods = new ArrayList<>();
        ObjectMapper om = new ObjectMapper();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/mcp", ex -> {
            Map<?, ?> req = om.readValue(ex.getRequestBody(), Map.class);
            String method = (String) req.get("method");
            methods.add(method);
            String result = switch (method) {
                case "initialize" -> "{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{}}";
                case "tools/list" -> "{\"tools\":[{\"name\":\"add\",\"description\":\"adds\",\"inputSchema\":{\"type\":\"object\"}},"
                        + "{\"name\":\"hidden\",\"inputSchema\":{\"type\":\"object\"}}]}";
                case "tools/call" -> "{\"content\":[{\"type\":\"text\",\"text\":\"42\"}]}";
                default -> null;
            };
            if (result == null) {
                ex.sendResponseHeaders(202, -1);
            } else {
                byte[] b = ("{\"jsonrpc\":\"2.0\",\"id\":" + req.get("id") + ",\"result\":" + result + "}").getBytes();
                ex.getResponseHeaders().add("Content-Type", "application/json");
                ex.sendResponseHeaders(200, b.length);
                ex.getResponseBody().write(b);
            }
            ex.close();
        });
        srv.start();
        try {
            var f = RouterTestSupportAccess.scriptedToolThenText("a", "calc__add", "{\"a\":1}", "The sum is 42");
            var props = new com.llmate.config.LlmateProperties();
            var s = new com.llmate.config.LlmateProperties.McpServer();
            s.setName("calc");
            s.setUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/mcp");
            props.getMcp().getServers().add(s);
            var c = new OpenAiResponsesController(f.gateway());
            c.setMcp(new McpRegistry(props));
            MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
            String tool = "{\"type\":\"mcp\",\"server_label\":\"calc\",\"server_url\":\"llmate_mcp/calc\",\"require_approval\":\"never\","
                    + "\"allowed_tools\":[\"add\"]}";
            var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                    .content("{\"model\":\"a/m\",\"input\":\"1+1?\",\"tools\":[" + tool + "]}"))
                    .andExpect(request().asyncStarted()).andReturn();
            String out = m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
            assertThat((String) JsonPath.read(out, "$.output[0].type")).isEqualTo("mcp_list_tools");
            assertThat((List<?>) JsonPath.read(out, "$.output[0].tools")).hasSize(1);
            assertThat((String) JsonPath.read(out, "$.output[1].type")).isEqualTo("mcp_call");
            assertThat((String) JsonPath.read(out, "$.output[1].output")).isEqualTo("42");
            assertThat((String) JsonPath.read(out, "$.output[1].name")).isEqualTo("add");
            assertThat((String) JsonPath.read(out, "$.output[2].content[0].text")).isEqualTo("The sum is 42");
            assertThat(methods).containsExactly("initialize", "notifications/initialized", "tools/list", "tools/call");

            var streamed = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                    .content("{\"model\":\"a/m\",\"input\":\"1+1?\",\"stream\":true,\"tools\":[" + tool + "]}"))
                    .andExpect(request().asyncStarted()).andReturn();
            m.perform(asyncDispatch(streamed)).andExpect(status().isOk());
            // MockMvc captures only the first SSE frames: check the replayed event order on the plain response
            @SuppressWarnings("unchecked")
            Map<String, Object> resp = om.readValue(out, Map.class);
            List<String> types = OpenAiResponsesController.replay(resp).map(e -> e.event()).collectList().block();
            assertThat(types).containsSubsequence("response.created", "response.mcp_list_tools.completed", "response.mcp_call_arguments.done",
                    "response.mcp_call.completed", "response.output_text.delta", "response.completed");

            var refused = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                    .content("{\"model\":\"a/m\",\"input\":\"x\",\"tools\":[{\"type\":\"mcp\",\"server_url\":\"llmate_mcp\","
                            + "\"require_approval\":\"sometimes\"}]}"))
                    .andExpect(request().asyncStarted()).andReturn();
            m.perform(asyncDispatch(refused)).andExpect(status().isBadRequest());
        } finally {
            srv.stop(0);
        }
    }
}
