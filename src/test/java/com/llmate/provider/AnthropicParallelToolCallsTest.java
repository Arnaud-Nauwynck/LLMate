package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmChatRequest;
import com.llmate.provider.anthropic.AnthropicProviderAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** OpenAI {@code parallel_tool_calls:false} reaches Anthropic as {@code tool_choice.disable_parallel_tool_use} (LiteLLM). */
class AnthropicParallelToolCallsTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String ANSWER = """
            {"id":"msg_1","type":"message","role":"assistant","model":"claude-x","content":[
              {"type":"text","text":"sunny"}],
             "stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":5}}""";

    private static JsonNode send(Map<String, Object> providerOptions) throws Exception {
        AtomicReference<String> requestBody = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            requestBody.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = ANSWER.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            String base = "http://127.0.0.1:" + srv.getAddress().getPort();
            var adapter = new AnthropicProviderAdapter(new Deployment("a", "g", "anthropic", "claude-x", "k", base, 1));
            LlmChatRequest req = LlmChatRequest.builder().model("claude-x").userMessage("weather in two cities?")
                    .tools(List.of(Map.of("type", "function", "function", Map.of("name", "weather", "description", "d",
                            "parameters", Map.of("type", "object")))))
                    .providerOptions(providerOptions)
                    .build();
            adapter.chat(req);
            return JSON.readTree(requestBody.get());
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void parallelToolCallsFalseDisablesParallelToolUse() throws Exception {
        JsonNode body = send(Map.of("parallel_tool_calls", false));
        assertThat(body.path("tool_choice").path("disable_parallel_tool_use").asBoolean()).isTrue();
    }

    @Test
    void parallelToolCallsDefaultLeavesParallelToolUseEnabled() throws Exception {
        JsonNode body = send(Map.of());
        assertThat(body.path("tool_choice").path("disable_parallel_tool_use").asBoolean(false)).isFalse();
    }
}
