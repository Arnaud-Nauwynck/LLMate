package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmCapability;
import com.llmate.provider.openaicompat.OpenAiCompatibleProviderAdapter;
import com.llmate.provider.deepseek.DeepSeekProviderAdapter;
import com.llmate.provider.googlegenai.GoogleGenAiProviderAdapter;
import com.llmate.provider.huggingface.HuggingFaceProviderAdapter;
import com.llmate.provider.minimax.MiniMaxProviderAdapter;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * LLMate_work-gex.7: OpenAI-compatible adapters that map tools (OpenAiChatSupport.applyTools) must advertise
 * TOOL_CALLING. Each one is checked against a mock upstream: the tool definitions are sent and a tool_call answer comes back.
 */
class CompatToolCallingFlagTest {

    private static final String TOOL_CALL_ANSWER = """
        {"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"m","choices":[
          {"index":0,"message":{"role":"assistant","content":null,"tool_calls":[
            {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":\\"Paris\\"}"}}]},
           "finish_reason":"tool_calls"}],
         "usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}""";

    private static void assertToolCallingRoundTrip(Function<String, OpenAiCompatibleProviderAdapter> factory) throws Exception {
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = TOOL_CALL_ANSWER.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = factory.apply("http://127.0.0.1:" + srv.getAddress().getPort());
            var req = OpenAiController.toChatRequest(Map.of("model", "m",
                    "messages", List.of(Map.of("role", "user", "content", "weather in Paris?")),
                    "tools", List.of(Map.of("type", "function", "function", Map.of("name", "get_weather",
                            "parameters", Map.of("type", "object", "properties", Map.of("city", Map.of("type", "string")))))),
                    "tool_choice", "auto"), Map.of());
            req.setModel("m");
            var r = adapter.chat(req);
            assertThat(body.get()).contains("\"tools\"").contains("get_weather");
            assertThat(r.getChoices().get(0).getMessage().getToolCalls()).isNotEmpty();
            assertThat(adapter.capabilities()).as(adapter.providerId() + " advertises TOOL_CALLING")
                    .contains(LlmCapability.TOOL_CALLING);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void deepSeekMapsToolsAndAdvertisesToolCalling() throws Exception {
        assertToolCallingRoundTrip(url -> new DeepSeekProviderAdapter("k", url));
    }

    @Test
    void googleGenAiMapsToolsAndAdvertisesToolCalling() throws Exception {
        assertToolCallingRoundTrip(url -> new GoogleGenAiProviderAdapter("k", url));
    }

    @Test
    void huggingFaceMapsToolsAndAdvertisesToolCalling() throws Exception {
        assertToolCallingRoundTrip(url -> new HuggingFaceProviderAdapter("k", url));
    }

    @Test
    void miniMaxMapsToolsAndAdvertisesToolCalling() throws Exception {
        assertToolCallingRoundTrip(url -> new MiniMaxProviderAdapter("k", url));
    }
}
