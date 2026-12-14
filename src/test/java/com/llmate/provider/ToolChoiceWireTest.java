package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmChatRequest;
import com.llmate.provider.anthropic.AnthropicProviderAdapter;
import com.llmate.provider.googlegenai.GoogleGenAiProviderAdapter;
import com.llmate.provider.mistral.MistralProviderAdapter;
import com.llmate.provider.ollama.OllamaProviderAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Each native adapter, against a fake upstream, sends the request's tool_choice in its own wire shape: Anthropic
 * {@code any} / {@code tool}, Mistral {@code any}, Gemini (OpenAI-compatible) the named function object.
 */
class ToolChoiceWireTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String OPENAI_ANSWER = """
        {"id":"x","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop",
         "message":{"role":"assistant","content":"ok"}}],
         "usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}""";

    private static final String ANTHROPIC_ANSWER = """
        {"id":"msg_1","type":"message","role":"assistant","model":"claude-x","content":[{"type":"text","text":"ok"}],
         "stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":5}}""";

    private static final String OLLAMA_ANSWER = """
        {"model":"m","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"ok"},"done":true,
         "done_reason":"stop","prompt_eval_count":5,"eval_count":3}""";

    private static final Map<String, Object> NAMED = Map.of("type", "function", "function", Map.of("name", "weather"));

    private static LlmChatRequest request(Object toolChoice) {
        return LlmChatRequest.builder().model("m").userMessage("weather in Paris?")
                .tools(List.of(Map.of("type", "function", "function", Map.of("name", "weather", "description", "d",
                        "parameters", Map.of("type", "object")))))
                .toolChoice(toolChoice).build();
    }

    /** Runs one chat call against a fake upstream and returns the JSON body the adapter sent. */
    private static JsonNode sent(String answer, Object toolChoice, Function<String, Object> adapterFactory) throws Exception {
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = answer.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            String base = "http://127.0.0.1:" + srv.getAddress().getPort();
            Object adapter = adapterFactory.apply(base);
            ((LlmProviderAdapter) adapter).chat(request(toolChoice));
            return JSON.readTree(body.get());
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void anthropicRequiredIsAnyAndNamedIsTool() throws Exception {
        var anthropic = (Function<String, Object>) base ->
                new AnthropicProviderAdapter(new Deployment("a", "g", "anthropic", "claude-x", "k", base, 1));
        assertThat(sent(ANTHROPIC_ANSWER, "required", anthropic).path("tool_choice").path("type").asText()).isEqualTo("any");
        JsonNode named = sent(ANTHROPIC_ANSWER, NAMED, anthropic).path("tool_choice");
        assertThat(named.path("type").asText()).isEqualTo("tool");
        assertThat(named.path("name").asText()).isEqualTo("weather");
    }

    @Test
    void mistralRequiredIsAnyOnTheWire() throws Exception {
        JsonNode body = sent(OPENAI_ANSWER, "required",
                base -> new MistralProviderAdapter(new Deployment("a", "g", "mistral", "mistral-x", "k", base, 1)));
        assertThat(body.path("tool_choice").asText()).isEqualTo("any");
    }

    @Test
    void geminiForwardsTheNamedFunctionObject() throws Exception {
        JsonNode body = sent(OPENAI_ANSWER, NAMED, base -> new GoogleGenAiProviderAdapter("k", base));
        assertThat(body.path("tool_choice").path("type").asText()).isEqualTo("function");
        assertThat(body.path("tool_choice").path("function").path("name").asText()).isEqualTo("weather");
    }

    @Test
    void anthropicNoneIsSentAsNoneChoice() throws Exception {
        JsonNode body = sent(ANTHROPIC_ANSWER, "none",
                base -> new AnthropicProviderAdapter(new Deployment("a", "g", "anthropic", "claude-x", "k", base, 1)));
        assertThat(body.path("tool_choice").path("type").asText()).isEqualTo("none");
    }

    @Test
    void mistralNoneIsSentAsNoneOnTheWire() throws Exception {
        JsonNode body = sent(OPENAI_ANSWER, "none",
                base -> new MistralProviderAdapter(new Deployment("a", "g", "mistral", "mistral-x", "k", base, 1)));
        assertThat(body.path("tool_choice").asText()).isEqualTo("none");
    }

    /** Ollama's chat API has no tool choice: the adapter never sends one, whatever the request asks (the gateway refuses or drops). */
    @Test
    void ollamaNeverSendsAToolChoice() throws Exception {
        for (Object choice : List.of("auto", "required", "none", NAMED)) {
            JsonNode body = sent(OLLAMA_ANSWER, choice,
                    base -> new OllamaProviderAdapter(new Deployment("a", "g", "ollama", "llama", "k", base, 1)));
            assertThat(body.has("tool_choice")).as(String.valueOf(choice)).isFalse();
            assertThat(body.path("tools").isArray()).isTrue();
        }
    }
}
