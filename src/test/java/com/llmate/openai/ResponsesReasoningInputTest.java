package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import com.llmate.model.MessageRole;
import com.llmate.provider.anthropic.AnthropicProviderAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** A signed reasoning input item is replayed as a thinking block of its assistant turn (LLMate_work-g0c.2). */
class ResponsesReasoningInputTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final Map<String, Object> THINKING = Map.of("type", "thinking", "thinking", "Add six and seven.",
            "signature", "sig-9");

    private static LlmChatRequest chat(List<Object> input) {
        Map<String, Object> body = Map.of("model", "claude-x", "input", input);
        return OpenAiController.toChatRequest(OpenAiResponsesController.toChatBody(body, List.of()), Map.of());
    }

    @Test
    void signedReasoningItemBecomesThinkingBlockOfTheAssistantTurn() {
        LlmChatRequest req = chat(List.of(
                Map.of("type", "message", "role", "user", "content", "6+7?"),
                Map.of("type", "reasoning", "id", "rs_1", "summary", List.of(Map.of("type", "summary_text",
                        "text", "Add six and seven.")), "encrypted_content", "sig-9"),
                Map.of("type", "message", "role", "assistant", "content", "13"),
                Map.of("type", "message", "role", "user", "content", "and 2?")));

        List<LlmMessage> msgs = req.getMessages();
        // the reasoning and the answer text of one turn form a single assistant message
        assertThat(msgs).hasSize(3);
        LlmMessage assistant = msgs.get(1);
        assertThat(assistant.getRole()).isEqualTo(MessageRole.ASSISTANT);
        assertThat(assistant.getThinkingBlocks()).containsExactly(THINKING);
        assertThat(assistant.getContent()).isEqualTo("13");
        assertThat(msgs.get(2).getContent()).isEqualTo("and 2?");
    }

    @Test
    void thinkingBlockStaysBeforeTheToolCallsOfTheSameTurn() {
        LlmChatRequest req = chat(List.of(
                Map.of("type", "message", "role", "user", "content", "6*7?"),
                Map.of("type", "reasoning", "id", "rs_1", "summary", List.of(Map.of("type", "summary_text",
                        "text", "Add six and seven.")), "encrypted_content", "sig-9"),
                Map.of("type", "function_call", "call_id", "call_1", "name", "multiply", "arguments", "{\"a\":6,\"b\":7}"),
                Map.of("type", "function_call_output", "call_id", "call_1", "output", "42")));

        List<LlmMessage> msgs = req.getMessages();
        assertThat(msgs).hasSize(3);
        LlmMessage assistant = msgs.get(1);
        assertThat(assistant.getThinkingBlocks()).containsExactly(THINKING);
        assertThat(assistant.getToolCalls()).extracting(c -> c.name()).containsExactly("multiply");
        assertThat(msgs.get(2).getRole()).isEqualTo(MessageRole.TOOL);
    }

    @Test
    void anthropicFakeReceivesTheReasoningAsThinkingBlock() throws Exception {
        String answer = """
                {"id":"msg_2","type":"message","role":"assistant","model":"claude-x","content":[
                  {"type":"text","text":"13 and 2 is 15."}],
                 "stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":5}}""";
        AtomicReference<String> requestBody = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            requestBody.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = answer.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            String base = "http://127.0.0.1:" + srv.getAddress().getPort();
            LlmChatRequest req = chat(List.of(
                    Map.of("type", "message", "role", "user", "content", "6+7?"),
                    Map.of("type", "reasoning", "id", "rs_1", "summary", List.of(Map.of("type", "summary_text",
                            "text", "Add six and seven.")), "encrypted_content", "sig-9"),
                    Map.of("type", "message", "role", "assistant", "content", "13"),
                    Map.of("type", "message", "role", "user", "content", "and 2?")));
            var adapter = new AnthropicProviderAdapter(new Deployment("a", "g", "anthropic", "claude-x", "k", base, 1));
            adapter.chat(req);

            JsonNode assistant = JSON.readTree(requestBody.get()).path("messages").get(1);
            assertThat(assistant.path("role").asText()).isEqualTo("assistant");
            JsonNode thinking = assistant.path("content").get(0);
            assertThat(thinking.path("type").asText()).isEqualTo("thinking");
            assertThat(thinking.path("thinking").asText()).isEqualTo("Add six and seven.");
            assertThat(thinking.path("signature").asText()).isEqualTo("sig-9");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void unsignedReasoningItemIsDroppedAsBefore() {
        LlmChatRequest req = chat(List.of(
                Map.of("type", "message", "role", "user", "content", "hi"),
                Map.of("type", "reasoning", "id", "rs_1", "summary", List.of(Map.of("type", "summary_text", "text", "t")))));

        assertThat(req.getMessages()).hasSize(1);
        assertThat(req.getMessages().get(0).getRole()).isEqualTo(MessageRole.USER);
    }
}
