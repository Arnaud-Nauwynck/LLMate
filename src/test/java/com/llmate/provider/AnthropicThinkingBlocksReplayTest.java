package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.dto.ChatMessageDto;
import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import com.llmate.model.LlmToolCall;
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

/** The thinking blocks of an assistant history turn are resent to Anthropic before its tool calls (LLMate_work-a4u.4). */
class AnthropicThinkingBlocksReplayTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String ANSWER = """
            {"id":"msg_2","type":"message","role":"assistant","model":"claude-x","content":[
              {"type":"text","text":"6*7 is 42."}],
             "stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":5}}""";

    @Test
    void thinkingBlockIsResentBeforeToolUseInSecondTurn() throws Exception {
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
            LlmChatRequest req = LlmChatRequest.builder().model("claude-x").messages(List.of(
                    LlmMessage.user("6*7?"),
                    LlmMessage.builder().role(MessageRole.ASSISTANT).content("")
                            .toolCalls(List.of(new LlmToolCall("toolu_1", "multiply", "{\"a\":6,\"b\":7}")))
                            .thinkingBlocks(List.of(Map.of("type", "thinking", "thinking", "Use the multiply tool.",
                                    "signature", "sig-1")))
                            .build(),
                    LlmMessage.builder().role(MessageRole.TOOL).content("42").toolCallId("toolu_1").build()))
                    .build();

            assertThat(adapter.chat(req).getChoices().get(0).getMessage().getContent()).isEqualTo("6*7 is 42.");

            JsonNode assistant = JSON.readTree(requestBody.get()).path("messages").get(1);
            assertThat(assistant.path("role").asText()).isEqualTo("assistant");
            List<String> types = new java.util.ArrayList<>();
            assistant.path("content").forEach(b -> types.add(b.path("type").asText()));
            assertThat(types).containsExactly("thinking", "tool_use");
            JsonNode thinking = assistant.path("content").get(0);
            assertThat(thinking.path("thinking").asText()).isEqualTo("Use the multiply tool.");
            assertThat(thinking.path("signature").asText()).isEqualTo("sig-1");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void redactedThinkingBlockIsResentWithItsData() throws Exception {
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
            LlmChatRequest req = LlmChatRequest.builder().model("claude-x").messages(List.of(
                    LlmMessage.user("6*7?"),
                    LlmMessage.builder().role(MessageRole.ASSISTANT).content("")
                            .toolCalls(List.of(new LlmToolCall("toolu_1", "multiply", "{}")))
                            .thinkingBlocks(List.of(Map.of("type", "redacted_thinking", "data", "opaque-data")))
                            .build(),
                    LlmMessage.builder().role(MessageRole.TOOL).content("42").toolCallId("toolu_1").build()))
                    .build();
            adapter.chat(req);

            JsonNode thinking = JSON.readTree(requestBody.get()).path("messages").get(1).path("content").get(0);
            assertThat(thinking.path("type").asText()).isEqualTo("redacted_thinking");
            assertThat(thinking.path("data").asText()).isEqualTo("opaque-data");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void chatHistoryAcceptsThinkingBlocksOfAssistantMessage() throws Exception {
        ChatMessageDto dto = JSON.readValue("""
                {"role":"assistant","content":"","thinking_blocks":[{"type":"thinking","thinking":"t","signature":"s"}]}""",
                ChatMessageDto.class);
        LlmMessage m = dto.toModel();
        assertThat(m.getRole()).isEqualTo(MessageRole.ASSISTANT);
        assertThat(m.getThinkingBlocks()).containsExactly(Map.of("type", "thinking", "thinking", "t", "signature", "s"));

        ChatMessageDto user = JSON.readValue("""
                {"role":"user","content":"hi","thinking_blocks":[{"type":"thinking","thinking":"t","signature":"s"}]}""",
                ChatMessageDto.class);
        assertThat(user.toModel().getThinkingBlocks()).isNull();
    }
}
