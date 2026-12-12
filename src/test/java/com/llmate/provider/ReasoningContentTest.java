package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmChatResponse;
import com.llmate.model.LlmStreamChunk;
import com.llmate.provider.anthropic.AnthropicProviderAdapter;
import com.llmate.provider.groq.GroqProviderAdapter;
import com.llmate.provider.openaiwire.OpenAiWireMapper;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Reasoning / thinking text reaches the internal message ({@code reasoningContent}) and the stream ({@code reasoningDelta}). */
class ReasoningContentTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static HttpServer serve(String contentType, String body) throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            ex.getRequestBody().readAllBytes();
            byte[] out = body.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", contentType);
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        return srv;
    }

    private static String base(HttpServer srv) {
        return "http://127.0.0.1:" + srv.getAddress().getPort();
    }

    @Test
    void openAiCompatibleAnswerCarriesReasoningContent() throws Exception {
        HttpServer srv = serve("application/json", """
                {"id":"c1","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop",
                 "message":{"role":"assistant","content":"42","reasoning_content":"Adding six and seven gives 42."}}],
                 "usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8}}""");
        try {
            var adapter = new GroqProviderAdapter("k", base(srv));
            LlmChatResponse r = adapter.chat(LlmChatRequest.builder().model("m").userMessage("6*7?").build());
            assertThat(r.getChoices().get(0).getMessage().getContent()).isEqualTo("42");
            assertThat(r.getChoices().get(0).getMessage().getReasoningContent()).isEqualTo("Adding six and seven gives 42.");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void openAiCompatibleStreamYieldsReasoningDeltas() throws Exception {
        String body = """
                data: {"id":"x","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Think "},"finish_reason":null}]}

                data: {"id":"x","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"more."},"finish_reason":null}]}

                data: {"id":"x","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"content":"42"},"finish_reason":null}]}

                data: {"id":"x","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

                data: [DONE]

                """;
        HttpServer srv = serve("text/event-stream", body);
        try {
            var adapter = new GroqProviderAdapter("k", base(srv));
            List<LlmStreamChunk> chunks = adapter.chatStream(LlmChatRequest.builder().model("m").userMessage("6*7?").build())
                    .collectList().block(Duration.ofSeconds(10));
            String reasoning = chunks.stream().map(LlmStreamChunk::getReasoningDelta)
                    .filter(s -> s != null).reduce("", String::concat);
            String answer = chunks.stream().map(LlmStreamChunk::getDeltaContent).reduce("", String::concat);
            assertThat(reasoning).isEqualTo("Think more.");
            assertThat(answer).isEqualTo("42");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void anthropicThinkingBlockBecomesReasoningContent() throws Exception {
        HttpServer srv = serve("application/json", """
                {"id":"msg_1","type":"message","role":"assistant","model":"claude-x","content":[
                  {"type":"thinking","thinking":"The user asks for 6*7.","signature":"sig"},
                  {"type":"text","text":"42"}],
                 "stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":5}}""");
        try {
            var adapter = new AnthropicProviderAdapter(new Deployment("a", "g", "anthropic", "claude-x", "k", base(srv), 1));
            LlmChatResponse r = adapter.chat(LlmChatRequest.builder().model("claude-x").userMessage("6*7?").build());
            assertThat(r.getChoices().get(0).getMessage().getContent()).isEqualTo("42");
            assertThat(r.getChoices().get(0).getMessage().getReasoningContent()).isEqualTo("The user asks for 6*7.");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void anthropicThinkingAndRedactedBlocksAreKeptToEchoBack() throws Exception {
        HttpServer srv = serve("application/json", """
                {"id":"msg_1","type":"message","role":"assistant","model":"claude-x","content":[
                  {"type":"thinking","thinking":"The user asks for 6*7.","signature":"sig-1"},
                  {"type":"redacted_thinking","data":"opaque-data"},
                  {"type":"text","text":"42"}],
                 "stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":5}}""");
        try {
            var adapter = new AnthropicProviderAdapter(new Deployment("a", "g", "anthropic", "claude-x", "k", base(srv), 1));
            LlmChatResponse r = adapter.chat(LlmChatRequest.builder().model("claude-x").userMessage("6*7?").build());
            assertThat(r.getChoices().get(0).getMessage().getThinkingBlocks()).containsExactly(
                    Map.of("type", "thinking", "thinking", "The user asks for 6*7.", "signature", "sig-1"),
                    Map.of("type", "redacted_thinking", "data", "opaque-data"));
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void answerWithoutAnthropicThinkingHasNoThinkingBlocks() throws Exception {
        HttpServer srv = serve("application/json", """
                {"id":"c2","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop",
                 "message":{"role":"assistant","content":"hi","reasoning_content":"plain"}}]}""");
        try {
            var adapter = new GroqProviderAdapter("k", base(srv));
            LlmChatResponse r = adapter.chat(LlmChatRequest.builder().model("m").userMessage("hi").build());
            assertThat(r.getChoices().get(0).getMessage().getThinkingBlocks()).isNull();
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void answerWithoutReasoningLeavesItNull() throws Exception {
        HttpServer srv = serve("application/json", """
                {"id":"c2","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop",
                 "message":{"role":"assistant","content":"hi"}}]}""");
        try {
            var adapter = new GroqProviderAdapter("k", base(srv));
            LlmChatResponse r = adapter.chat(LlmChatRequest.builder().model("m").userMessage("hi").build());
            assertThat(r.getChoices().get(0).getMessage().getReasoningContent()).isNull();
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void wireMapperReadsReasoningContentOfAnswerAndDeltas() throws Exception {
        Map<String, Object> json = JSON.readValue("""
                {"id":"w1","model":"m","choices":[{"index":0,"finish_reason":"stop",
                 "message":{"role":"assistant","content":"42","reasoning_content":"Think."}}]}""", Map.class);
        assertThat(OpenAiWireMapper.chatResponse(json, "wire", "m").getChoices().get(0).getMessage().getReasoningContent())
                .isEqualTo("Think.");

        Map<String, Object> frame = JSON.readValue("""
                {"id":"w1","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"Hmm"},"finish_reason":null}]}""",
                Map.class);
        LlmStreamChunk chunk = OpenAiWireMapper.streamChunk(frame, "wire", "m", "s1");
        assertThat(chunk.getReasoningDelta()).isEqualTo("Hmm");
        assertThat(chunk.getDeltaContent()).isEmpty();
    }
}
