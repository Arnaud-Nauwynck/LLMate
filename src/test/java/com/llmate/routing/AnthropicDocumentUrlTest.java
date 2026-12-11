package com.llmate.routing;

import static com.llmate.routing.RouterTestSupport.*;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.dto.ChatMessageDto;
import com.llmate.exception.LlmException;
import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import com.llmate.provider.anthropic.AnthropicProviderAdapter;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** A {@code file} part whose {@code file_id} is a URL reaches Anthropic as a document URL (LiteLLM {@code document_url}). */
class AnthropicDocumentUrlTest {

    private static final String URL = "https://example.com/report.pdf";

    private static LlmMessage message(String file) throws Exception {
        return new ObjectMapper().readValue("""
            {"role":"user","content":[{"type":"text","text":"summarise"},{"type":"file","file":%s}]}""".formatted(file),
                ChatMessageDto.class).toModel();
    }

    @Test
    void urlFileIdIsSentAsADocumentUrlBlock() throws Exception {
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = """
                {"id":"msg_1","type":"message","role":"assistant","model":"claude-x","content":[{"type":"text","text":"ok"}],
                 "stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}""".getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new AnthropicProviderAdapter(new Deployment("a", "g", "anthropic", "claude-x", "k",
                    "http://127.0.0.1:" + srv.getAddress().getPort(), 1));
            adapter.chat(LlmChatRequest.builder().model("claude-x").message(message("{\"file_id\":\"" + URL + "\"}")).build());
            assertThat(body.get()).contains("\"type\":\"document\"").contains("\"type\":\"url\"").contains("\"url\":\"" + URL + "\"");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void onlyUrlFileIdsWithoutFormatPassToAnthropic() throws Exception {
        FakeAdapter anthropic = new FakeAdapter("anthropic").thenOk("ok");
        Rig rig = new Rig().build(anthropic);
        rig.gateway.chat(LlmChatRequest.builder().provider("anthropic").model("claude-x")
                .message(message("{\"file_id\":\"" + URL + "\"}")).build());
        assertThat(anthropic.calls.get(0).getMessages().get(0).getFiles()).containsExactly(Map.of("file_id", URL));

        FakeAdapter refused = new FakeAdapter("anthropic").thenOk("never");
        Rig strict = new Rig().build(refused);
        assertThatThrownBy(() -> strict.gateway.chat(LlmChatRequest.builder().provider("anthropic").model("claude-x")
                .message(message("{\"file_id\":\"file-abc\"}")).build()))
                .isInstanceOf(LlmException.class).hasMessageContaining("file_id");
        assertThat(refused.calls).isEmpty();

        FakeAdapter openai = new FakeAdapter("openai").thenOk("never");
        Rig other = new Rig().build(openai);
        assertThatThrownBy(() -> other.gateway.chat(LlmChatRequest.builder().provider("openai").model("gpt-4o")
                .message(message("{\"file_id\":\"" + URL + "\"}")).build())).isInstanceOf(LlmException.class);
    }
}
