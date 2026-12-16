package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmStreamChunk;
import com.llmate.provider.groq.GroqProviderAdapter;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import org.junit.jupiter.api.Test;

/** A streamed {@code delta.refusal} from an OpenAI-style upstream reaches the stream as {@code refusalDelta}. */
class RefusalStreamTest {

    private static HttpServer serve(String body) throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            ex.getRequestBody().readAllBytes();
            byte[] out = body.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "text/event-stream");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        return srv;
    }

    @Test
    void openAiCompatibleStreamYieldsRefusalDeltas() throws Exception {
        String body = """
                data: {"id":"x","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"role":"assistant","refusal":"I can't "},"finish_reason":null}]}

                data: {"id":"x","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"refusal":"help."},"finish_reason":null}]}

                data: {"id":"x","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

                data: [DONE]

                """;
        HttpServer srv = serve(body);
        try {
            var adapter = new GroqProviderAdapter("k", "http://127.0.0.1:" + srv.getAddress().getPort());
            List<LlmStreamChunk> chunks = adapter.chatStream(LlmChatRequest.builder().model("m").userMessage("hack it").build())
                    .collectList().block(Duration.ofSeconds(10));
            String refusal = chunks.stream().map(LlmStreamChunk::getRefusalDelta)
                    .filter(s -> s != null).reduce("", String::concat);
            assertThat(refusal).isEqualTo("I can't help.");
        } finally {
            srv.stop(0);
        }
    }
}
