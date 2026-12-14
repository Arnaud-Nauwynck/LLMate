package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import com.llmate.provider.openai.OpenAiProviderAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** image_url.detail (LLMate_work-a4u.9): Spring AI drops it, so requests that set it reach the upstream through the wire path. */
class OpenAiImageDetailWireTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String ANSWER = """
        {"id":"x","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop",
         "message":{"role":"assistant","content":"a cat"}}],
         "usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}""";

    private static LlmChatRequest request(String detail) {
        LlmMessage user = LlmMessage.builder().role(com.llmate.model.MessageRole.USER).content("what is this?")
                .images(List.of("https://example.test/cat.png"))
                .imageDetails(detail == null ? null : java.util.Arrays.asList(detail)).build();
        return LlmChatRequest.builder().model("gpt-x").messages(List.of(user)).build();
    }

    /** Runs one chat call against a fake OpenAI upstream and returns the JSON body it received. */
    private static JsonNode sent(LlmChatRequest req) throws Exception {
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = ANSWER.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            String base = "http://127.0.0.1:" + srv.getAddress().getPort() + "/v1";
            new OpenAiProviderAdapter(new Deployment("d", "g", "openai", "gpt-x", "k", base, 1)).chat(req);
            return JSON.readTree(body.get());
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void detailSetOnAnImageReachesTheUpstreamImageUrlPart() throws Exception {
        JsonNode part = sent(request("low")).path("messages").get(0).path("content").get(1);
        assertThat(part.path("type").asText()).isEqualTo("image_url");
        assertThat(part.path("image_url").path("url").asText()).isEqualTo("https://example.test/cat.png");
        assertThat(part.path("image_url").path("detail").asText()).isEqualTo("low");
    }

    @Test
    void withoutDetailTheRequestStaysOnSpringAiAndNothingIsAdded() throws Exception {
        JsonNode part = sent(request(null)).path("messages").get(0).path("content").get(1);
        assertThat(part.path("type").asText()).isEqualTo("image_url");
        assertThat(part.path("image_url").has("detail")).isFalse();
    }
}
