package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import com.llmate.model.MessageRole;
import com.llmate.provider.openaicompat.GenericOpenAiCompatibleAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/**
 * image_url.detail on openai-compatible and azure-openai deployments (LLMate_work-2z8): Spring AI drops it, so requests
 * that set it reach the upstream through the wire path, in the deployment's own URL style.
 */
class CompatImageDetailWireTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String ANSWER = """
        {"id":"x","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop",
         "message":{"role":"assistant","content":"a cat"}}],
         "usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}""";

    private static LlmChatRequest request(String model, String detail) {
        LlmMessage user = LlmMessage.builder().role(MessageRole.USER).content("what is this?")
                .images(List.of("https://example.test/cat.png"))
                .imageDetails(detail == null ? null : java.util.Arrays.asList(detail)).build();
        return LlmChatRequest.builder().model(model).messages(List.of(user)).build();
    }

    /** What the fake upstream received: the request line and the JSON body. */
    private record Seen(String target, JsonNode body) {}

    private static Seen chat(boolean azure, String detail) throws Exception {
        AtomicReference<String> target = new AtomicReference<>();
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            target.set(ex.getRequestURI().toString());
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = ANSWER.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            String host = "http://127.0.0.1:" + srv.getAddress().getPort();
            String model = azure ? "my-gpt4o" : "gpt-x";
            if (azure) {
                var d = new Deployment("az-1", "g", "azure-openai", model, "az-key", host, 1, 1, 0, 0, 0, null, null,
                        Map.of(Deployment.API_VERSION, "2024-06-01"));
                new GenericOpenAiCompatibleAdapter.AzureFactory().create(d, Duration.ofSeconds(5))
                        .chat(request(model, detail));
            } else {
                var d = new Deployment("oc-1", "g", "openai-compatible", model, "k", host + "/v1", 1);
                new GenericOpenAiCompatibleAdapter.Factory().create(d, Duration.ofSeconds(5))
                        .chat(request(model, detail));
            }
            return new Seen(target.get(), JSON.readTree(body.get()));
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void openAiCompatibleDetailReachesTheUpstreamImageUrlPart() throws Exception {
        Seen seen = chat(false, "low");
        assertThat(seen.target()).isEqualTo("/v1/chat/completions");
        JsonNode part = seen.body().path("messages").get(0).path("content").get(1);
        assertThat(part.path("type").asText()).isEqualTo("image_url");
        assertThat(part.path("image_url").path("url").asText()).isEqualTo("https://example.test/cat.png");
        assertThat(part.path("image_url").path("detail").asText()).isEqualTo("low");
    }

    @Test
    void azureDetailReachesTheDeploymentPathWithImageUrlDetail() throws Exception {
        Seen seen = chat(true, "high");
        assertThat(seen.target()).startsWith("/openai/deployments/my-gpt4o/chat/completions?api-version=2024-06-01");
        JsonNode part = seen.body().path("messages").get(0).path("content").get(1);
        assertThat(part.path("image_url").path("detail").asText()).isEqualTo("high");
    }

    @Test
    void withoutDetailTheOpenAiCompatibleRequestStaysOnSpringAiAndNothingIsAdded() throws Exception {
        Seen seen = chat(false, null);
        JsonNode part = seen.body().path("messages").get(0).path("content").get(1);
        assertThat(part.path("type").asText()).isEqualTo("image_url");
        assertThat(part.path("image_url").has("detail")).isFalse();
    }
}
