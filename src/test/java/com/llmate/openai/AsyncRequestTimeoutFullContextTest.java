package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.resttestclient.TestRestTemplate;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.context.TestPropertySource;

/**
 * An async request (Mono handler) running past spring.mvc.async.request-timeout is an OpenAI-shaped 504 on /v1 and an
 * ErrorDto 504 on the native API, not a 500 "internal error" (LLMate_work-8cn). The default (10m) is in
 * LLMateApplication.DEFAULT_PROPERTIES; here 1s against an upstream that answers after 3s.
 */
@org.springframework.boot.resttestclient.autoconfigure.AutoConfigureTestRestTemplate
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
@TestPropertySource(properties = {
        "llmate.providers.openai.enabled=false", "llmate.providers.anthropic.enabled=false",
        "llmate.providers.ollama.enabled=false", "llmate.providers.mistral.enabled=false",
        "spring.ai.openai.api-key=k", "spring.ai.anthropic.api-key=k", "spring.ai.ollama.base-url=http://localhost:19999",
        "spring.ai.mistralai.api-key=k",
        "spring.autoconfigure.exclude=org.springframework.boot.jdbc.autoconfigure.DataSourceAutoConfiguration",
        "logging.level.com.llmate=WARN", "logging.level.org.springframework.ai=WARN",
        "spring.mvc.async.request-timeout=1s"
})
class AsyncRequestTimeoutFullContextTest {

    static final HttpServer UPSTREAM = slowUpstream();

    static HttpServer slowUpstream() {
        try {
            HttpServer s = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
            s.createContext("/", ex -> {
                try {
                    Thread.sleep(3000);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
                byte[] b = ("{\"id\":\"c\",\"object\":\"chat.completion\",\"created\":1,\"model\":\"slow\",\"choices\":[{\"index\":0,"
                        + "\"message\":{\"role\":\"assistant\",\"content\":\"late\"},\"finish_reason\":\"stop\"}]}")
                        .getBytes(StandardCharsets.UTF_8);
                ex.getResponseHeaders().add("Content-Type", "application/json");
                try {
                    ex.sendResponseHeaders(200, b.length);
                    ex.getResponseBody().write(b);
                } catch (java.io.IOException ignored) {
                    // the gateway gave up
                }
                ex.close();
            });
            s.setExecutor(java.util.concurrent.Executors.newCachedThreadPool());
            s.start();
            return s;
        } catch (java.io.IOException e) {
            throw new IllegalStateException(e);
        }
    }

    @DynamicPropertySource
    static void upstream(DynamicPropertyRegistry r) {
        // all of the list in one property source: lists do not merge across sources
        r.add("llmate.model-list[0].name", () -> "slow");
        r.add("llmate.model-list[0].provider", () -> "openai-compatible");
        r.add("llmate.model-list[0].model", () -> "slow");
        r.add("llmate.model-list[0].api-key", () -> "k");
        r.add("llmate.model-list[0].base-url", () -> "http://127.0.0.1:" + UPSTREAM.getAddress().getPort() + "/v1");
    }

    @AfterAll
    static void stop() {
        UPSTREAM.stop(0);
    }

    @Autowired
    TestRestTemplate rest;

    @Test
    @SuppressWarnings("unchecked")
    void slowChatCompletionIsAnOpenAi504() {
        var r = rest.postForEntity("/v1/chat/completions",
                Map.of("model", "slow", "messages", List.of(Map.of("role", "user", "content", "x"))), Map.class);
        assertThat(r.getStatusCode().value()).isEqualTo(504);
        Map<String, Object> e = (Map<String, Object>) r.getBody().get("error");
        assertThat(e.get("type")).isEqualTo("timeout");
        assertThat(e.get("code")).isEqualTo("timeout");
        assertThat((String) e.get("message")).contains("spring.mvc.async.request-timeout");
    }

    @Test
    void theDefaultIsTenMinutes() {
        assertThat(com.llmate.LLMateApplication.DEFAULT_PROPERTIES).containsEntry("spring.mvc.async.request-timeout", "10m");
    }
}
