package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Map;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.resttestclient.TestRestTemplate;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.TestPropertySource;

/**
 * With the real advice ordering (LLMate_work-o8q): /v1 errors are OpenAI-shaped, the native API keeps its ErrorDto.
 * Standalone MockMvc tests miss this, since there only the advice under test exists.
 */
@org.springframework.boot.resttestclient.autoconfigure.AutoConfigureTestRestTemplate
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
@TestPropertySource(properties = {
        "llmate.providers.openai.enabled=false", "llmate.providers.anthropic.enabled=false",
        "llmate.providers.ollama.enabled=false", "llmate.providers.mistral.enabled=false",
        "spring.ai.openai.api-key=k", "spring.ai.anthropic.api-key=k", "spring.ai.ollama.base-url=http://localhost:19999",
        "spring.ai.mistralai.api-key=k",
        "spring.autoconfigure.exclude=org.springframework.boot.jdbc.autoconfigure.DataSourceAutoConfiguration",
        "logging.level.com.llmate=WARN", "logging.level.org.springframework.ai=WARN"
})
class OpenAiErrorShapeFullContextTest {

    @Autowired
    TestRestTemplate rest;

    @SuppressWarnings("unchecked")
    private Map<String, Object> error(String path, Map<String, Object> body, int status) {
        var r = rest.postForEntity(path, body, Map.class);
        assertThat(r.getStatusCode().value()).isEqualTo(status);
        assertThat(r.getBody().get("error")).as("error object").isInstanceOf(Map.class);
        return (Map<String, Object>) r.getBody().get("error");
    }

    @Test
    void badRequestOnResponsesIsAnOpenAi400() {
        Map<String, Object> e = error("/v1/responses", Map.of("model", "m"), 400);
        assertThat(e.get("message")).isEqualTo("'input' is a required property");
    }

    @Test
    void unknownModelOnChatIsAnOpenAiError() {
        var r = rest.postForEntity("/v1/chat/completions",
                Map.of("model", "nope", "messages", java.util.List.of(Map.of("role", "user", "content", "x"))), Map.class);
        assertThat(r.getStatusCode().is4xxClientError()).isTrue();
        assertThat(r.getBody().get("error")).isInstanceOf(Map.class);
    }

    @Test
    void nativeApiKeepsItsErrorDto() {
        var r = rest.postForEntity("/api/v1/chat", Map.of("model", "nope", "messages",
                java.util.List.of(Map.of("role", "user", "content", "x"))), Map.class);
        assertThat(r.getBody().get("error")).isInstanceOf(String.class);
    }
}
