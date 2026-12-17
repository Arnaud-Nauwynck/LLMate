package com.llmate;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.EnableConfigurationProperties;

/**
 * ██╗ ██╗ ███╗ ███╗ █████╗ ████████╗███████╗
 * ██║ ██║ ████╗ ████║██╔══██╗╚══██╔══╝██╔════╝
 * ██║ ██║ ██╔████╔██║███████║ ██║ █████╗
 * ██║ ██║ ██║╚██╔╝██║██╔══██║ ██║ ██╔══╝
 * ███████╗███████╗██║ ╚═╝ ██║██║ ██║ ██║ ███████╗
 * ╚══════╝╚══════╝╚═╝ ╚═╝╚═╝ ╚═╝ ╚═╝ ╚══════╝
 *
 * Universal AI Gateway for Java — LiteLLM for the JVM
 * https://llmate.com
 *
 * One server. Multiple LLM providers. Unified REST API.
 *
 * ─────────────────────────────────────────────────────
 * Supported Providers (configure in application.properties):
 *
 * ● OpenAI gpt-4o, gpt-4o-mini, text-embedding-3-small, ...
 * ● Anthropic claude-3-5-sonnet, claude-3-opus, claude-3-haiku, ...
 * ● Ollama llama3.2, mistral, phi3, gemma2, ... (local, FREE)
 *
 * ─────────────────────────────────────────────────────
 * API Endpoints:
 *
 * POST /api/v1/chat → Blocking chat completion
 * POST /api/v1/chat/stream → Streaming chat (SSE / token-by-token)
 * POST /api/v1/embed → Text embeddings
 * GET /api/v1/providers → List active providers + capabilities
 * GET /api/v1/models → List model aliases & routing table
 * GET /api/v1/health → Gateway health summary
 * GET /actuator/health → Spring Boot health (incl. provider status)
 * GET /actuator/prometheus → Prometheus metrics for Grafana
 *
 * ─────────────────────────────────────────────────────
 * Quick Start:
 *
 * export OPENAI_API_KEY=sk-...
 * export ANTHROPIC_API_KEY=sk-ant-...
 * mvn spring-boot:run
 *
 * curl -X POST http://localhost:8080/api/v1/chat \
 * -H "Content-Type: application/json" \
 * -d '{"model":"fast","messages":[{"role":"user","content":"Hello LLMate!"}]}'
 * ─────────────────────────────────────────────────────
 */
@SpringBootApplication(exclude = {
        // JDBC is on the classpath (postgresql driver): without spring.datasource.url Boot would fail to start;
        // DataSourceWhenConfigured brings it back when a URL is set (llmate.store.type=jdbc may use that DataSource)
        org.springframework.boot.jdbc.autoconfigure.DataSourceAutoConfiguration.class,
        org.springframework.ai.vectorstore.pgvector.autoconfigure.PgVectorStoreAutoConfiguration.class
})
public class LLMateApplication {

    /**
     * Defaults, at the lowest precedence so users can still override them.
     * <ul>
     * <li>The router owns retries: Spring AI's own RetryTemplate (10 attempts, up to 3 min of backoff) must not run
     * underneath it.</li>
     * <li>Audio uploads (/audio/transcriptions): OpenAI's 25 MB limit instead of Spring's 1 MB default.</li>
     * <li>Async requests (the Mono/Flux handlers: chat, streams, the Responses tool loops): 10 minutes, like LiteLLM's
     * request timeout, instead of the servlet container's 30 s, which cut slow models and long tool runs with a 500.</li>
     * </ul>
     */
    public static final java.util.Map<String, Object> DEFAULT_PROPERTIES = java.util.Map.of(
            "spring.ai.retry.max-attempts", "1",
            "spring.servlet.multipart.max-file-size", "25MB",
            "spring.servlet.multipart.max-request-size", "26MB",
            "spring.mvc.async.request-timeout", "10m",
            // Spring AI builds these chat models at startup and refuses an empty key; LLMate only uses them when
            // llmate.providers.<name>.enabled=true. The usual environment variables, else a placeholder.
            "spring.ai.openai.api-key", "${OPENAI_API_KEY:unset}",
            "spring.ai.anthropic.api-key", "${ANTHROPIC_API_KEY:unset}",
            "spring.ai.mistralai.api-key", "${MISTRAL_API_KEY:unset}");

    /** Spring Boot's DataSource, only when {@code spring.datasource.url} is set (excluded above otherwise). */
    @org.springframework.context.annotation.Configuration(proxyBeanMethods = false)
    @org.springframework.boot.autoconfigure.condition.ConditionalOnProperty("spring.datasource.url")
    @org.springframework.context.annotation.Import(
            org.springframework.boot.jdbc.autoconfigure.DataSourceAutoConfiguration.class)
    static class DataSourceWhenConfigured {
    }

    public static void main(String[] args) {
        System.out.println("""
                +======================================================+
                |         LLMate - Universal AI Gateway                 |
                |         The LiteLLM for Java                          |
                |         Starting on http://localhost:8080             |
                +======================================================+
                """);
        application().run(args);
    }

    /** The application as {@code main} runs it, with {@link #DEFAULT_PROPERTIES}. */
    public static SpringApplication application() {
        SpringApplication app = new SpringApplication(LLMateApplication.class);
        app.setDefaultProperties(DEFAULT_PROPERTIES);
        return app;
    }
}
