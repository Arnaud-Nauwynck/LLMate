package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmCapability;
import com.llmate.model.LlmModerationRequest;
import com.llmate.provider.openaicompat.GenericOpenAiCompatibleAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.junit.jupiter.api.Test;

/** An {@code azure-openai} deployment moderates text and image parts through its deployment's {@code /moderations} path. */
class AzureImageModerationWireTest {

    @Test
    void azureDeploymentSendsImagePartsToItsModerationPath() throws Exception {
        Map<String, String> seen = new ConcurrentHashMap<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            seen.put("path", ex.getRequestURI().getPath());
            seen.put("query", ex.getRequestURI().getQuery());
            seen.put("apiKeyHeader", String.valueOf(ex.getRequestHeaders().getFirst("api-key")));
            seen.put("body", new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = ("{\"id\":\"modr-1\",\"model\":\"omni-moderation-latest\",\"results\":[{\"flagged\":true,"
                    + "\"categories\":{\"violence\":true,\"sexual\":false},\"category_scores\":{\"violence\":0.8,\"sexual\":0.0},"
                    + "\"category_applied_input_types\":{\"violence\":[\"text\",\"image\"],\"sexual\":[\"image\"]}}]}")
                    .getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var d = Deployment.builder("az1", "g", "azure-openai", "omni-moderation-latest")
                    .apiKey("az-key").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort())
                    .options(Map.of(Deployment.API_VERSION, "2025-04-01-preview")).build();
            var adapter = new GenericOpenAiCompatibleAdapter.AzureFactory().create(d);

            assertThat(adapter.capabilities()).contains(LlmCapability.MODERATION);
            var parts = List.<Map<String, Object>>of(Map.of("type", "text", "text", "hi"),
                    Map.of("type", "image_url", "image_url", Map.of("url", "https://x/y.png")));
            var r = adapter.moderate(new LlmModerationRequest(null, "omni-moderation-latest", null, parts));

            assertThat(seen.get("path")).isEqualTo("/openai/deployments/omni-moderation-latest/moderations");
            assertThat(seen.get("query")).isEqualTo("api-version=2025-04-01-preview");
            assertThat(seen.get("apiKeyHeader")).isEqualTo("az-key");
            assertThat(seen.get("body")).contains("\"image_url\"").contains("https://x/y.png");
            assertThat(r.isFlagged()).isTrue();
            assertThat(r.getCategories()).containsEntry("violence", true);
            assertThat(r.getScores()).containsEntry("violence", 0.8);
            assertThat(r.getAppliedInputTypes()).containsEntry("violence", List.of("text", "image"));
        } finally {
            srv.stop(0);
        }
    }
}
