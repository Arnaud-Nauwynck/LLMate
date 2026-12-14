package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.config.LlmateProperties;
import com.llmate.gateway.LlmGateway;
import com.llmate.memory.LlmChatMemoryService;
import com.llmate.model.LlmImageRequest;
import com.llmate.model.LlmImageResponse;
import com.llmate.provider.ProviderRegistry;
import com.llmate.provider.openai.OpenAiAudioTranslator;
import com.llmate.routing.DeploymentRegistry;
import com.llmate.routing.LlmRouter;
import com.llmate.routing.RetryPolicy;
import com.llmate.routing.RoutingMetrics;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentLinkedQueue;
import org.junit.jupiter.api.Test;

/** Image generation on the openai adapter keeps the upstream usage (LLMate_work-zx8) and prices it by tokens. */
class OpenAiImageUsageTest {

    private static final String ANSWER = "{\"created\":1700000000,\"data\":[{\"b64_json\":\"AAA=\"}],"
            + "\"usage\":{\"input_tokens\":100,\"output_tokens\":200,\"total_tokens\":300}}";

    /** A fake upstream answering {@code /v1/images/generations} with ANSWER and recording each JSON body. */
    private static HttpServer upstream(ConcurrentLinkedQueue<String> sent) throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            sent.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] b = ANSWER.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, b.length);
            ex.getResponseBody().write(b);
            ex.close();
        });
        srv.start();
        return srv;
    }

    @Test
    void generationKeepsTheUpstreamUsageAndSendsTheRequestFields() throws Exception {
        ConcurrentLinkedQueue<String> sent = new ConcurrentLinkedQueue<>();
        HttpServer srv = upstream(sent);
        try {
            var translator = new OpenAiAudioTranslator("http://127.0.0.1:" + srv.getAddress().getPort() + "/v1", "key",
                    Duration.ofSeconds(5), "openai");
            var request = new LlmImageRequest(null, "a cat", "gpt-image-1", 1, "1024x1024", "low", null,
                    Map.of(), Map.of("prompt", "a cat", "size", "1024x1024", "model", "a/gpt-image-1"));
            LlmImageResponse r = translator.generate(request, "dall-e-3");

            assertThat(r.getImages()).hasSize(1);
            assertThat(r.getImages().get(0).getB64Json()).isEqualTo("AAA=");
            assertThat(r.getWireBody()).containsEntry("usage", Map.of("input_tokens", 100, "output_tokens", 200,
                    "total_tokens", 300));
            String body = sent.peek();
            assertThat(body).contains("\"model\":\"gpt-image-1\"").contains("\"prompt\":\"a cat\"")
                    .contains("\"quality\":\"low\"").doesNotContain("a/gpt-image-1");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void usageIsPricedByTheTokenPricesOfTheDeployment() throws Exception {
        var props = new LlmateProperties();
        var e = new LlmateProperties.ModelEntry();
        e.setName("img");
        e.setProvider("openai");
        e.setModel("gpt-image-1");
        e.setApiKey("dep-key");
        e.setBaseUrl("http://127.0.0.1:9/v1");
        e.setInputCostPerMillion(10.0);
        e.setOutputCostPerMillion(40.0);
        props.getModelList().add(e);
        var providers = new ProviderRegistry(List.of());
        var deployments = new DeploymentRegistry(props, providers,
                List.of(new com.llmate.provider.openai.OpenAiProviderAdapter.Factory()), () -> 0.0);
        LlmGateway gateway = new LlmGateway(new LlmRouter(providers, props, deployments), providers, List.of(),
                new LlmChatMemoryService(), props, new RetryPolicy(props), RoutingMetrics.none(), d -> { }, () -> 0.0);

        // 100 input tokens at 10 per million and 200 output tokens at 40 per million
        Double cost = gateway.tokenImageCostOfServed("img-1/gpt-image-1",
                Map.of("usage", Map.of("input_tokens", 100, "output_tokens", 200)));
        assertThat(cost).isCloseTo(0.009, org.assertj.core.data.Offset.offset(1e-12));
        // no usage: the caller falls back to the per-image price
        assertThat(gateway.tokenImageCostOfServed("img-1/gpt-image-1", Map.of())).isNull();
    }
}
