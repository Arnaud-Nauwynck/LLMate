package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.config.LlmateProperties;
import com.llmate.gateway.LlmGateway;
import com.llmate.memory.LlmChatMemoryService;
import com.llmate.model.LlmTranscriptionRequest;
import com.llmate.model.LlmTranscriptionResponse;
import com.llmate.provider.ProviderRegistry;
import com.llmate.routing.DeploymentRegistry;
import com.llmate.routing.LlmRouter;
import com.llmate.routing.RetryPolicy;
import com.llmate.routing.RoutingMetrics;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** timestamp_granularities[] (LLMate_work-dci): the openai adapter asks the upstream and returns words[] and segments[]. */
class OpenAiTimestampWordsTest {

    private static final String VERBOSE = "{\"task\":\"transcribe\",\"language\":\"english\",\"duration\":1.2,"
            + "\"text\":\"hi there\",\"segments\":[{\"id\":0,\"start\":0.0,\"end\":1.2,\"text\":\"hi there\"}],"
            + "\"words\":[{\"word\":\"hi\",\"start\":0.0,\"end\":0.5},{\"word\":\"there\",\"start\":0.5,\"end\":1.2}]}";

    /** Starts a fake upstream that answers transcriptions with VERBOSE and records each multipart body. */
    private static HttpServer upstream(ConcurrentLinkedQueue<String> sent) throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            sent.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.ISO_8859_1));
            byte[] b = VERBOSE.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, b.length);
            ex.getResponseBody().write(b);
            ex.close();
        });
        srv.start();
        return srv;
    }

    private static LlmGateway gateway(HttpServer srv) {
        var props = new LlmateProperties();
        var e = new LlmateProperties.ModelEntry();
        e.setName("stt");
        e.setProvider("openai");
        e.setModel("whisper-1");
        e.setApiKey("dep-key");
        e.setBaseUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/v1");
        props.getModelList().add(e);
        var providers = new ProviderRegistry(List.of());
        var deployments = new DeploymentRegistry(props, providers,
                List.of(new com.llmate.provider.openai.OpenAiProviderAdapter.Factory()), () -> 0.0);
        return new LlmGateway(new LlmRouter(providers, props, deployments), providers, List.of(),
                new LlmChatMemoryService(), props, new RetryPolicy(props), RoutingMetrics.none(), d -> { }, () -> 0.0);
    }

    @Test
    void gatewayAsksForWordsAndSegmentsAndReturnsThem() throws Exception {
        ConcurrentLinkedQueue<String> sent = new ConcurrentLinkedQueue<>();
        HttpServer srv = upstream(sent);
        try {
            var audio = new ByteArrayResource(new byte[] {1, 2, 3}) {
                @Override
                public String getFilename() {
                    return "a.wav";
                }
            };
            var request = new LlmTranscriptionRequest(null, "stt", audio, null, null, "verbose_json", null);
            request.setTimestampGranularities(List.of("word", "segment"));
            LlmTranscriptionResponse r = gateway(srv).transcribeWithMeta(request).value();

            String body = sent.peek();
            assertThat(body).contains("name=\"timestamp_granularities[]\"");
            assertThat(body).contains("word").contains("segment");
            assertThat(r.getWords()).hasSize(2);
            assertThat(r.getWords().get(1).getWord()).isEqualTo("there");
            assertThat(r.getWords().get(1).getEnd()).isEqualTo(1.2);
            assertThat(r.getSegments()).hasSize(1);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void endpointAnswersVerboseJsonWithWordsAndSegments() throws Exception {
        ConcurrentLinkedQueue<String> sent = new ConcurrentLinkedQueue<>();
        HttpServer srv = upstream(sent);
        try {
            MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiController(gateway(srv), new LlmateProperties()))
                    .setControllerAdvice(new OpenAiExceptionHandler()).build();
            String out = m.perform(multipart("/v1/audio/transcriptions")
                            .file(new MockMultipartFile("file", "a.wav", "audio/wav", new byte[] {1, 2}))
                            .param("model", "stt").param("response_format", "verbose_json")
                            .param("timestamp_granularities[]", "word"))
                    .andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
            assertThat(out).contains("\"words\"").contains("\"segments\"").contains("\"there\"");
        } finally {
            srv.stop(0);
        }
    }
}
