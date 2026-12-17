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

/** Diarization extras (LLMate_work-3ds): include[], chunking_strategy and known speakers reach the upstream; speakers come back. */
class OpenAiDiarizationExtrasTest {

    private static final String VERBOSE = "{\"task\":\"transcribe\",\"duration\":3.0,\"text\":\"hi there\","
            + "\"segments\":[{\"id\":\"seg_001\",\"type\":\"transcript.text.segment\",\"start\":0.0,\"end\":1.2,"
            + "\"text\":\"hi\",\"speaker\":\"A\"},{\"id\":\"seg_002\",\"start\":1.2,\"end\":3.0,\"text\":\"there\","
            + "\"speaker\":\"B\"}]}";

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
        e.setModel("gpt-4o-transcribe-diarize");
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
    void endpointForwardsExtrasAndReturnsSpeakers() throws Exception {
        ConcurrentLinkedQueue<String> sent = new ConcurrentLinkedQueue<>();
        HttpServer srv = upstream(sent);
        try {
            MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiController(gateway(srv), new LlmateProperties()))
                    .setControllerAdvice(new OpenAiExceptionHandler()).build();
            String out = m.perform(multipart("/v1/audio/transcriptions")
                            .file(new MockMultipartFile("file", "a.wav", "audio/wav", new byte[] {1, 2}))
                            .param("model", "stt").param("response_format", "diarized_json")
                            .param("chunking_strategy", "auto")
                            .param("known_speaker_names[]", "agent")
                            .param("known_speaker_references[]", "data:audio/wav;base64,AAAA")
                            .param("include[]", "logprobs"))
                    .andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
            assertThat(out).contains("\"speaker\":\"A\"").contains("\"speaker\":\"B\"");
            String body = sent.peek();
            assertThat(body).contains("name=\"response_format\"").contains("diarized_json")
                    .contains("name=\"chunking_strategy\"").contains("auto")
                    .contains("name=\"known_speaker_names[]\"").contains("agent")
                    .contains("name=\"known_speaker_references[]\"").contains("name=\"include[]\"").contains("logprobs");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void keywordsAreStillRefused() throws Exception {
        ConcurrentLinkedQueue<String> sent = new ConcurrentLinkedQueue<>();
        HttpServer srv = upstream(sent);
        try {
            MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiController(gateway(srv), new LlmateProperties()))
                    .setControllerAdvice(new OpenAiExceptionHandler()).build();
            m.perform(multipart("/v1/audio/transcriptions")
                            .file(new MockMultipartFile("file", "a.wav", "audio/wav", new byte[] {1, 2}))
                            .param("model", "stt").param("keywords", "x").param("include[]", "logprobs"))
                    .andExpect(status().isBadRequest());
        } finally {
            srv.stop(0);
        }
    }
}
