package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.exception.LlmException;
import com.llmate.model.LlmCapability;
import com.llmate.model.LlmTranscriptionRequest;
import com.llmate.provider.assemblyai.AssemblyAiProviderAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.lang.reflect.Constructor;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.ByteArrayResource;

/** AssemblyAI transcription: upload, submit, poll, utterances/sentences as segments, ms to s (LLMate_work-dmu). */
class AssemblyAiTranscriptionWireTest {

    private final List<String> calls = new CopyOnWriteArrayList<>();
    private final List<String> auth = new CopyOnWriteArrayList<>();
    private final List<String> bodies = new CopyOnWriteArrayList<>();

    private HttpServer server(String finalStatus) throws IOException {
        AtomicInteger polls = new AtomicInteger();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            String path = ex.getRequestURI().getPath();
            calls.add(ex.getRequestMethod() + " " + path);
            auth.add(ex.getRequestHeaders().getFirst("Authorization"));
            byte[] in = ex.getRequestBody().readAllBytes();
            bodies.add(path.equals("/v2/upload") ? String.valueOf(in.length) : new String(in, StandardCharsets.UTF_8));
            String out;
            if (path.equals("/v2/upload")) {
                out = "{\"upload_url\":\"https://cdn.example/u1\"}";
            } else if (path.equals("/v2/transcript")) {
                out = "{\"id\":\"t1\",\"status\":\"queued\"}";
            } else if (path.equals("/v2/transcript/t1/sentences")) {
                out = "{\"sentences\":[{\"text\":\"Hello there.\",\"start\":100,\"end\":1000}]}";
            } else if (path.equals("/v2/transcript/t1") && polls.incrementAndGet() < 2) {
                out = "{\"id\":\"t1\",\"status\":\"processing\"}";
            } else if ("error".equals(finalStatus)) {
                out = "{\"id\":\"t1\",\"status\":\"error\",\"error\":\"bad audio\"}";
            } else {
                out = "{\"id\":\"t1\",\"status\":\"completed\",\"text\":\"Hello there.\",\"language_code\":\"en\","
                        + "\"audio_duration\":3,\"speech_model\":\"universal\",\"words\":[{\"text\":\"Hello\",\"start\":100,"
                        + "\"end\":500,\"speaker\":\"A\"},{\"text\":\"there.\",\"start\":600,\"end\":1000,\"speaker\":\"B\"}],"
                        + "\"utterances\":[{\"text\":\"Hello\",\"start\":100,\"end\":500,\"speaker\":\"A\"},"
                        + "{\"text\":\"there.\",\"start\":600,\"end\":1000,\"speaker\":\"B\"}]}";
            }
            reply(ex, out);
        });
        srv.start();
        return srv;
    }

    private static void reply(HttpExchange ex, String body) throws IOException {
        byte[] out = body.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().add("Content-Type", "application/json");
        ex.sendResponseHeaders(200, out.length);
        ex.getResponseBody().write(out);
        ex.close();
    }

    private static AssemblyAiProviderAdapter adapter(HttpServer srv) throws Exception {
        Deployment d = Deployment.builder("a1", "g", "assemblyai", "universal").apiKey("aai-1")
                .baseUrl("http://127.0.0.1:" + srv.getAddress().getPort()).build();
        Constructor<AssemblyAiProviderAdapter> c = AssemblyAiProviderAdapter.class
                .getDeclaredConstructor(Deployment.class, Duration.class, Duration.class);
        c.setAccessible(true);
        return c.newInstance(d, null, Duration.ofMillis(5));
    }

    private static LlmTranscriptionRequest request(String format, String language) {
        return LlmTranscriptionRequest.builder().model("whisper-1").language(language)
                .audioResource(new ByteArrayResource(new byte[] {9, 8, 7}) {
                    @Override public String getFilename() { return "a.wav"; }
                }).responseFormat(format).timestampGranularities(List.of("word")).build();
    }

    @Test
    void transcribesWithDiarizationAndWords() throws Exception {
        HttpServer srv = server("completed");
        try {
            var a = adapter(srv);
            assertThat(a.supports(LlmCapability.AUDIO_TRANSCRIPTION)).isTrue();
            var r = a.transcribe(request("diarized_json", null));
            assertThat(r.getText()).isEqualTo("Hello there.");
            assertThat(r.getLanguage()).isEqualTo("en");
            assertThat(r.getDuration()).isEqualTo(3.0);
            assertThat(r.getSegments()).hasSize(2);
            assertThat(r.getSegments().get(1).getSpeaker()).isEqualTo("B");
            assertThat(r.getSegments().get(1).getStart()).isEqualTo(0.6);
            assertThat(r.getWords().get(1).getEnd()).isEqualTo(1.0);
            assertThat(calls).containsExactly("POST /v2/upload", "POST /v2/transcript", "GET /v2/transcript/t1",
                    "GET /v2/transcript/t1");
            assertThat(auth).allMatch("aai-1"::equals);
            assertThat(bodies.get(0)).isEqualTo("3");
            assertThat(bodies.get(1)).contains("\"audio_url\":\"https://cdn.example/u1\"")
                    .contains("\"speech_model\":\"universal\"").contains("\"speaker_labels\":true")
                    .contains("\"language_detection\":true");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void sentencesBecomeSegmentsWithoutDiarization() throws Exception {
        HttpServer srv = server("completed");
        try {
            var r = adapter(srv).transcribe(request("verbose_json", "fr"));
            assertThat(r.getSegments()).hasSize(1);
            assertThat(r.getSegments().get(0).getText()).isEqualTo("Hello there.");
            assertThat(r.getSegments().get(0).getSpeaker()).isNull();
            assertThat(calls).last().isEqualTo("GET /v2/transcript/t1/sentences");
            assertThat(bodies.get(1)).contains("\"language_code\":\"fr\"").doesNotContain("speaker_labels")
                    .doesNotContain("language_detection");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void failedJobIsAnError() throws Exception {
        HttpServer srv = server("error");
        try {
            var a = adapter(srv);
            assertThatThrownBy(() -> a.transcribe(request("json", null))).isInstanceOf(LlmException.class)
                    .hasMessageContaining("bad audio");
        } finally {
            srv.stop(0);
        }
    }
}
