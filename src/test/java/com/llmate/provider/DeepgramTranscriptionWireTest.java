package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmCapability;
import com.llmate.model.LlmTranscriptionRequest;
import com.llmate.provider.deepgram.DeepgramProviderAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.ByteArrayResource;

/** Deepgram transcription: raw audio on /v1/listen, Token auth, utterances as segments, diarization (LLMate_work-d0h). */
class DeepgramTranscriptionWireTest {

    @Test
    void transcribesWithDiarizationAndWords() throws Exception {
        List<String> uris = new ArrayList<>();
        List<String> auth = new ArrayList<>();
        List<byte[]> bodies = new ArrayList<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            uris.add(ex.getRequestURI().toString());
            auth.add(ex.getRequestHeaders().getFirst("Authorization"));
            bodies.add(ex.getRequestBody().readAllBytes());
            byte[] out = ("{\"metadata\":{\"duration\":3.5},\"results\":{\"channels\":[{\"detected_language\":\"en\","
                    + "\"alternatives\":[{\"transcript\":\"hello there\",\"words\":[{\"word\":\"hello\",\"punctuated_word\":\"Hello\","
                    + "\"start\":0.1,\"end\":0.5},{\"word\":\"there\",\"start\":0.6,\"end\":1.0}]}]}],"
                    + "\"utterances\":[{\"start\":0.1,\"end\":0.5,\"transcript\":\"hello\",\"speaker\":0},"
                    + "{\"start\":0.6,\"end\":1.0,\"transcript\":\"there\",\"speaker\":1}]}}").getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new DeepgramProviderAdapter(Deployment.builder("d1", "g", "deepgram", "nova-3")
                    .apiKey("dg-1").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort()).build(), null);
            assertThat(adapter.supports(LlmCapability.AUDIO_TRANSCRIPTION)).isTrue();
            var req = LlmTranscriptionRequest.builder().model("whisper-1")
                    .audioResource(new ByteArrayResource(new byte[] {9, 8, 7}) {
                        @Override public String getFilename() { return "a.wav"; }
                    }).responseFormat("diarized_json").timestampGranularities(List.of("word")).build();
            var r = adapter.transcribe(req);
            assertThat(r.getText()).isEqualTo("hello there");
            assertThat(r.getLanguage()).isEqualTo("en");
            assertThat(r.getDuration()).isEqualTo(3.5);
            assertThat(r.getSegments()).hasSize(2);
            assertThat(r.getSegments().get(1).getSpeaker()).isEqualTo("speaker_1");
            assertThat(r.getWords().get(0).getWord()).isEqualTo("Hello");
            assertThat(uris.get(0)).startsWith("/v1/listen?").contains("model=nova-3").contains("diarize=true")
                    .contains("detect_language=true");
            assertThat(auth.get(0)).isEqualTo("Token dg-1");
            assertThat(bodies.get(0)).containsExactly(9, 8, 7);
        } finally {
            srv.stop(0);
        }
    }
}
