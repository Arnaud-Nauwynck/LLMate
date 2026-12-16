package com.llmate.provider.openaicompat;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.exception.LlmException;
import com.llmate.model.LlmCapability;
import com.llmate.model.LlmTtsRequest;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** Text to speech on a generic OpenAI-compatible deployment: POST /audio/speech, the audio bytes kept intact. */
class GenericSpeechWireTest {

    private static final byte[] AUDIO = {(byte) 0xFF, 0x00, (byte) 0x80, 0x7F, (byte) 0xC3};

    @Test
    void speechPostsTheRequestAndReturnsTheAudioBytes() throws Exception {
        AtomicReference<String> path = new AtomicReference<>();
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            path.set(ex.getRequestURI().getPath());
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            ex.getResponseHeaders().add("Content-Type", "audio/mpeg");
            ex.sendResponseHeaders(200, AUDIO.length);
            ex.getResponseBody().write(AUDIO);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new GenericOpenAiCompatibleAdapter(Deployment.builder("d1", "g", "openai-compatible", "kokoro")
                    .apiKey("k").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/v1").build());
            assertThat(adapter.supports(LlmCapability.AUDIO_TTS)).isTrue();
            var r = adapter.textToSpeech(new LlmTtsRequest("d1", "kokoro", "hello", "af_bella", 1.25f, "wav", "calm"));
            assertThat(path.get()).isEqualTo("/v1/audio/speech");
            assertThat(body.get()).contains("\"model\":\"kokoro\"").contains("\"voice\":\"af_bella\"")
                    .contains("\"response_format\":\"wav\"").contains("\"instructions\":\"calm\"").contains("\"speed\":1.25");
            assertThat(r.getAudio()).isEqualTo(AUDIO);
            assertThat(r.getFormat()).isEqualTo("wav");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void upstreamErrorIsAClassifiedException() throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            byte[] out = "{\"error\":{\"message\":\"no\"}}".getBytes(StandardCharsets.UTF_8);
            ex.sendResponseHeaders(404, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new GenericOpenAiCompatibleAdapter(Deployment.builder("d1", "g", "openai-compatible", "m")
                    .apiKey("k").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/v1").build());
            assertThatThrownBy(() -> adapter.textToSpeech(new LlmTtsRequest("d1", "m", "hi", "v", null, null)))
                    .isInstanceOf(LlmException.class);
        } finally {
            srv.stop(0);
        }
    }
}
