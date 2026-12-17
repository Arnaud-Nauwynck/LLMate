package com.llmate.provider;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.exception.LlmException;
import com.llmate.model.LlmCapability;
import com.llmate.model.LlmTranscriptionRequest;
import com.llmate.provider.googlegenai.GoogleGenAiProviderAdapter;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.ByteArrayResource;

/** Google transcription: audio inline on a Gemini model's generateContent, JSON segments by schema (LLMate_work-2r3). */
class GoogleTranscriptionWireTest {

    private final List<String> paths = new CopyOnWriteArrayList<>();
    private final List<String> bodies = new CopyOnWriteArrayList<>();

    private HttpServer server(String modelText) throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            paths.add(ex.getRequestURI().getPath());
            bodies.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            String text = modelText.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n");
            byte[] out = ("{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"" + text + "\"}]},\"finishReason\":\"STOP\"}],"
                    + "\"usageMetadata\":{\"promptTokenCount\":120,\"candidatesTokenCount\":30,"
                    + "\"promptTokensDetails\":[{\"modality\":\"TEXT\",\"tokenCount\":20},{\"modality\":\"AUDIO\",\"tokenCount\":100}]}}")
                    .getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        return srv;
    }

    private static GoogleGenAiProviderAdapter adapter(HttpServer srv) {
        return new GoogleGenAiProviderAdapter("k", "http://127.0.0.1:" + srv.getAddress().getPort() + "/v1beta/openai");
    }

    private static LlmTranscriptionRequest request(String format) {
        return LlmTranscriptionRequest.builder().model("whisper-1").prompt("ZyntraCorp")
                .audioResource(new ByteArrayResource(new byte[] {1, 2, 3}) {
                    @Override public String getFilename() { return "a.mp3"; }
                }).responseFormat(format).build();
    }

    @Test
    void plainTranscriptWithUsage() throws Exception {
        HttpServer srv = server("Hello there.\n");
        try {
            var a = adapter(srv);
            assertThat(a.supports(LlmCapability.AUDIO_TRANSCRIPTION)).isTrue();
            var r = a.transcribe(request("json"));
            assertThat(r.getText()).isEqualTo("Hello there.");
            assertThat(r.getModel()).isEqualTo("gemini-2.5-flash");
            assertThat(r.getTokenUsage()).isEqualTo(new com.llmate.model.LlmTranscriptionResponse.TokenUsage(100, 20, 30));
            assertThat(paths.get(0)).isEqualTo("/v1beta/models/gemini-2.5-flash:generateContent");
            assertThat(bodies.get(0)).contains("\"mimeType\":\"audio/mp3\"").contains("\"data\":\"AQID\"")
                    .contains("ZyntraCorp").doesNotContain("responseSchema");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void diarizedSegmentsFromSchema() throws Exception {
        HttpServer srv = server("{\"language\":\"en\",\"segments\":[{\"start\":0.1,\"end\":0.5,\"text\":\"Hello\",\"speaker\":\"A\"},"
                + "{\"start\":0.6,\"end\":1.2,\"text\":\"there.\",\"speaker\":\"B\"}]}");
        try {
            var r = adapter(srv).transcribe(request("diarized_json"));
            assertThat(r.getText()).isEqualTo("Hello there.");
            assertThat(r.getLanguage()).isEqualTo("en");
            assertThat(r.getDuration()).isEqualTo(1.2);
            assertThat(r.getSegments()).hasSize(2);
            assertThat(r.getSegments().get(1).getSpeaker()).isEqualTo("B");
            assertThat(bodies.get(0)).contains("\"responseMimeType\":\"application/json\"").contains("\"speaker\"");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void translateAsksForEnglish() throws Exception {
        HttpServer srv = server("Good morning.");
        try {
            var r = adapter(srv).translate(request("text"));
            assertThat(r.getText()).isEqualTo("Good morning.");
            assertThat(r.getLanguage()).isEqualTo("en");
            assertThat(bodies.get(0)).contains("into English");
        } finally {
            srv.stop(0);
        }
    }

    /** Audio over the inline limit goes through the Files API resumable upload, then fileData, then a delete (LLMate_work-e2b). */
    @Test
    void largeAudioIsUploadedThroughFilesApi() throws Exception {
        List<String> calls = new CopyOnWriteArrayList<>();
        List<String> headers = new CopyOnWriteArrayList<>();
        List<Integer> sizes = new CopyOnWriteArrayList<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        int port;
        srv.start();
        port = srv.getAddress().getPort();
        String base = "http://127.0.0.1:" + port;
        srv.createContext("/", ex -> {
            String path = ex.getRequestURI().getPath();
            calls.add(ex.getRequestMethod() + " " + path);
            byte[] in = ex.getRequestBody().readAllBytes();
            sizes.add(in.length);
            String out = "{}";
            if (path.equals("/upload/v1beta/files")) {
                headers.add(ex.getRequestHeaders().getFirst("X-Goog-Upload-Command") + "|"
                        + ex.getRequestHeaders().getFirst("X-Goog-Upload-Header-Content-Length") + "|"
                        + ex.getRequestHeaders().getFirst("X-Goog-Upload-Header-Content-Type"));
                ex.getResponseHeaders().add("x-goog-upload-url", base + "/session/s1");
            } else if (path.equals("/session/s1")) {
                headers.add(ex.getRequestHeaders().getFirst("X-Goog-Upload-Command"));
                out = "{\"file\":{\"name\":\"files/f1\",\"uri\":\"" + base + "/v1beta/files/f1\",\"state\":\"ACTIVE\"}}";
            } else if (path.endsWith(":generateContent")) {
                bodies.add(new String(in, StandardCharsets.UTF_8));
                out = "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"long talk\"}]}}]}";
            }
            byte[] b = out.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, b.length);
            ex.getResponseBody().write(b);
            ex.close();
        });
        try {
            int size = 15 * 1024 * 1024;
            var req = LlmTranscriptionRequest.builder().audioResource(new ByteArrayResource(new byte[size]) {
                @Override public String getFilename() { return "talk.flac"; }
            }).build();
            var r = new GoogleGenAiProviderAdapter("k", base + "/v1beta/openai").transcribe(req);
            assertThat(r.getText()).isEqualTo("long talk");
            assertThat(calls).containsExactly("POST /upload/v1beta/files", "POST /session/s1",
                    "POST /v1beta/models/gemini-2.5-flash:generateContent", "DELETE /v1beta/files/f1");
            assertThat(headers).containsExactly("start|" + size + "|audio/flac", "upload, finalize");
            assertThat(sizes.get(1)).isEqualTo(size);
            assertThat(bodies.get(0)).contains("\"fileData\"").contains("\"fileUri\":\"" + base + "/v1beta/files/f1\"")
                    .doesNotContain("inlineData");
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void failedUpstreamCallIsAnLlmException() {
        var a = new GoogleGenAiProviderAdapter("k", "http://127.0.0.1:1");
        var req = LlmTranscriptionRequest.builder().audioResource(new ByteArrayResource(new byte[] {1})).build();
        assertThatThrownBy(() -> a.transcribe(req)).isInstanceOf(LlmException.class);
    }
}
