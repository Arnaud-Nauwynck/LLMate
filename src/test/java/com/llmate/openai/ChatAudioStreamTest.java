package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmStreamChunk;
import com.llmate.provider.openaicompat.GenericOpenAiCompatibleAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;
import reactor.core.publisher.Flux;

/**
 * Streamed audio output (LLMate_work-a4u.10): {@code modalities:["text","audio"]} with {@code stream:true}. Spring AI
 * drops the {@code delta.audio} frames, so the stream goes through the wire client, which relays them in order.
 */
class ChatAudioStreamTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String SSE = String.join("\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-audio-preview\","
                    + "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"audio\":{\"id\":\"audio_abc\","
                    + "\"expires_at\":1729018505}},\"finish_reason\":null}]}",
            "",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-audio-preview\","
                    + "\"choices\":[{\"index\":0,\"delta\":{\"audio\":{\"data\":\"UklGRg==\"}},\"finish_reason\":null}]}",
            "",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-audio-preview\","
                    + "\"choices\":[{\"index\":0,\"delta\":{\"audio\":{\"transcript\":\"Yes, \"}},\"finish_reason\":null}]}",
            "",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-audio-preview\","
                    + "\"choices\":[{\"index\":0,\"delta\":{\"audio\":{\"transcript\":\"they are.\"}},\"finish_reason\":null}]}",
            "",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4o-audio-preview\","
                    + "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}",
            "",
            "data: [DONE]",
            "");

    @Test
    void streamedAudioFramesArriveInOrderAndTheRequestAsksForAudio() throws Exception {
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = SSE.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "text/event-stream");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new GenericOpenAiCompatibleAdapter(Deployment.builder("d1", "g", "openai-compatible", "gpt-4o-audio-preview")
                    .apiKey("k").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort() + "/v1").build());
            var req = OpenAiController.toChatRequest(Map.of("model", "gpt-4o-audio-preview", "stream", true,
                    "messages", List.of(Map.of("role", "user", "content", "Is a golden retriever a good family dog?")),
                    "modalities", List.of("text", "audio"), "audio", Map.of("voice", "alloy", "format", "wav")), Map.of());
            req.setModel("gpt-4o-audio-preview");

            List<LlmStreamChunk> chunks = adapter.chatStream(req).collectList().block();

            assertThat(body.get()).contains("\"modalities\":[\"text\",\"audio\"]").contains("\"voice\":\"alloy\"");
            List<Map<String, Object>> audio = chunks.stream().map(LlmStreamChunk::getAudioDelta)
                    .filter(java.util.Objects::nonNull).toList();
            assertThat(audio).hasSize(4);
            assertThat(audio.get(0)).containsEntry("id", "audio_abc").containsEntry("expires_at", 1729018505);
            assertThat(audio.get(1)).containsEntry("data", "UklGRg==");
            assertThat(audio.get(2)).containsEntry("transcript", "Yes, ");
            assertThat(audio.get(3)).containsEntry("transcript", "they are.");
            assertThat(chunks.get(chunks.size() - 1).isFinished()).isTrue();

            // the SSE writer relays each audio frame as delta.audio, in the same order
            List<String> frames = OpenAiController.sse(Flux.fromIterable(chunks), "gpt-4o-audio-preview", false)
                    .map(e -> e.data()).collectList().block();
            List<Map<String, Object>> sentAudio = frames.stream()
                    .filter(f -> f != null && f.startsWith("{"))
                    .map(f -> readJson(f))
                    .map(f -> (Map<String, Object>) ((List<Map<String, Object>>) f.get("choices")).get(0).get("delta"))
                    .filter(d -> d.containsKey("audio"))
                    .map(d -> (Map<String, Object>) d.get("audio"))
                    .toList();
            assertThat(sentAudio).isEqualTo(audio);
        } finally {
            srv.stop(0);
        }
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> readJson(String s) {
        try {
            return JSON.readValue(s, Map.class);
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }
}
