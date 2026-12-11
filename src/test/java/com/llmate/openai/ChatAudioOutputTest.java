package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import com.llmate.provider.openaicompat.GenericOpenAiCompatibleAdapter;
import com.llmate.provider.openaiwire.OpenAiWireMapper;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** {@code modalities:["text","audio"]} with {@code audio:{voice,format}}: sent upstream, {@code message.audio} returned. */
class ChatAudioOutputTest {

    private static final String ANSWER = """
        {"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"gpt-4o-audio-preview","choices":[
          {"index":0,"message":{"role":"assistant","content":null,"refusal":null,
            "audio":{"id":"audio_abc","data":"UklGRg==","expires_at":1729018505,"transcript":"Yes, golden retrievers are."}},
           "finish_reason":"stop"}],
         "usage":{"prompt_tokens":17,"completion_tokens":20,"total_tokens":37,
           "prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},
           "completion_tokens_details":{"reasoning_tokens":0,"audio_tokens":12}}}""";

    @Test
    void audioAnswerIsRequestedAndReturned() throws Exception {
        AtomicReference<String> body = new AtomicReference<>();
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            body.set(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            byte[] out = ANSWER.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new GenericOpenAiCompatibleAdapter(Deployment.builder("d1", "g", "openai-compatible", "gpt-4o-audio-preview")
                    .apiKey("k").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort()).build());
            var req = OpenAiController.toChatRequest(Map.of("model", "gpt-4o-audio-preview",
                    "messages", List.of(Map.of("role", "user", "content", "Is a golden retriever a good family dog?")),
                    "modalities", List.of("text", "audio"), "audio", Map.of("voice", "alloy", "format", "wav")), Map.of());
            req.setModel("gpt-4o-audio-preview");
            var r = adapter.chat(req);
            assertThat(body.get()).contains("\"modalities\":[\"text\",\"audio\"]").contains("\"voice\":\"alloy\"")
                    .contains("\"format\":\"wav\"");
            assertThat(r.getChoices().get(0).getMessage().getAudioOutput()).containsEntry("id", "audio_abc")
                    .containsEntry("data", "UklGRg==").containsEntry("expires_at", 1729018505L)
                    .containsEntry("transcript", "Yes, golden retrievers are.");

            @SuppressWarnings("unchecked")
            var msg = (Map<String, Object>) ((List<Map<String, Object>>) OpenAiController.chatResponse(r).get("choices")).get(0).get("message");
            assertThat(msg).containsEntry("content", null);
            assertThat(msg.get("audio")).isEqualTo(r.getChoices().get(0).getMessage().getAudioOutput());
            // audio output tokens are kept for pricing and returned
            assertThat(r.getUsage().getAudioCompletionTokens()).isEqualTo(12);
            assertThat(OpenAiController.usage(r.getUsage()).get("completion_tokens_details"))
                    .isEqualTo(Map.of("reasoning_tokens", 0, "audio_tokens", 12));
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void wireMappingSendsAndReadsAudio() throws Exception {
        var req = LlmChatRequest.builder().model("m").message(LlmMessage.user("hi"))
                .providerOptions(Map.of("modalities", List.of("text", "audio"), "audio", Map.of("voice", "marin", "format", "mp3"))).build();
        var wire = OpenAiWireMapper.chatBody(req, false);
        assertThat(wire).containsEntry("modalities", List.of("text", "audio")).containsKey("audio");

        @SuppressWarnings("unchecked")
        Map<String, Object> json = new com.fasterxml.jackson.databind.ObjectMapper().readValue(ANSWER, Map.class);
        var m = OpenAiWireMapper.chatResponse(json, "p", "m").getChoices().get(0).getMessage();
        assertThat(m.getAudioOutput()).containsEntry("id", "audio_abc");
        assertThat(m.getContent()).isEqualTo("Yes, golden retrievers are.");
    }

    @Test
    void anAssistantAudioIdInTheHistoryIsKeptAndSentByTheWireMapping() {
        var req = OpenAiController.toChatRequest(Map.of("model", "gpt-4o-audio-preview", "messages", List.of(
                Map.of("role", "user", "content", "Is a golden retriever a good family dog?"),
                Map.of("role", "assistant", "audio", Map.of("id", "audio_abc")),
                Map.of("role", "user", "content", "Why do you say they are loyal?"))), Map.of());
        assertThat(req.getMessages().get(1).getAudioOutput()).isEqualTo(Map.of("id", "audio_abc"));
        @SuppressWarnings("unchecked")
        var wire = (List<Map<String, Object>>) OpenAiWireMapper.chatBody(req, false).get("messages");
        assertThat(wire.get(1)).containsEntry("role", "assistant").containsEntry("audio", Map.of("id", "audio_abc"));
        // a previous answer kept whole (data, transcript) is referenced by its id only
        var answer = LlmMessage.builder().role(com.llmate.model.MessageRole.ASSISTANT).content("Yes.")
                .audioOutput(Map.of("id", "audio_x", "data", "UklGRg==", "transcript", "Yes.")).build();
        @SuppressWarnings("unchecked")
        var again = (List<Map<String, Object>>) OpenAiWireMapper.chatBody(LlmChatRequest.builder().model("m").message(answer).build(), false)
                .get("messages");
        assertThat(again.get(0)).containsEntry("audio", Map.of("id", "audio_x"));
    }
}
