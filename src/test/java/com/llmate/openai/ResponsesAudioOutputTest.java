package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.model.LlmStreamChunk;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import reactor.core.publisher.Flux;

/**
 * Audio answers on /v1/responses (LLMate extension: the Chat Completions fields modalities / audio): streamed as
 * response.audio.* events, the transcript also being the message text; refused when not streamed.
 */
class ResponsesAudioOutputTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> stream(Flux<LlmStreamChunk> chunks) {
        return OpenAiResponsesController.sse(chunks, new HashMap<>(Map.of("model", "m")), "m", "resp_1", (resp, answer) -> { })
                .map(e -> e.data()).map(d -> {
                    try {
                        return (Map<String, Object>) JSON.readValue(d, Map.class);
                    } catch (Exception ex) {
                        throw new IllegalStateException(ex);
                    }
                }).collectList().block();
    }

    private static LlmStreamChunk audio(String data, String transcript) {
        Map<String, Object> a = new HashMap<>();
        a.put("id", "audio_1");
        if (data != null) {
            a.put("data", data);
        }
        if (transcript != null) {
            a.put("transcript", transcript);
        }
        return LlmStreamChunk.builder().id("x").model("m").audioDelta(a).build();
    }

    @Test
    @SuppressWarnings("unchecked")
    void anAudioAnswerStreamsAudioAndTranscriptEventsAndTheTranscriptAsText() {
        List<Map<String, Object>> events = stream(Flux.just(
                audio("UklG", "Hel"),
                audio("AAAA", "lo"),
                audio(null, null),
                LlmStreamChunk.builder().id("x").model("m").finished(true).finishReason("stop").build()));
        List<String> types = events.stream().map(e -> (String) e.get("type")).toList();
        assertThat(types).containsSubsequence("response.created",
                "response.audio.delta", "response.audio.transcript.delta", "response.output_text.delta",
                "response.audio.delta", "response.audio.transcript.delta", "response.output_text.delta",
                "response.audio.transcript.done", "response.audio.done",
                "response.output_text.done", "response.output_item.done", "response.completed");
        assertThat(types.stream().filter("response.audio.delta"::equals)).hasSize(2);

        List<Map<String, Object>> audioEvents = events.stream()
                .filter(e -> ((String) e.get("type")).startsWith("response.audio.")).toList();
        assertThat(audioEvents).hasSize(6).allSatisfy(e -> assertThat(e).containsEntry("response_id", "resp_1"));
        assertThat(audioEvents.get(0)).containsEntry("delta", "UklG");
        assertThat(audioEvents.get(1)).containsEntry("delta", "Hel");

        Map<String, Object> completed = (Map<String, Object>) events.get(events.size() - 1).get("response");
        Map<String, Object> message = (Map<String, Object>) ((List<?>) completed.get("output")).get(0);
        Map<String, Object> part = (Map<String, Object>) ((List<?>) message.get("content")).get(0);
        assertThat(part).containsEntry("type", "output_text").containsEntry("text", "Hello");
    }

    @Test
    void aTextAnswerHasNoAudioEvents() {
        List<Map<String, Object>> events = stream(Flux.just(
                LlmStreamChunk.builder().id("x").model("m").deltaContent("Hi").build(),
                LlmStreamChunk.builder().id("x").model("m").finished(true).finishReason("stop").build()));
        assertThat(events).noneMatch(e -> ((String) e.get("type")).startsWith("response.audio."));
    }

    @Test
    void theAudioFieldsReachTheChatCall() {
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(Map.of("model", "m", "input", "hi", "stream", true,
                "modalities", List.of("text", "audio"), "audio", Map.of("voice", "alloy", "format", "pcm16")), List.of());
        assertThat(chat).containsEntry("modalities", List.of("text", "audio"))
                .containsEntry("audio", Map.of("voice", "alloy", "format", "pcm16"));
        var req = OpenAiController.toChatRequest(chat, Map.of());
        assertThat(com.llmate.provider.OpenAiChatSupport.audioOutputRequested(req)).isTrue();
    }

    @Test
    void audioIsStreamedOnly() {
        Map<String, Object> audio = Map.of("voice", "alloy", "format", "wav");
        OpenAiResponsesController.checkAudioOutput(Map.of("stream", true, "modalities", List.of("text", "audio"), "audio", audio));
        OpenAiResponsesController.checkAudioOutput(Map.of("modalities", List.of("text")));
        assertThatThrownBy(() -> OpenAiResponsesController.checkAudioOutput(Map.of("modalities", List.of("text", "audio"), "audio", audio)))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class).hasMessageContaining("streamed only")
                .extracting("param", "code").containsExactly("stream", "unsupported_parameter");
        assertThatThrownBy(() -> OpenAiResponsesController.checkAudioOutput(Map.of("stream", true, "background", true, "audio", audio)))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class).extracting("param").isEqualTo("background");
        assertThatThrownBy(() -> OpenAiResponsesController.checkAudioOutput(Map.of("stream", true, "modalities", "audio")))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class).extracting("param").isEqualTo("modalities");
    }
}
