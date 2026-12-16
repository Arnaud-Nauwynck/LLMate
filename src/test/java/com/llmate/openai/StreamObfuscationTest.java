package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.springframework.http.codec.ServerSentEvent;

/** The {@code obfuscation} padding: on for chat chunks and Responses deltas, off with include_obfuscation false. */
class StreamObfuscationTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static ServerSentEvent<String> chat(String data) {
        return ServerSentEvent.<String>builder(data).build();
    }

    private static ServerSentEvent<String> responses(String event, String data) {
        return ServerSentEvent.<String>builder(data).event(event).build();
    }

    @Test
    void chatChunkGetsObfuscationByDefault() throws Exception {
        var out = StreamObfuscation.apply(chat("{\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}"));

        Map<String, Object> m = JSON.readValue(out.data(), Map.class);
        assertThat(m).containsKey("obfuscation");
        assertThat((String) m.get("obfuscation")).isNotBlank();
        assertThat(m).containsEntry("id", "c1");
    }

    @Test
    void responsesDeltaGetsObfuscationWithItsEventName() throws Exception {
        var out = StreamObfuscation.apply(responses("response.output_text.delta",
                "{\"type\":\"response.output_text.delta\",\"delta\":\"a\"}"));

        assertThat(out.event()).isEqualTo("response.output_text.delta");
        assertThat(JSON.readValue(out.data(), Map.class)).containsKey("obfuscation");
    }

    @Test
    void otherResponsesEventsAreUnchanged() {
        String data = "{\"type\":\"response.created\",\"sequence_number\":0}";
        assertThat(StreamObfuscation.apply(responses("response.created", data)).data()).isEqualTo(data);
    }

    @Test
    void terminatorAndExistingFieldAreUnchanged() {
        assertThat(StreamObfuscation.apply(chat("[DONE]")).data()).isEqualTo("[DONE]");
        String kept = "{\"choices\":[],\"obfuscation\":\"given\"}";
        assertThat(StreamObfuscation.apply(chat(kept)).data()).isEqualTo(kept);
    }

    @Test
    void enabledUnlessIncludeObfuscationIsFalse() {
        assertThat(StreamObfuscation.enabled(Map.of())).isTrue();
        assertThat(StreamObfuscation.enabled(Map.of("stream_options", Map.of("include_obfuscation", true)))).isTrue();
        assertThat(StreamObfuscation.enabled(Map.of("stream_options", Map.of("include_obfuscation", false)))).isFalse();
    }

    @Test
    void withObfuscationPadsDeltasOnlyWhenEnabled() {
        var delta = responses("response.function_call_arguments.delta", "{\"type\":\"response.function_call_arguments.delta\"}");

        var padded = OpenAiController.withObfuscation(reactor.core.publisher.Flux.just(delta), Map.of()).collectList().block();
        assertThat(padded).hasSize(1);
        assertThat(padded.get(0).data()).contains("\"obfuscation\"");

        var plain = OpenAiController.withObfuscation(reactor.core.publisher.Flux.just(delta),
                Map.of("stream_options", Map.of("include_obfuscation", false))).collectList().block();
        assertThat(plain.get(0).data()).doesNotContain("obfuscation");
    }
}
