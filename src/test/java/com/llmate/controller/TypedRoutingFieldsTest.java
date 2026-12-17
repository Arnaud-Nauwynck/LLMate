package com.llmate.controller;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.dto.ChatRequestDto;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Typed tags / sessionId / priority end up in providerOptions, where the router reads them; explicit options win. */
class TypedRoutingFieldsTest {

    @Test
    void typedFieldsAreFolded() {
        var body = new ChatRequestDto();
        body.setTags(List.of("eu"));
        body.setSessionId("s1");
        body.setPriority(3);
        LlmController.applyTypedRoutingFields(body);
        assertThat(body.getProviderOptions()).containsEntry("tags", List.of("eu"))
                .containsEntry("session_id", "s1").containsEntry("priority", 3);
    }

    @Test
    void explicitProviderOptionsWin() {
        var body = new ChatRequestDto();
        body.setSessionId("typed");
        body.setProviderOptions(Map.of("session_id", "explicit"));
        LlmController.applyTypedRoutingFields(body);
        assertThat(body.getProviderOptions()).containsEntry("session_id", "explicit");
    }

    @Test
    void samplingFieldsUseTheV1PassThroughKeys() {
        var body = new ChatRequestDto();
        body.setFrequencyPenalty(0.5);
        body.setPresencePenalty(0.25);
        body.setLogprobs(true);
        body.setTopLogprobs(3);
        body.setProviderOptions(Map.of("top_logprobs", 7));
        LlmController.applyTypedRoutingFields(body);
        assertThat(body.getProviderOptions()).containsEntry("frequency_penalty", 0.5)
                .containsEntry("presence_penalty", 0.25).containsEntry("logprobs", true).containsEntry("top_logprobs", 7);
    }

    @Test
    void responseCarriesFingerprintAndFirstChoiceLogprobs() {
        var r = com.llmate.model.LlmChatResponse.builder().id("x").systemFingerprint("fp_1")
                .choices(List.of(com.llmate.model.LlmChoice.builder().index(0)
                        .message(com.llmate.model.LlmMessage.assistant("hi")).finishReason("stop")
                        .logprobs(Map.of("content", List.of())).build())).build();
        var dto = com.llmate.dto.ChatResponseDto.from(r);
        assertThat(dto.getSystemFingerprint()).isEqualTo("fp_1");
        assertThat(dto.getLogprobs()).containsKey("content");
    }
}
