package com.llmate.provider.openaiwire;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.dto.ChatMessageDto;
import com.llmate.model.LlmMessage;
import com.llmate.model.LlmToolCall;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Tool calls of {@code type=custom} ({@code custom:{name,input}}) keep their type through history and wire answers. */
class CustomToolCallWireTest {

    @Test
    void historyCustomCallIsWrittenInCustomLayoutInMappedMode() {
        LlmMessage assistant = new LlmMessage(com.llmate.model.MessageRole.ASSISTANT, "",
                List.of(new LlmToolCall("call_1", "apply_patch", "*** Begin Patch", LlmToolCall.TYPE_CUSTOM)),
                null, null);

        Map<String, Object> wire = OpenAiWireMapper.message(assistant);

        List<?> tc = (List<?>) wire.get("tool_calls");
        Map<String, Object> call = castMap(tc.get(0));
        assertThat(call.get("type")).isEqualTo("custom");
        assertThat(call.get("id")).isEqualTo("call_1");
        assertThat(call).doesNotContainKey("function");
        assertThat(call.get("custom")).isEqualTo(Map.of("name", "apply_patch", "input", "*** Begin Patch"));
    }

    @Test
    void wireCustomCallComesBackTyped() {
        Map<String, Object> wireCall = Map.of("id", "call_2", "type", "custom",
                "custom", Map.of("name", "apply_patch", "input", "*** End Patch"));

        List<LlmToolCall> calls = OpenAiWireMapper.toolCalls(List.of(wireCall));

        assertThat(calls).containsExactly(
                new LlmToolCall("call_2", "apply_patch", "*** End Patch", LlmToolCall.TYPE_CUSTOM));
        assertThat(calls.get(0).isCustom()).isTrue();
    }

    @Test
    void functionCallStaysFunctionTyped() {
        LlmToolCall fn = new LlmToolCall("call_3", "get_weather", "{\"city\":\"Paris\"}");

        assertThat(fn.type()).isEqualTo(LlmToolCall.TYPE_FUNCTION);
        assertThat(fn.isCustom()).isFalse();
    }

    @Test
    void chatMessageDtoRoundTripsCustomCall() {
        Map<String, Object> customCall = Map.of("id", "call_4", "type", "custom",
                "custom", Map.of("name", "apply_patch", "input", "*** Begin Patch"));
        ChatMessageDto dto = new ChatMessageDto("assistant", "");
        dto.setToolCalls(List.of(customCall));

        LlmMessage model = dto.toModel();
        assertThat(model.getToolCalls()).containsExactly(
                new LlmToolCall("call_4", "apply_patch", "*** Begin Patch", LlmToolCall.TYPE_CUSTOM));

        Map<String, Object> back = ChatMessageDto.from(model).getToolCalls().get(0);
        assertThat(back.get("type")).isEqualTo("custom");
        assertThat(back.get("custom")).isEqualTo(Map.of("name", "apply_patch", "input", "*** Begin Patch"));
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> castMap(Object o) {
        return (Map<String, Object>) o;
    }
}
