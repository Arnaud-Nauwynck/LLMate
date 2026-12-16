package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmStreamChunk;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** A streamed chat answer is rebuilt into the chat.completion that store=true keeps. */
class StreamedCompletionTest {

    private static LlmStreamChunk wire(String json) {
        return LlmStreamChunk.builder().wireData(json).build();
    }

    @SuppressWarnings("unchecked")
    @Test
    void wireFramesAreMergedIntoOneCompletion() {
        StreamedCompletion s = new StreamedCompletion("req");
        s.accept(wire("{\"id\":\"chatcmpl-1\",\"model\":\"gpt\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"He\"}}]}"));
        s.accept(wire("{\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"llo\",\"tool_calls\":[{\"index\":0,\"id\":\"t1\","
                + "\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\"\"}}]}}]}"));
        s.accept(wire("{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\":1}\"}}]},\"finish_reason\":\"tool_calls\"}]}"));
        s.accept(wire("{\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}"));
        s.accept(wire("[DONE]"));

        Map<String, Object> c = s.toCompletion();
        assertThat(c).containsEntry("id", "chatcmpl-1").containsEntry("model", "gpt").containsEntry("object", "chat.completion");
        Map<String, Object> choice = ((List<Map<String, Object>>) c.get("choices")).get(0);
        Map<String, Object> msg = (Map<String, Object>) choice.get("message");
        assertThat(msg.get("content")).isEqualTo("Hello");
        assertThat(choice.get("finish_reason")).isEqualTo("tool_calls");
        Map<String, Object> call = ((List<Map<String, Object>>) msg.get("tool_calls")).get(0);
        assertThat(call.get("id")).isEqualTo("t1");
        assertThat(((Map<String, Object>) call.get("function")).get("arguments")).isEqualTo("{\"a\":1}");
        assertThat(((Map<String, Object>) c.get("usage")).get("total_tokens")).isEqualTo(5);
    }
}
