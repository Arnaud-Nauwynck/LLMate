package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.dto.ChatMessageDto;
import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import com.llmate.provider.openaiwire.OpenAiWireMapper;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** {@code image_url.detail} and the message {@code name} are kept on the message and re-emitted by the mapped wire mode. */
class ImageDetailWireTest {

    @Test
    void detailIsKeptAndReEmitted() throws Exception {
        LlmMessage m = new ObjectMapper().readValue("""
            {"role":"user","content":[{"type":"text","text":"what"},
             {"type":"image_url","image_url":{"url":"https://x/a.png","detail":"high"}},
             {"type":"image_url","image_url":{"url":"https://x/b.png"}}]}""", ChatMessageDto.class).toModel();
        assertThat(m.getImages()).containsExactly("https://x/a.png", "https://x/b.png");
        assertThat(m.imageDetail(0)).isEqualTo("high");
        assertThat(m.imageDetail(1)).isNull();

        var wire = OpenAiWireMapper.chatBody(LlmChatRequest.builder().model("m").message(m).build(), false);
        @SuppressWarnings("unchecked")
        var parts = (List<Map<String, Object>>) ((List<Map<String, Object>>) wire.get("messages")).get(0).get("content");
        assertThat(parts.get(1)).isEqualTo(Map.of("type", "image_url", "image_url", Map.of("url", "https://x/a.png", "detail", "high")));
        assertThat(parts.get(2)).isEqualTo(Map.of("type", "image_url", "image_url", Map.of("url", "https://x/b.png")));

        LlmMessage plain = new ObjectMapper().readValue("""
            {"role":"user","content":[{"type":"image_url","image_url":{"url":"https://x/a.png"}}]}""", ChatMessageDto.class).toModel();
        assertThat(plain.getImageDetails()).isNull();
    }

    @Test
    void messageNameIsKeptAndReEmitted() throws Exception {
        LlmMessage m = new ObjectMapper().readValue("""
            {"role":"user","name":"alice","content":"hi"}""", ChatMessageDto.class).toModel();
        assertThat(m.getName()).isEqualTo("alice");
        var wire = OpenAiWireMapper.chatBody(LlmChatRequest.builder().model("m").message(m).build(), false);
        assertThat(((List<?>) wire.get("messages")).get(0)).isEqualTo(Map.of("role", "user", "content", "hi", "name", "alice"));
    }
}
