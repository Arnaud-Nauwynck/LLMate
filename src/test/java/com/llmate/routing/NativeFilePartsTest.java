package com.llmate.routing;

import static com.llmate.routing.RouterTestSupport.*;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.exception.LlmException;
import com.llmate.exception.LlmFailureKind;
import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** Inline PDF parts on Ollama / Mistral: 400 UNSUPPORTED_PARAMS, or dropped with drop-params; images pass (a4u.8). */
class NativeFilePartsTest {

    private static final String PDF = "data:application/pdf;base64,JVBERi0xLjQK";
    private static final String PNG = "data:image/png;base64,iVBORw0KGgo=";

    private static LlmChatRequest request(String provider, List<Map<String, Object>> files) {
        LlmMessage m = LlmMessage.builder().role(com.llmate.model.MessageRole.USER).content("summarise").files(files).build();
        return LlmChatRequest.builder().provider(provider).model("m").message(m).build();
    }

    @Test
    void mistralRefusesAnInlinePdf() {
        FakeAdapter mistral = new FakeAdapter("mistral").thenOk("never");
        Rig rig = new Rig().build(mistral);

        assertThatThrownBy(() -> rig.gateway.chat(request("mistral", List.of(Map.of("file_data", PDF)))))
                .isInstanceOf(LlmException.class).hasMessageContaining("takes images only")
                .satisfies(e -> assertThat(((LlmException) e).failureKind()).isEqualTo(LlmFailureKind.UNSUPPORTED_PARAMS));
        assertThat(mistral.calls).isEmpty();
    }

    @Test
    void dropParamsSendsTheTextOnlyToOllama() {
        FakeAdapter ollama = new FakeAdapter("ollama").thenOk("ok");
        Rig rig = new Rig().configure(p -> p.getRouting().setDropParams(true)).build(ollama);

        rig.gateway.chat(request("ollama", List.of(Map.of("file_data", PDF))));

        assertThat(ollama.calls).hasSize(1);
        LlmMessage sent = ollama.calls.get(0).getMessages().get(0);
        assertThat(sent.hasFiles()).isFalse();
        assertThat(sent.getContent()).isEqualTo("summarise");
    }

    @Test
    void imagePartsPassToMistral() {
        FakeAdapter mistral = new FakeAdapter("mistral").thenOk("ok");
        Rig rig = new Rig().build(mistral);

        rig.gateway.chat(request("mistral", List.of(Map.of("file_data", PNG))));

        assertThat(mistral.calls).hasSize(1);
        assertThat(mistral.calls.get(0).getMessages().get(0).getFiles()).containsExactly(Map.of("file_data", PNG));
    }

    @Test
    void openAiKeepsThePdf() {
        FakeAdapter openai = new FakeAdapter("openai").thenOk("ok");
        Rig rig = new Rig().build(openai);

        rig.gateway.chat(request("openai", List.of(Map.of("file_data", PDF))));

        assertThat(openai.calls.get(0).getMessages().get(0).getFiles()).containsExactly(Map.of("file_data", PDF));
    }
}
