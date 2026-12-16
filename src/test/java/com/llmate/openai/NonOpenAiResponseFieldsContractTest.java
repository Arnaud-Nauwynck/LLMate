package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmChatResponse;
import com.llmate.provider.openaicompat.GenericOpenAiCompatibleAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;

/**
 * Contract: a non-OpenAI deployment (an {@code openai-compatible} upstream, the path used by the Spring-AI based
 * adapters such as Groq, DeepSeek, Perplexity, Moonshot, ...) returns the optional OpenAI response fields when the
 * upstream sends them.
 *
 * <p>Adapter matrix (checked by reading the code, LLMate_work-8jk.3):
 * <ul>
 *   <li>{@code OpenAiCompatibleProviderAdapter} and its subclasses (Cohere, DeepSeek, GoogleGenAi, Groq, HuggingFace,
 *       MiniMax, Moonshot, Nvidia, OciGenAi, Perplexity, QianFan, ZhiPuAi, GenericOpenAiCompatible): {@code annotations},
 *       {@code audio} and {@code refusal} survive (through {@code OpenAiChatSupport.assistant}); {@code system_fingerprint},
 *       {@code service_tier} and {@code choices[].logprobs} are DROPPED by {@code mapResponse}.</li>
 *   <li>{@code AnthropicProviderAdapter}, {@code MistralProviderAdapter}, {@code OllamaProviderAdapter}: native wire
 *       formats, no mapping of any of the five fields; all of them are DROPPED.</li>
 *   <li>{@code OpenAiProviderAdapter} / {@code OpenAiWireAdapter}: the OpenAI path, covered by
 *       {@link OpenAiFingerprintTierTest} and {@link OpenAiLogprobsWireTest}.</li>
 * </ul>
 */
class NonOpenAiResponseFieldsContractTest {

    private static final String ANSWER = """
        {"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"up-model","system_fingerprint":"fp_up1",
         "service_tier":"default","choices":[
          {"index":0,"finish_reason":"stop","logprobs":{"content":[{"token":"Hi","logprob":-0.1,"bytes":[72,105],"top_logprobs":[]}],"refusal":null},
           "message":{"role":"assistant","content":"Hi there",
            "annotations":[{"type":"url_citation","url_citation":{"end_index":8,"start_index":0,"title":"Home","url":"https://example.com/"}}],
            "audio":{"id":"audio_1","data":"UklGRg==","expires_at":1729018505,"transcript":"Hi there"}}}],
         "usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}""";

    /** Runs one chat call through the compatible adapter against a fake upstream answering with {@link #ANSWER}. */
    private static LlmChatResponse chat() throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            ex.getRequestBody().readAllBytes();
            byte[] out = ANSWER.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            var adapter = new GenericOpenAiCompatibleAdapter(Deployment.builder("d1", "g", "openai-compatible", "up-model")
                    .apiKey("k").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort()).build());
            var req = OpenAiController.toChatRequest(Map.of("model", "up-model",
                    "messages", List.of(Map.of("role", "user", "content", "hi")),
                    "modalities", List.of("text", "audio"), "audio", Map.of("voice", "alloy", "format", "wav")), Map.of());
            req.setModel("up-model");
            return adapter.chat(req);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void annotationsAndAudioSurviveTheCompatiblePath() throws Exception {
        var msg = chat().getChoices().get(0).getMessage();
        assertThat(msg.getAnnotations()).hasSize(1);
        assertThat(msg.getAnnotations().get(0)).containsEntry("type", "url_citation");
        assertThat(msg.getAudioOutput()).containsEntry("id", "audio_1").containsEntry("transcript", "Hi there");
    }

    /** Dropped today: {@code OpenAiCompatibleProviderAdapter.mapResponse} never sets the fingerprint or the tier. */
    @Disabled("LLMate_work-8jk.3: compatible path drops system_fingerprint and service_tier")
    @Test
    void systemFingerprintAndServiceTierSurviveTheCompatiblePath() throws Exception {
        LlmChatResponse r = chat();
        assertThat(r.getSystemFingerprint()).isEqualTo("fp_up1");
        assertThat(r.getServiceTier()).isEqualTo("default");
    }

    /** Dropped today: {@code OpenAiCompatibleProviderAdapter.mapResponse} builds {@code LlmChoice} without logprobs. */
    @Disabled("LLMate_work-8jk.3: compatible path drops choices[].logprobs")
    @Test
    void choiceLogprobsSurviveTheCompatiblePath() throws Exception {
        var choice = chat().getChoices().get(0);
        assertThat(choice.getLogprobs()).containsKey("content");
    }
}
