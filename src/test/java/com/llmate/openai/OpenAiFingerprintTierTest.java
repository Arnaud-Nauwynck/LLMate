package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmChatResponse;
import com.llmate.model.LlmMessage;
import com.llmate.provider.openai.OpenAiProviderAdapter;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** system_fingerprint / service_tier (LLMate_work-ykx): the global openai provider answers through the wire client, so they come back. */
class OpenAiFingerprintTierTest {

    private static final String WITH_FIELDS = """
        {"id":"chatcmpl-1","object":"chat.completion","model":"gpt-x","system_fingerprint":"fp_abc123",
         "service_tier":"default","choices":[{"index":0,"finish_reason":"stop",
         "message":{"role":"assistant","content":"Hi"}}],
         "usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}""";

    private static final String WITHOUT_FIELDS = """
        {"id":"chatcmpl-2","object":"chat.completion","model":"gpt-x","choices":[{"index":0,"finish_reason":"stop",
         "message":{"role":"assistant","content":"Hi"}}],
         "usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}""";

    /** Runs one chat call against a fake OpenAI upstream that answers with {@code answer}. */
    private static LlmChatResponse chat(String answer) throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            ex.getRequestBody().readAllBytes();
            byte[] out = answer.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            String base = "http://127.0.0.1:" + srv.getAddress().getPort() + "/v1";
            LlmChatRequest req = LlmChatRequest.builder().model("gpt-x").messages(List.of(LlmMessage.user("say hi"))).build();
            return new OpenAiProviderAdapter(new Deployment("d", "g", "openai", "gpt-x", "k", base, 1)).chat(req);
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void fingerprintAndServiceTierAreReturnedWhenTheUpstreamSendsThem() throws Exception {
        LlmChatResponse r = chat(WITH_FIELDS);

        assertThat(r.getSystemFingerprint()).isEqualTo("fp_abc123");
        assertThat(r.getServiceTier()).isEqualTo("default");
        Map<String, Object> out = OpenAiController.chatResponse(r);
        assertThat(out).containsEntry("system_fingerprint", "fp_abc123").containsEntry("service_tier", "default");
    }

    @Test
    void fingerprintAndServiceTierAreOmittedWhenTheUpstreamDoesNotSendThem() throws Exception {
        LlmChatResponse r = chat(WITHOUT_FIELDS);

        assertThat(r.getSystemFingerprint()).isNull();
        assertThat(r.getServiceTier()).isNull();
        Map<String, Object> out = OpenAiController.chatResponse(r);
        assertThat(out.containsKey("system_fingerprint")).isFalse();
        assertThat(out.containsKey("service_tier")).isFalse();
    }
}
