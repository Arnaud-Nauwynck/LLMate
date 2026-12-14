package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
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
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** choice.logprobs (LLMate_work-a4u.6): Spring AI drops it, so requests that ask for logprobs go to the wire and keep it. */
class OpenAiLogprobsWireTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private static final String ANSWER = """
        {"id":"x","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop",
         "message":{"role":"assistant","content":"Hi"},
         "logprobs":{"content":[{"token":"Hi","logprob":-0.1,"bytes":[72,105],
           "top_logprobs":[{"token":"Hi","logprob":-0.1,"bytes":[72,105]},{"token":"Hey","logprob":-2.3,"bytes":[72,101,121]}]}],
           "refusal":null}}],
         "usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}""";

    private static final String ANSWER_PLAIN = """
        {"id":"x","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop",
         "message":{"role":"assistant","content":"Hi"}}],
         "usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}""";

    private static LlmChatRequest request(boolean logprobs) {
        LlmChatRequest.Builder b = LlmChatRequest.builder().model("gpt-x")
                .messages(List.of(LlmMessage.user("say hi")));
        if (logprobs) {
            b.providerOptions(Map.of("logprobs", true, "top_logprobs", 2));
        }
        return b.build();
    }

    /** Runs one chat call against a fake OpenAI upstream; returns the answer and the JSON body the upstream received. */
    private static Object[] chat(LlmChatRequest req, AtomicReference<JsonNode> sentBody) throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        srv.createContext("/", ex -> {
            JsonNode body = JSON.readTree(ex.getRequestBody().readAllBytes());
            sentBody.set(body);
            // like OpenAI: logprobs come back only when the request asked for them
            String answer = body.has("logprobs") ? ANSWER : ANSWER_PLAIN;
            byte[] out = answer.getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, out.length);
            ex.getResponseBody().write(out);
            ex.close();
        });
        srv.start();
        try {
            String base = "http://127.0.0.1:" + srv.getAddress().getPort() + "/v1";
            LlmChatResponse r = new OpenAiProviderAdapter(new Deployment("d", "g", "openai", "gpt-x", "k", base, 1)).chat(req);
            return new Object[] {r};
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void logprobsAreSentAndReturnedOnTheChoiceAndInTheOpenAiShape() throws Exception {
        AtomicReference<JsonNode> sent = new AtomicReference<>();
        LlmChatResponse r = (LlmChatResponse) chat(request(true), sent)[0];

        assertThat(sent.get().path("logprobs").asBoolean()).isTrue();
        assertThat(sent.get().path("top_logprobs").asInt()).isEqualTo(2);
        Map<String, Object> lp = r.getChoices().get(0).getLogprobs();
        assertThat(lp).containsKey("content");
        Map<?, ?> first = (Map<?, ?>) ((List<?>) lp.get("content")).get(0);
        assertThat(first.get("token")).isEqualTo("Hi");
        assertThat(first.get("logprob")).isEqualTo(-0.1);
        assertThat(((List<?>) first.get("top_logprobs"))).hasSize(2);

        // the answer of /v1/chat/completions carries choice.logprobs.content[] with token, logprob, top_logprobs
        Map<String, Object> choice = ((List<Map<String, Object>>) OpenAiController.chatResponse(r).get("choices")).get(0);
        Object content0 = ((List<?>) ((Map<?, ?>) choice.get("logprobs")).get("content")).get(0);
        assertThat((Map<String, Object>) content0).containsKeys("token", "logprob", "top_logprobs");
    }

    @Test
    void withoutLogprobsTheChoiceHasNoLogprobsKey() throws Exception {
        AtomicReference<JsonNode> sent = new AtomicReference<>();
        LlmChatResponse r = (LlmChatResponse) chat(request(false), sent)[0];

        assertThat(sent.get().has("logprobs")).isFalse();
        assertThat(r.getChoices().get(0).getLogprobs()).isNull();
        Map<String, Object> choice = ((List<Map<String, Object>>) OpenAiController.chatResponse(r).get("choices")).get(0);
        assertThat(choice.containsKey("logprobs")).isFalse();
    }
}
