package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmMessage;
import com.llmate.provider.openaicompat.GenericOpenAiCompatibleAdapter;
import com.llmate.provider.openaiwire.OpenAiWireMapper;
import com.llmate.routing.Deployment;
import com.sun.net.httpserver.HttpServer;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** {@code message.annotations} (web search {@code url_citation}) are returned on chat and mapped on the Responses bridge. */
class ChatAnnotationsTest {

    private static final Map<String, Object> CITATION = Map.of("type", "url_citation", "url_citation",
            Map.of("end_index", 40, "start_index", 5, "title", "News", "url", "https://example.com/news"));

    private static final String ANSWER = """
        {"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"gpt-4o-search-preview","choices":[
          {"index":0,"message":{"role":"assistant","content":"Today: something happened in the news.","refusal":null,
            "annotations":[{"type":"url_citation","url_citation":{"end_index":40,"start_index":5,"title":"News","url":"https://example.com/news"}}]},
           "finish_reason":"stop"}],
         "usage":{"prompt_tokens":5,"completion_tokens":9,"total_tokens":14}}""";

    @Test
    void springAiAdaptersReturnAnnotations() throws Exception {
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
            var adapter = new GenericOpenAiCompatibleAdapter(Deployment.builder("d1", "g", "openai-compatible", "m")
                    .apiKey("k").baseUrl("http://127.0.0.1:" + srv.getAddress().getPort()).build());
            var r = adapter.chat(LlmChatRequest.builder().model("m").message(LlmMessage.user("news?")).build());
            var json = new com.fasterxml.jackson.databind.ObjectMapper()
                    .configure(com.fasterxml.jackson.databind.SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS, true);
            assertThat(json.writeValueAsString(r.getChoices().get(0).getMessage().getAnnotations()))
                    .isEqualTo(json.writeValueAsString(List.of(CITATION)));
            @SuppressWarnings("unchecked")
            var msg = (Map<String, Object>) ((List<Map<String, Object>>) OpenAiController.chatResponse(r).get("choices")).get(0).get("message");
            assertThat(msg.get("annotations")).isSameAs(r.getChoices().get(0).getMessage().getAnnotations());
        } finally {
            srv.stop(0);
        }
    }

    @Test
    void wireAnswersAndResponsesBridgeKeepThem() throws Exception {
        @SuppressWarnings("unchecked")
        Map<String, Object> json = new com.fasterxml.jackson.databind.ObjectMapper().readValue(ANSWER, Map.class);
        var m = OpenAiWireMapper.chatResponse(json, "p", "m").getChoices().get(0).getMessage();
        assertThat(m.getAnnotations()).containsExactly(CITATION);

        assertThat(OpenAiResponsesController.outputAnnotations(List.of(CITATION, Map.of("type", "other"))))
                .containsExactly(Map.of("type", "url_citation", "start_index", 5, "end_index", 40,
                        "url", "https://example.com/news", "title", "News"));
    }
}
