package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.routing.RouterTestSupportAccess;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** POST /v1/responses/compact: the model summarises the input into a compaction item (LLMate_work-3lh.10). */
class ResponsesCompactEndpointTest {

    private MockMvc mvc(RouterTestSupportAccess.Fixture f) {
        return MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    @Test
    void compactsUserMessagesAndASummaryItem() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "User asked about Paris weather.");
        mvc(f).perform(post("/v1/responses/compact").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":[{\"role\":\"user\",\"content\":\"weather in Paris?\"}]}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("response.compaction"))
                .andExpect(jsonPath("$.output[0].type").value("message"))
                .andExpect(jsonPath("$.output[0].role").value("user"))
                .andExpect(jsonPath("$.output[0].content[0].text").value("weather in Paris?"))
                .andExpect(jsonPath("$.output[1].type").value("compaction"))
                .andExpect(jsonPath("$.output[1].encrypted_content").value("User asked about Paris weather."))
                .andExpect(jsonPath("$.usage.total_tokens").exists());
        assertThat(f.lastRequest().getMessages().get(f.lastRequest().getMessages().size() - 1).getContent())
                .contains("Summarize the conversation");
    }

    @Test
    void modelIsRequired() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "x");
        mvc(f).perform(post("/v1/responses/compact").contentType(MediaType.APPLICATION_JSON).content("{\"input\":\"hi\"}"))
                .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.param").value("model"));
    }

    private com.fasterxml.jackson.databind.JsonNode call(MockMvc m, String json) throws Exception {
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(json))
                .andExpect(org.springframework.test.web.servlet.result.MockMvcResultMatchers.request().asyncStarted()).andReturn();
        var res = m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch(started))
                .andExpect(status().isOk()).andReturn();
        return new com.fasterxml.jackson.databind.ObjectMapper().readTree(res.getResponse().getContentAsString());
    }

    @Test
    void pastTheThresholdTheContextIsCompactedAndTheItemLeadsTheOutput() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "answer");
        var r = call(mvc(f), "{\"model\":\"a/m\",\"input\":\"hello there, a fairly long question\","
                + "\"context_management\":[{\"type\":\"compaction\",\"compact_threshold\":1}]}");
        assertThat(r.at("/output/0/type").asText()).isEqualTo("compaction");
        assertThat(r.at("/output/1/type").asText()).isEqualTo("message");
        assertThat(r.at("/output/0/encrypted_content").asText()).isEqualTo("answer");
    }

    @Test
    void underTheThresholdNothingIsCompacted() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "answer");
        var r = call(mvc(f), "{\"model\":\"a/m\",\"input\":\"hi\","
                + "\"context_management\":[{\"type\":\"compaction\",\"compact_threshold\":100000}]}");
        assertThat(r.at("/output/0/type").asText()).isEqualTo("message");
    }

    @Test
    void streamedCallsAreCompactedAndReplayedAsEvents() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "answer");
        var m = mvc(f);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"stream\":true,\"input\":\"hello there, a fairly long question\","
                        + "\"context_management\":[{\"type\":\"compaction\",\"compact_threshold\":1}]}"))
                .andExpect(org.springframework.test.web.servlet.result.MockMvcResultMatchers.request().asyncStarted()).andReturn();
        var dispatched = m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch(started))
                .andExpect(status().isOk()).andReturn();
        String res = dispatched.getResponse().getContentAsString();
        for (int i = 0; i < 100 && !res.contains("event:response.completed"); i++) {
            Thread.sleep(50);
            res = dispatched.getResponse().getContentAsString();
        }
        assertThat(res).contains("event:response.created").contains("\"type\":\"compaction\"")
                .contains("event:response.completed");
    }

    @Test
    void backgroundRunsStoreTheCompactionItemLeadingTheirOutput() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "answer");
        var m = mvc(f);
        var first = call(m, "{\"model\":\"a/m\",\"background\":true,\"input\":\"hello there, a fairly long question\","
                + "\"context_management\":[{\"type\":\"compaction\",\"compact_threshold\":1}]}");
        String id = first.at("/id").asText();
        com.fasterxml.jackson.databind.JsonNode last = null;
        for (int i = 0; i < 100; i++) {
            String body = m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get("/v1/responses/" + id))
                    .andReturn().getResponse().getContentAsString();
            last = new com.fasterxml.jackson.databind.ObjectMapper().readTree(body);
            if ("completed".equals(last.path("status").asText())) {
                break;
            }
            Thread.sleep(50);
        }
        assertThat(last.path("status").asText()).isEqualTo("completed");
        assertThat(last.at("/output/0/type").asText()).isEqualTo("compaction");
        assertThat(last.at("/output/1/type").asText()).isEqualTo("message");
    }

    @Test
    void aConversationIsCompactedInPlace() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "answer");
        var conversations = new ConversationStore();
        var conv = conversations.create(java.util.Map.of(), java.util.List.of(
                java.util.Map.of("type", "message", "role", "user", "content", "an earlier and fairly long question")));
        var m = MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway(), new ResponseStore(), conversations))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        var r = call(m, "{\"model\":\"a/m\",\"conversation\":\"" + conv.id() + "\",\"input\":\"and now?\","
                + "\"context_management\":[{\"type\":\"compaction\",\"compact_threshold\":1}]}");
        assertThat(r.at("/output/0/type").asText()).isEqualTo("compaction");
        var types = conversations.load(conv.id()).orElseThrow().items().stream().map(i -> String.valueOf(i.get("type"))).toList();
        assertThat(types).containsExactly("message", "compaction", "message", "message");
    }
}
