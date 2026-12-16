package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.jayway.jsonpath.JsonPath;
import com.llmate.routing.RouterTestSupportAccess;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** /v1/conversations and the {@code conversation} parameter of /v1/responses. */
class OpenAiConversationsTest {

    private static final MediaType J = MediaType.APPLICATION_JSON;

    @Test
    void conversationLifecycleAndResponsesAppendToIt() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "hello");
        var conversations = new ConversationStore();
        MockMvc m = MockMvcBuilders.standaloneSetup(
                        new OpenAiConversationsController(conversations),
                        new OpenAiResponsesController(f.gateway(), new ResponseStore(), conversations))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();

        String created = m.perform(post("/v1/conversations").contentType(J).content(
                "{\"metadata\":{\"topic\":\"demo\"},\"items\":[{\"type\":\"message\",\"role\":\"user\",\"content\":\"hi\"}]}"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.object").value("conversation"))
                .andExpect(jsonPath("$.metadata.topic").value("demo")).andReturn().getResponse().getContentAsString();
        String id = JsonPath.read(created, "$.id");
        assertThat(id).startsWith("conv_");

        var started = m.perform(post("/v1/responses").contentType(J)
                .content("{\"model\":\"a/m\",\"conversation\":\"" + id + "\",\"input\":\"again\"}"))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk()).andExpect(jsonPath("$.conversation.id").value(id));
        assertThat(f.lastRequest().getMessages()).extracting(x -> x.getContent()).containsExactly("hi", "again");

        // the conversation now holds: hi, again, hello (asc)
        m.perform(get("/v1/conversations/" + id + "/items").param("order", "asc"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.data.length()").value(3))
                .andExpect(jsonPath("$.data[2].content[0].text").value("hello")).andExpect(jsonPath("$.has_more").value(false));
        String page = m.perform(get("/v1/conversations/" + id + "/items").param("order", "asc").param("limit", "1"))
                .andExpect(jsonPath("$.has_more").value(true)).andReturn().getResponse().getContentAsString();
        String first = JsonPath.read(page, "$.last_id");
        m.perform(get("/v1/conversations/" + id + "/items").param("order", "asc").param("after", first).param("limit", "5"))
                .andExpect(jsonPath("$.data.length()").value(2));
        m.perform(get("/v1/conversations/" + id + "/items/" + first)).andExpect(status().isOk())
                .andExpect(jsonPath("$.content[0].text").value("hi"));

        m.perform(post("/v1/conversations/" + id + "/items").contentType(J)
                .content("{\"items\":[{\"type\":\"message\",\"role\":\"user\",\"content\":\"extra\"}]}"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.data[0].id").isString());
        m.perform(delete("/v1/conversations/" + id + "/items/" + first)).andExpect(status().isOk());
        m.perform(get("/v1/conversations/" + id + "/items/" + first)).andExpect(status().isNotFound());
        m.perform(post("/v1/conversations/" + id).contentType(J).content("{\"metadata\":{\"k\":\"v\"}}"))
                .andExpect(jsonPath("$.metadata.k").value("v"));

        m.perform(delete("/v1/conversations/" + id)).andExpect(jsonPath("$.deleted").value(true))
                .andExpect(jsonPath("$.object").value("conversation.deleted"));
        m.perform(get("/v1/conversations/" + id)).andExpect(status().isNotFound());
        m.perform(post("/v1/responses").contentType(J)
                .content("{\"model\":\"a/m\",\"conversation\":\"" + id + "\",\"input\":\"x\"}"))
                .andExpect(status().isNotFound());
    }

    @Test
    void everyItemTypeIsStoredAndOnlyReplayableTypesReachTheModel() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "hello");
        var conversations = new ConversationStore();
        MockMvc m = MockMvcBuilders.standaloneSetup(
                        new OpenAiConversationsController(conversations),
                        new OpenAiResponsesController(f.gateway(), new ResponseStore(), conversations))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();

        String created = m.perform(post("/v1/conversations").contentType(J).content(
                "{\"items\":[{\"type\":\"message\",\"role\":\"user\",\"content\":\"hi\"},"
                + "{\"type\":\"reasoning\",\"summary\":[]},"
                + "{\"type\":\"mcp_call\",\"name\":\"search\",\"server_label\":\"docs\"}]}"))
                .andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
        String id = JsonPath.read(created, "$.id");

        String items = m.perform(get("/v1/conversations/" + id + "/items").param("order", "asc"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.data.length()").value(3))
                .andExpect(jsonPath("$.data[1].type").value("reasoning"))
                .andExpect(jsonPath("$.data[1].id").value(org.hamcrest.Matchers.startsWith("rs_")))
                .andExpect(jsonPath("$.data[2].type").value("mcp_call"))
                .andExpect(jsonPath("$.data[2].server_label").value("docs"))
                .andReturn().getResponse().getContentAsString();
        String mcpId = JsonPath.read(items, "$.data[2].id");
        m.perform(get("/v1/conversations/" + id + "/items/" + mcpId)).andExpect(status().isOk())
                .andExpect(jsonPath("$.name").value("search"));
        m.perform(post("/v1/conversations/" + id + "/items").contentType(J)
                .content("{\"items\":[{\"type\":\"file_search_call\",\"status\":\"completed\"}]}"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.data[0].id").value(org.hamcrest.Matchers.startsWith("fs_")));

        var started = m.perform(post("/v1/responses").contentType(J)
                .content("{\"model\":\"a/m\",\"conversation\":\"" + id + "\",\"input\":\"again\"}"))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk());
        assertThat(f.lastRequest().getMessages()).extracting(x -> x.getContent()).containsExactly("hi", "again");
    }

    @Test
    void includeIsAcceptedOnTheItemEndpointsAndAnUnknownValueIs400() throws Exception {
        var conversations = new ConversationStore();
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiConversationsController(conversations))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        String created = m.perform(post("/v1/conversations").contentType(J).content(
                "{\"items\":[{\"type\":\"message\",\"role\":\"user\",\"content\":\"hi\"}]}"))
                .andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
        String id = JsonPath.read(created, "$.id");

        // known values (repeated or bracketed) are accepted and the stored item comes back in full
        String items = m.perform(get("/v1/conversations/" + id + "/items").param("include", "message.output_text.logprobs")
                .param("include[]", "reasoning.encrypted_content"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.data.length()").value(1))
                .andReturn().getResponse().getContentAsString();
        String itemId = JsonPath.read(items, "$.data[0].id");
        m.perform(get("/v1/conversations/" + id + "/items/" + itemId).param("include", "file_search_call.results"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.content[0].text").value("hi"));
        m.perform(post("/v1/conversations/" + id + "/items").param("include", "web_search_call.action.sources").contentType(J)
                .content("{\"items\":[{\"type\":\"message\",\"role\":\"user\",\"content\":\"more\"}]}"))
                .andExpect(status().isOk());

        // an unknown value is refused in the OpenAI shape, on each of the three endpoints
        m.perform(get("/v1/conversations/" + id + "/items").param("include", "nope"))
                .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.param").value("include"))
                .andExpect(jsonPath("$.error.code").value("invalid_value"));
        m.perform(get("/v1/conversations/" + id + "/items/" + itemId).param("include", "nope"))
                .andExpect(status().isBadRequest());
        m.perform(post("/v1/conversations/" + id + "/items").param("include", "nope").contentType(J)
                .content("{\"items\":[{\"type\":\"message\",\"role\":\"user\",\"content\":\"x\"}]}"))
                .andExpect(status().isBadRequest());
    }

    @Test
    void metadataAndItemCountLimitsAreEnforcedWithInvalidRequestError() throws Exception {
        var conversations = new ConversationStore();
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiConversationsController(conversations))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();

        // 16 pairs and a 64-char key with a 512-char value are at the limit: accepted
        String okKey = "k".repeat(64);
        String okValue = "v".repeat(512);
        m.perform(post("/v1/conversations").contentType(J).content(
                "{\"metadata\":{\"" + okKey + "\":\"" + okValue + "\"}}"))
                .andExpect(status().isOk());
        StringBuilder sixteen = new StringBuilder("{");
        for (int i = 0; i < 16; i++) {
            sixteen.append(i > 0 ? "," : "").append("\"k").append(i).append("\":\"v\"");
        }
        String created = m.perform(post("/v1/conversations").contentType(J).content("{\"metadata\":" + sixteen.append("}").toString() + "}"))
                .andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
        String id = JsonPath.read(created, "$.id");

        // 17 pairs refused
        m.perform(post("/v1/conversations").contentType(J).content(
                "{\"metadata\":" + sixteen.substring(0, sixteen.length() - 1) + ",\"extra\":\"v\"}}"))
                .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.type").value("invalid_request_error"))
                .andExpect(jsonPath("$.error.param").value("metadata"));
        // key of 65 chars refused
        m.perform(post("/v1/conversations").contentType(J).content(
                "{\"metadata\":{\"" + "k".repeat(65) + "\":\"v\"}}"))
                .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.param").value("metadata"));
        // value of 513 chars refused, on update too
        m.perform(post("/v1/conversations").contentType(J).content(
                "{\"metadata\":{\"a\":\"" + "v".repeat(513) + "\"}}"))
                .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.param").value("metadata"));
        m.perform(post("/v1/conversations/" + id).contentType(J).content(
                "{\"metadata\":{\"a\":\"" + "v".repeat(513) + "\"}}"))
                .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.type").value("invalid_request_error"));

        // 20 items accepted on create, 21 refused on create and on add-items
        StringBuilder twenty = new StringBuilder("{\"items\":[");
        for (int i = 0; i < 20; i++) {
            twenty.append(i > 0 ? "," : "").append("{\"type\":\"message\",\"role\":\"user\",\"content\":\"x\"}");
        }
        m.perform(post("/v1/conversations").contentType(J).content(twenty.append("]}").toString()))
                .andExpect(status().isOk());
        String twentyOne = "{\"items\":[" + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"x\"}," .repeat(20)
                + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"x\"}]}";
        m.perform(post("/v1/conversations").contentType(J).content(twentyOne))
                .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.param").value("items"));
        m.perform(post("/v1/conversations/" + id + "/items").contentType(J).content(twentyOne))
                .andExpect(status().isBadRequest()).andExpect(jsonPath("$.error.type").value("invalid_request_error"));
    }

    /** The 27 {@code ConversationItem} types of the spec (discriminator {@code type}). */
    private static final java.util.List<String> SPEC_ITEM_TYPES = java.util.List.of("message", "function_call",
            "function_call_output", "file_search_call", "web_search_call", "image_generation_call", "computer_call",
            "computer_call_output", "tool_search_call", "tool_search_output", "additional_tools", "configuration_update",
            "reasoning", "program", "program_output", "compaction", "code_interpreter_call", "shell_call",
            "shell_call_output", "apply_patch_call", "apply_patch_call_output", "mcp_list_tools", "mcp_approval_request",
            "mcp_approval_response", "mcp_call", "custom_tool_call", "custom_tool_call_output");

    @Test
    void everySpecItemTypeIsStoredAndReturnedVerbatimAndReplayDoesNotFail() throws Exception {
        assertThat(SPEC_ITEM_TYPES).hasSize(27).doesNotHaveDuplicates();
        var f = RouterTestSupportAccess.scripted("a", "hello");
        var conversations = new ConversationStore();
        MockMvc m = MockMvcBuilders.standaloneSetup(
                        new OpenAiConversationsController(conversations),
                        new OpenAiResponsesController(f.gateway(), new ResponseStore(), conversations))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        var mapper = new com.fasterxml.jackson.databind.ObjectMapper();

        // one item per type, with an explicit id and a probe field that must come back untouched
        java.util.List<java.util.Map<String, Object>> sent = new java.util.ArrayList<>();
        for (String type : SPEC_ITEM_TYPES) {
            java.util.Map<String, Object> item = new java.util.LinkedHashMap<>();
            item.put("type", type);
            item.put("id", "probe_" + type);
            switch (type) {
                case "message" -> {
                    item.put("role", "user");
                    item.put("content", java.util.List.of(java.util.Map.of("type", "input_text", "text", "hi")));
                }
                case "function_call" -> {
                    item.put("call_id", "call_1");
                    item.put("name", "lookup");
                    item.put("arguments", "{}");
                }
                case "function_call_output" -> {
                    item.put("call_id", "call_1");
                    item.put("output", "42");
                }
                case "custom_tool_call" -> {
                    item.put("call_id", "call_2");
                    item.put("name", "patch");
                    item.put("input", "x");
                }
                case "custom_tool_call_output" -> {
                    item.put("call_id", "call_2");
                    item.put("output", "ok");
                }
                default -> { }
            }
            item.put("x_probe", java.util.Map.of("type", type, "n", sent.size()));
            sent.add(item);
        }
        // at most 20 items per request: create with the first 20, add the rest
        String created = m.perform(post("/v1/conversations").contentType(J)
                        .content(mapper.writeValueAsString(java.util.Map.of("items", sent.subList(0, 20)))))
                .andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
        String id = JsonPath.read(created, "$.id");
        m.perform(post("/v1/conversations/" + id + "/items").contentType(J)
                        .content(mapper.writeValueAsString(java.util.Map.of("items", sent.subList(20, 27)))))
                .andExpect(status().isOk()).andExpect(jsonPath("$.data.length()").value(7));

        // each item comes back, by id, exactly as sent
        for (var item : sent) {
            String body = m.perform(get("/v1/conversations/" + id + "/items/" + item.get("id")))
                    .andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
            assertThat(mapper.readValue(body, java.util.Map.class)).as("type %s", item.get("type")).isEqualTo(item);
        }
        // and the list keeps the insertion order
        String listed = m.perform(get("/v1/conversations/" + id + "/items").param("order", "asc").param("limit", "100"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.data.length()").value(27))
                .andReturn().getResponse().getContentAsString();
        assertThat(JsonPath.<java.util.List<String>>read(listed, "$.data[*].type")).isEqualTo(SPEC_ITEM_TYPES);

        // a response on that conversation builds its history from them without failing
        var started = m.perform(post("/v1/responses").contentType(J)
                .content("{\"model\":\"a/m\",\"conversation\":\"" + id + "\",\"input\":\"again\"}"))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk());
        assertThat(f.lastRequest().getMessages().getLast().getContent()).isEqualTo("again");
    }
}
