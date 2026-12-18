package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.model.LlmStreamChunk;
import com.llmate.model.LlmToolCall;
import com.llmate.model.LlmUsage;
import com.llmate.model.MessageRole;
import com.llmate.routing.RouterTestSupportAccess;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import reactor.core.publisher.Flux;

/** /v1/responses: stateless Responses API bridged to chat (shapes from the OpenAPI examples). */
class OpenAiResponsesControllerTest {

    private MockMvc mvc(RouterTestSupportAccess.Fixture f) {
        return MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    @Test
    void blockingResponseHasOutputItemsAndUsage() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "hello");
        MockMvc m = mvc(f);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(
                "{\"model\":\"a/m\",\"instructions\":\"be brief\",\"max_output_tokens\":40,\"input\":["
                        + "{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hi\"}]}]}"))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("response"))
                .andExpect(jsonPath("$.status").value("completed"))
                .andExpect(jsonPath("$.output[0].type").value("message"))
                .andExpect(jsonPath("$.output[0].content[0].type").value("output_text"))
                .andExpect(jsonPath("$.output[0].content[0].text").value("hello"))
                .andExpect(jsonPath("$.usage.input_tokens").value(1))
                .andExpect(jsonPath("$.usage.input_tokens_details.cached_tokens").value(0));
        var sent = f.lastRequest();
        assertThat(sent.getMessages().get(0).getRole()).isEqualTo(MessageRole.SYSTEM);
        assertThat(sent.getMessages().get(1).getContent()).isEqualTo("hi");
        assertThat(sent.getMaxTokens()).isEqualTo(40);
    }

    @Test
    void functionCallItemsRoundTripIntoChatMessages() {
        Map<String, Object> body = Map.of("model", "m", "input", List.of(
                Map.of("role", "user", "content", "weather?"),
                Map.of("type", "function_call", "call_id", "c1", "name", "get_weather", "arguments", "{\"city\":\"Paris\"}"),
                Map.of("type", "function_call_output", "call_id", "c1", "output", "sunny")),
                "tools", List.of(Map.of("type", "function", "name", "get_weather", "parameters", Map.of("type", "object"))),
                "tool_choice", Map.of("type", "function", "name", "get_weather"),
                "text", Map.of("format", Map.of("type", "json_object")),
                "reasoning", Map.of("effort", "low"));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body, List.of());
        List<?> msgs = (List<?>) chat.get("messages");
        assertThat(msgs).hasSize(3);
        assertThat(((Map<?, ?>) msgs.get(1)).get("tool_calls")).asList().hasSize(1);
        assertThat(((Map<?, ?>) msgs.get(2)).get("role")).isEqualTo("tool");
        assertThat(((Map<?, ?>) ((List<?>) chat.get("tools")).get(0)).get("function")).isInstanceOf(Map.class);
        assertThat(chat.get("tool_choice")).isEqualTo(Map.of("type", "function", "function", Map.of("name", "get_weather")));
        assertThat(chat.get("reasoning_effort")).isEqualTo("low");
        assertThat(chat.get("response_format")).isEqualTo(Map.of("type", "json_object"));
    }

    @Test
    void unsupportedFeaturesAreRefusedInOpenAiShape() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "x");
        mvc(f).perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"hi\",\"previous_response_id\":\"resp_1\"}"))
                .andExpect(status().isNotFound())
                .andExpect(jsonPath("$.error.param").value("previous_response_id"))
                .andExpect(jsonPath("$.error.code").value("not_found"));
        // built-in tools go to an openai-passthrough deployment; there is none here
        MockMvc m = mvc(f);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"hi\",\"tools\":[{\"type\":\"computer_use\"}]}")).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("tools"));
    }

    /** An audio answer (LLMate extension) is streamed only: a blocking request asking for one is a 400, not a silent drop. */
    @Test
    void aBlockingAudioRequestIsRefused() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "x");
        mvc(f).perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"hi\",\"modalities\":[\"text\",\"audio\"],"
                        + "\"audio\":{\"voice\":\"alloy\",\"format\":\"wav\"}}"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("stream"))
                .andExpect(jsonPath("$.error.code").value("unsupported_parameter"));
    }

    @Test
    void chatEquivalentFieldsAreForwardedAndTheOthersRefused() {
        var body = new java.util.LinkedHashMap<String, Object>();
        body.put("model", "a/m");
        body.put("input", "hi");
        body.put("parallel_tool_calls", false);
        body.put("service_tier", "flex");
        var chat = OpenAiResponsesController.toChatBody(body, List.of());
        org.assertj.core.api.Assertions.assertThat(chat).containsEntry("parallel_tool_calls", false)
                .containsEntry("service_tier", "flex");
        // accepted on the bridge and ignored: cache and storage hints, stream options (include_obfuscation included),
        // and the completion window of background_options
        var hints = new java.util.LinkedHashMap<String, Object>(body);
        hints.put("background_options", Map.of("completion_window", "2h"));
        hints.put("prompt_cache_options", Map.of("retention", "24h"));
        hints.put("storage_routing", Map.of("region", "eu"));
        hints.put("stream_options", Map.of("include_obfuscation", false));
        org.assertj.core.api.Assertions.assertThatCode(() -> OpenAiResponsesController.toChatBody(hints, List.of()))
                .doesNotThrowAnyException();
        for (var bad : List.of(Map.<String, Object>of("include", List.of("file_search_call.results")),
                Map.<String, Object>of("prompt", Map.of("id", "p")),
                Map.<String, Object>of("context_management", List.of(Map.of("type", "compaction", "compact_threshold", 1000))),
                Map.<String, Object>of("access_programs", Map.of("programs", List.of("p"))),
                Map.<String, Object>of("image", Map.of("input_fidelity", "high")),
                Map.<String, Object>of("personality", "friendly"))) {
            var b = new java.util.LinkedHashMap<String, Object>(body);
            b.putAll(bad);
            org.assertj.core.api.Assertions.assertThatThrownBy(() -> OpenAiResponsesController.toChatBody(b, List.of()))
                    .isInstanceOf(OpenAiController.OpenAiBadRequest.class);
        }
    }

    /** Six items of which the oldest five are too long for a window of 100 tokens (the check allows window x 2). */
    private static String longHistoryInput() {
        var sb = new StringBuilder("[");
        for (int i = 0; i < 5; i++) {
            sb.append("{\"role\":\"user\",\"content\":\"").append("a".repeat(400)).append("\"},");
        }
        return sb.append("{\"role\":\"user\",\"content\":\"hi\"}]").toString();
    }

    @Test
    void truncationAutoDropsTheOldestItemsUntilThePromptFits() throws Exception {
        var f = RouterTestSupportAccess.scriptedWith("a", "ok", p -> p.getRouting().getMaxInputTokens().put("a/m", 100));
        MockMvc m = mvc(f);
        String out = call(m, "{\"model\":\"a/m\",\"truncation\":\"auto\",\"input\":" + longHistoryInput() + "}");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.truncation")).isEqualTo("auto");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[0].content[0].text")).isEqualTo("ok");
        // the newest item is always sent; the older ones are dropped until the prompt fits
        assertThat(f.lastRequest().getMessages()).hasSizeLessThan(6);
        assertThat(f.lastRequest().getMessages().get(f.lastRequest().getMessages().size() - 1).getContent()).isEqualTo("hi");
    }

    @Test
    void truncationDisabledStillFailsWithContextLengthExceeded() throws Exception {
        var f = RouterTestSupportAccess.scriptedWith("a", "ok", p -> p.getRouting().getMaxInputTokens().put("a/m", 100));
        MockMvc m = mvc(f);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":" + longHistoryInput() + "}"))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isBadRequest())
                .andExpect(org.springframework.test.web.servlet.result.MockMvcResultMatchers.content()
                        .string(org.hamcrest.Matchers.containsString("context_length_exceeded")));
    }

    @Test
    void truncationAutoOnTheStreamingPathDropsTheOldestItemsUntilThePromptFits() throws Exception {
        var f = RouterTestSupportAccess.streamingWith("a", p -> p.getRouting().getMaxInputTokens().put("a/m", 100), "ok");
        var c = new OpenAiResponsesController(f.gateway());
        String json = "{\"model\":\"a/m\",\"stream\":true,\"truncation\":\"auto\",\"input\":" + longHistoryInput() + "}";
        var body = new com.fasterxml.jackson.databind.ObjectMapper().readValue(json, Map.class);
        // the stream plan refuses the full history; truncation auto drops the oldest items and then streams
        var resp = (org.springframework.http.ResponseEntity<?>) c.responses(body, Map.of()).block();
        @SuppressWarnings("unchecked")
        var events = ((reactor.core.publisher.Flux<org.springframework.http.codec.ServerSentEvent<String>>) resp.getBody()).collectList().block();
        assertThat(events.get(0).event()).isEqualTo("response.created");
        assertThat(events.stream().map(e -> e.event()).toList()).contains("response.completed");
        assertThat(f.lastRequest().getMessages()).hasSizeLessThan(6);
        assertThat(f.lastRequest().getMessages().get(f.lastRequest().getMessages().size() - 1).getContent()).isEqualTo("hi");
    }

    @Test
    void truncationAutoIsRefusedWithMcpOrFileSearch() throws Exception {
        MockMvc m = mvc(RouterTestSupportAccess.scripted("a", "ok"));
        m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"x\",\"truncation\":\"auto\","
                        + "\"tools\":[{\"type\":\"file_search\"}]}"))
                .andExpect(status().isBadRequest())
                .andExpect(org.springframework.test.web.servlet.result.MockMvcResultMatchers.content()
                        .string(org.hamcrest.Matchers.containsString("truncation 'auto' is not supported")));
    }

    @Test
    void harmlessIncludeValuesAreAcceptedAndUnknownOnesStillRefused() {
        var body = new java.util.LinkedHashMap<String, Object>();
        body.put("model", "a/m");
        body.put("input", "hi");
        for (String v : OpenAiResponsesController.HARMLESS_INCLUDE) {
            body.put("include", List.of(v));
            OpenAiResponsesController.toChatBody(body, List.of());
        }
        body.put("include", List.of("message.output_text.logprobs", "no.such.value"));
        org.assertj.core.api.Assertions.assertThatThrownBy(() -> OpenAiResponsesController.toChatBody(body, List.of()))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class);
    }

    @Test
    void webSearchToolBecomesWebSearchOptionsAndOtherBuiltInsStayRefused() {
        var body = new java.util.LinkedHashMap<String, Object>();
        body.put("model", "a/m");
        body.put("input", "news?");
        body.put("tools", List.of(Map.of("type", "web_search_preview", "search_context_size", "low",
                "user_location", Map.of("type", "approximate", "country", "FR"))));
        var chat = OpenAiResponsesController.toChatBody(body, List.of());
        org.assertj.core.api.Assertions.assertThat(chat).doesNotContainKey("tools")
                .containsEntry("web_search_options", Map.of("search_context_size", "low",
                        "user_location", Map.of("type", "approximate", "country", "FR")));
        body.put("tools", List.of(Map.of("type", "computer_use")));
        org.assertj.core.api.Assertions.assertThatThrownBy(() -> OpenAiResponsesController.toChatBody(body, List.of()))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class);
    }

    @Test
    void fileSearchIsEmulatedWithTheRagStore() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", OpenAiResponsesController.FILE_SEARCH_FN,
                "{\"queries\":[\"capital france\"]}", "Paris");
        var rag = new com.llmate.rag.LlmRagService(f.registry());
        rag.ingest("doc1", "Geo", "The capital of France is Paris.");
        var c = new OpenAiResponsesController(f.gateway());
        c.setRag(rag);
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
        String out = call(m, "{\"model\":\"a/m\",\"input\":\"capital?\",\"include\":[\"file_search_call.results\"],"
                + "\"tools\":[{\"type\":\"file_search\",\"vector_store_ids\":[\"vs_1\"]}]}");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[0].type")).isEqualTo("file_search_call");
        assertThat(com.jayway.jsonpath.JsonPath.read(out, "$.output[0].queries[0]").toString()).isEqualTo("capital france");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[0].results[0].file_id")).isEqualTo("doc1");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[1].content[0].text")).isEqualTo("Paris");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[1].content[0].annotations[0].type")).isEqualTo("file_citation");
        assertThat(f.lastRequest().getMessages()).extracting(x -> x.getContent()).anyMatch(t -> t != null && t.contains("Paris."));
    }

    private static com.llmate.websearch.WebSearchService stubSearch(List<String> seen) {
        var cfg = new com.llmate.config.LlmateProperties.WebSearchConfig();
        cfg.setBackend("tavily");
        cfg.setApiKey("k");
        return new com.llmate.websearch.WebSearchService(cfg, (method, url, headers, body) -> {
            seen.add(body);
            return "{\"results\":[{\"url\":\"https://news.example.com/a\",\"title\":\"News A\",\"content\":\"Paris is the capital.\"},"
                    + "{\"url\":\"https://other.org/b\",\"title\":\"B\",\"content\":\"more\"}]}";
        });
    }

    @Test
    void webSearchIsEmulatedWithTheSearchBackendWhenOneIsConfigured() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", OpenAiResponsesController.WEB_SEARCH_FN,
                "{\"query\":\"capital france\"}", "Paris");
        List<String> seen = new java.util.ArrayList<>();
        var c = new OpenAiResponsesController(f.gateway());
        c.setWebSearch(stubSearch(seen));
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
        String out = call(m, "{\"model\":\"a/m\",\"input\":\"capital?\",\"include\":[\"web_search_call.action.sources\"],"
                + "\"tools\":[{\"type\":\"web_search\",\"search_context_size\":\"low\","
                + "\"filters\":{\"allowed_domains\":[\"example.com\"]}}]}");
        assertThat(com.jayway.jsonpath.JsonPath.<List<String>>read(out, "$.output[*].type")).containsExactly("web_search_call", "message");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[0].action.query")).isEqualTo("capital france");
        assertThat(com.jayway.jsonpath.JsonPath.<List<String>>read(out, "$.output[0].action.sources[*].url"))
                .containsExactly("https://news.example.com/a");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[1].content[0].text")).isEqualTo("Paris");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[1].content[0].annotations[0].type")).isEqualTo("url_citation");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[1].content[0].annotations[0].title")).isEqualTo("News A");
        assertThat((Integer) com.jayway.jsonpath.JsonPath.read(out, "$.output[1].content[0].annotations[0].end_index")).isEqualTo(5);
        // the filter went to the backend (tavily include_domains), the context size capped the results at 3
        assertThat(seen.get(0)).contains("\"include_domains\":[\"example.com\"]").contains("\"max_results\":3");
        // the native option is not sent: the model got the results as a tool output
        assertThat(f.lastRequest().getMessages()).extracting(x -> x.getContent()).anyMatch(t -> t != null && t.contains("Paris is the capital."));
    }

    @Test
    void webSearchWithoutASearchCallAnswersFromTheFirstRound() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolCalls("a", List.of());
        var c = new OpenAiResponsesController(f.gateway());
        c.setWebSearch(stubSearch(new java.util.ArrayList<>()));
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
        String out = call(m, "{\"model\":\"a/m\",\"input\":\"hi\",\"tools\":[{\"type\":\"web_search\"}]}");
        assertThat(com.jayway.jsonpath.JsonPath.<List<String>>read(out, "$.output[*].type")).containsExactly("message");
    }

    @Test
    @SuppressWarnings("unchecked")
    void streamedWebSearchSendsTheSearchEventsBeforeTheAnswerDeltas() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenStreamedText("a", OpenAiResponsesController.WEB_SEARCH_FN,
                "{\"query\":\"capital france\"}", "Paris", "!");
        var c = new OpenAiResponsesController(f.gateway());
        c.setWebSearch(stubSearch(new java.util.ArrayList<>()));
        Map<String, Object> body = new com.fasterxml.jackson.databind.ObjectMapper().readValue(
                "{\"model\":\"a/m\",\"input\":\"capital?\",\"stream\":true,\"tools\":[{\"type\":\"web_search\"}]}",
                new com.fasterxml.jackson.core.type.TypeReference<Map<String, Object>>() { });
        org.springframework.http.ResponseEntity<Object> re = c.responses(body, Map.of()).block();
        List<org.springframework.http.codec.ServerSentEvent<String>> events =
                ((Flux<org.springframework.http.codec.ServerSentEvent<String>>) re.getBody()).collectList().block();
        List<String> names = events.stream().map(org.springframework.http.codec.ServerSentEvent::event).toList();
        int searched = names.indexOf("response.web_search_call.completed");
        assertThat(searched).isPositive();
        assertThat(names.indexOf("response.output_text.delta")).isGreaterThan(searched);
        assertThat(names.get(names.size() - 1)).isEqualTo("response.completed");
        String last = events.get(events.size() - 1).data();
        assertThat(com.jayway.jsonpath.JsonPath.<List<String>>read(last, "$.response.output[*].type"))
                .containsExactly("web_search_call", "message");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(last, "$.response.output[1].content[0].text")).isEqualTo("Paris!");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(last, "$.response.output[1].content[0].annotations[0].type"))
                .isEqualTo("url_citation");
        assertThat((Integer) com.jayway.jsonpath.JsonPath.read(last, "$.response.output[1].content[0].annotations[0].end_index"))
                .isEqualTo("Paris!".length());
    }

    @Test
    void backgroundFileSearchIsQueuedThenCompletedWithItsSearch() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenText("a", OpenAiResponsesController.FILE_SEARCH_FN,
                "{\"queries\":[\"capital france\"]}", "Paris");
        var rag = new com.llmate.rag.LlmRagService(f.registry());
        rag.ingest("doc1", "Geo", "The capital of France is Paris.");
        var c = new OpenAiResponsesController(f.gateway());
        c.setRag(rag);
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"capital?\",\"background\":true,"
                        + "\"tools\":[{\"type\":\"file_search\",\"vector_store_ids\":[\"vs_1\"]}]}"))
                .andReturn();
        String first = started.getRequest().isAsyncStarted()
                ? m.perform(asyncDispatch(started)).andReturn().getResponse().getContentAsString()
                : started.getResponse().getContentAsString();
        String id = com.jayway.jsonpath.JsonPath.read(first, "$.id");
        String last = "";
        for (int i = 0; i < 100; i++) {
            last = m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get("/v1/responses/" + id))
                    .andReturn().getResponse().getContentAsString();
            if ("completed".equals(com.jayway.jsonpath.JsonPath.read(last, "$.status"))) {
                break;
            }
            Thread.sleep(50);
        }
        assertThat((String) com.jayway.jsonpath.JsonPath.read(last, "$.status")).isEqualTo("completed");
        assertThat((Boolean) com.jayway.jsonpath.JsonPath.read(last, "$.background")).isTrue();
        List<String> types = com.jayway.jsonpath.JsonPath.read(last, "$.output[*].type");
        assertThat(types).containsExactly("file_search_call", "message");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(last, "$.output[1].content[0].text")).isEqualTo("Paris");
    }

    @Test
    @SuppressWarnings("unchecked")
    void streamedFileSearchSendsTheSearchEventsBeforeTheAnswerDeltas() throws Exception {
        var f = RouterTestSupportAccess.scriptedToolThenStreamedText("a", OpenAiResponsesController.FILE_SEARCH_FN,
                "{\"queries\":[\"capital france\"]}", "Paris", "!");
        var rag = new com.llmate.rag.LlmRagService(f.registry());
        rag.ingest("doc1", "Geo", "The capital of France is Paris.");
        var c = new OpenAiResponsesController(f.gateway());
        c.setRag(rag);
        Map<String, Object> body = new com.fasterxml.jackson.databind.ObjectMapper().readValue(
                "{\"model\":\"a/m\",\"input\":\"capital?\",\"stream\":true,"
                        + "\"tools\":[{\"type\":\"file_search\",\"vector_store_ids\":[\"vs_1\"]}]}",
                new com.fasterxml.jackson.core.type.TypeReference<Map<String, Object>>() { });
        org.springframework.http.ResponseEntity<Object> re = c.responses(body, Map.of()).block();
        List<org.springframework.http.codec.ServerSentEvent<String>> events =
                ((Flux<org.springframework.http.codec.ServerSentEvent<String>>) re.getBody()).collectList().block();
        List<String> names = events.stream().map(org.springframework.http.codec.ServerSentEvent::event).toList();
        int searched = names.indexOf("response.file_search_call.completed");
        assertThat(searched).isPositive();
        assertThat(names.indexOf("response.output_text.delta")).isGreaterThan(searched);
        assertThat(names.stream().filter("response.output_text.delta"::equals).count()).isEqualTo(2);
        assertThat(names.get(names.size() - 1)).isEqualTo("response.completed");
        String last = events.get(events.size() - 1).data();
        assertThat(com.jayway.jsonpath.JsonPath.<List<String>>read(last, "$.response.output[*].type"))
                .containsExactly("file_search_call", "message");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(last, "$.response.output[0].queries[0]")).isEqualTo("capital france");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(last, "$.response.output[1].content[0].text")).isEqualTo("Paris!");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(last, "$.response.output[1].content[0].annotations[0].type"))
                .isEqualTo("file_citation");
        assertThat((Integer) com.jayway.jsonpath.JsonPath.read(last, "$.response.output[1].content[0].annotations[0].index"))
                .isEqualTo("Paris!".length());
    }

    @Test
    void maxToolCallsCapsTheFileSearchCallsAndTheExtraOnesAreNotSearched() throws Exception {
        var calls = List.of(
                new LlmToolCall("c1", OpenAiResponsesController.FILE_SEARCH_FN, "{\"queries\":[\"q1\"]}"),
                new LlmToolCall("c2", OpenAiResponsesController.FILE_SEARCH_FN, "{\"queries\":[\"q2\"]}"),
                new LlmToolCall("c3", OpenAiResponsesController.FILE_SEARCH_FN, "{\"queries\":[\"q3\"]}"));
        var f = RouterTestSupportAccess.scriptedToolCalls("a", calls);
        var rag = new com.llmate.rag.LlmRagService(f.registry());
        rag.ingest("doc1", "Geo", "The capital of France is Paris.");
        var c = new OpenAiResponsesController(f.gateway());
        c.setRag(rag);
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
        String out = call(m, "{\"model\":\"a/m\",\"input\":\"capital?\",\"max_tool_calls\":2,"
                + "\"tools\":[{\"type\":\"file_search\",\"vector_store_ids\":[\"vs_1\"]}]}");
        // the first two calls are processed, the third is ignored: only q1 and q2 are searched
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[0].type")).isEqualTo("file_search_call");
        assertThat((List<String>) com.jayway.jsonpath.JsonPath.read(out, "$.output[0].queries")).containsExactly("q1", "q2");
        assertThat((Integer) com.jayway.jsonpath.JsonPath.read(out, "$.max_tool_calls")).isEqualTo(2);
    }

    @Test
    void maxToolCallsZeroSkipsTheFileSearch() throws Exception {
        var calls = List.of(new LlmToolCall("c1", OpenAiResponsesController.FILE_SEARCH_FN, "{\"queries\":[\"q1\"]}"));
        var f = RouterTestSupportAccess.scriptedToolCalls("a", calls);
        var rag = new com.llmate.rag.LlmRagService(f.registry());
        rag.ingest("doc1", "Geo", "The capital of France is Paris.");
        var c = new OpenAiResponsesController(f.gateway());
        c.setRag(rag);
        MockMvc m = MockMvcBuilders.standaloneSetup(c).setControllerAdvice(new OpenAiExceptionHandler()).build();
        String out = call(m, "{\"model\":\"a/m\",\"input\":\"capital?\",\"max_tool_calls\":0,"
                + "\"tools\":[{\"type\":\"file_search\",\"vector_store_ids\":[\"vs_1\"]}]}");
        // cap 0: no search runs, so the answer has no hits and no file_search results
        assertThat((String) com.jayway.jsonpath.JsonPath.read(out, "$.output[0].type")).isEqualTo("file_search_call");
        assertThat((List<?>) com.jayway.jsonpath.JsonPath.read(out, "$.output[0].queries")).isEmpty();
        assertThat(f.lastRequest().getMessages()).extracting(x -> x.getContent()).noneMatch(t -> t != null && t.contains("Paris."));
    }

    @Test
    void streamEmitsTypedEventsWithSequenceNumbers() {
        var call = new LlmToolCall("c1", "get_weather", "{\"a\":1}");
        var chunks = Flux.just(
                LlmStreamChunk.token("s", "a", "m", "he"),
                LlmStreamChunk.token("s", "a", "m", "llo"),
                new LlmStreamChunk("s", "a", "m", "", false, null, null, List.of(call)),
                LlmStreamChunk.done("s", "a", "m", LlmUsage.of(3, 2)));
        var events = OpenAiResponsesController.sse(chunks, Map.of("model", "m"), "m", "resp_1", (r, a) -> { }).collectList().block();
        List<String> types = events.stream().map(e -> e.event()).toList();
        assertThat(types).containsExactly("response.created", "response.in_progress", "response.output_item.added",
                "response.content_part.added", "response.output_text.delta", "response.output_text.delta",
                "response.output_text.done", "response.content_part.done", "response.output_item.done",
                "response.output_item.added", "response.function_call_arguments.delta",
                "response.function_call_arguments.done", "response.output_item.done", "response.completed");
        assertThat(events.get(4).data()).contains("\"delta\":\"he\"").contains("\"sequence_number\":4");
        assertThat(events.get(13).data()).contains("\"status\":\"completed\"").contains("\"output_index\":1".isEmpty() ? "" : "\"input_tokens\":3")
                .contains("\"text\":\"hello\"").contains("\"call_id\":\"c1\"");
    }

    @Test
    void customToolsAreBridgedAsContentFunctionsAndAnsweredAsCustomToolCalls() throws Exception {
        // request: LiteLLM convert_custom_tool_to_function_tool, history items replayed as tool calls
        Map<String, Object> body = Map.of("model", "m", "input", List.of(
                Map.of("role", "user", "content", "patch it"),
                Map.of("type", "custom_tool_call", "call_id", "c0", "name", "apply_patch", "input", "*** Begin"),
                Map.of("type", "custom_tool_call_output", "call_id", "c0", "output", "done")),
                "tools", List.of(Map.of("type", "custom", "name", "apply_patch", "description", "Patch files",
                        "format", Map.of("type", "grammar", "syntax", "lark", "definition", "start: /.+/"))),
                "tool_choice", Map.of("type", "custom", "name", "apply_patch"));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body, List.of());
        Map<?, ?> fn = (Map<?, ?>) ((Map<?, ?>) ((List<?>) chat.get("tools")).get(0)).get("function");
        assertThat(fn.get("name")).isEqualTo("apply_patch");
        assertThat(fn.get("description")).isEqualTo("Patch files\n\nFormat:\n```lark\nstart: /.+/\n```");
        assertThat(((Map<?, ?>) fn.get("parameters")).get("required")).isEqualTo(List.of("content"));
        assertThat(chat.get("tool_choice")).isEqualTo(Map.of("type", "function", "function", Map.of("name", "apply_patch")));
        List<?> msgs = (List<?>) chat.get("messages");
        Map<?, ?> replayed = (Map<?, ?>) ((List<?>) ((Map<?, ?>) msgs.get(1)).get("tool_calls")).get(0);
        assertThat(((Map<?, ?>) replayed.get("function")).get("arguments")).isEqualTo("{\"content\":\"*** Begin\"}");
        assertThat(((Map<?, ?>) msgs.get(2)).get("role")).isEqualTo("tool");

        // blocking answer: the call of a custom tool becomes a custom_tool_call with the content unwrapped
        var f = RouterTestSupportAccess.scriptedToolThenText("a", "apply_patch", "{\"content\":\"*** Begin Patch\"}", "unused");
        String out = call(mvc(f), "{\"model\":\"a/m\",\"input\":\"x\",\"tools\":[{\"type\":\"custom\",\"name\":\"apply_patch\"}]}");
        assertThat(out).contains("\"type\":\"custom_tool_call\"").contains("\"input\":\"*** Begin Patch\"")
                .contains("\"id\":\"ctc_").doesNotContain("\"arguments\"");

        // stream: custom_tool_call_input events
        var call = new LlmToolCall("c1", "apply_patch", "{\"content\":\"diff\"}");
        var chunks = Flux.just(new LlmStreamChunk("s", "a", "m", "", false, null, null, List.of(call)),
                LlmStreamChunk.done("s", "a", "m", LlmUsage.of(3, 2)));
        var events = OpenAiResponsesController.sse(chunks, Map.of("model", "m", "tools",
                List.of(Map.of("type", "custom", "name", "apply_patch"))), "m", "resp_1", (r, a) -> { }).collectList().block();
        assertThat(events.stream().map(e -> e.event()).toList()).containsSubsequence("response.output_item.added",
                "response.custom_tool_call_input.delta", "response.custom_tool_call_input.done", "response.output_item.done");
        assertThat(events.get(events.size() - 1).data()).contains("\"input\":\"diff\"");
    }

    @Test
    void shellToolsAreBridgedAsFunctionsAndAnsweredAsShellCalls() throws Exception {
        Map<String, Object> body = Map.of("model", "m", "input", List.of(
                Map.of("role", "user", "content", "list files"),
                Map.of("type", "shell_call", "call_id", "s0", "action", Map.of("commands", List.of("ls"))),
                Map.of("type", "shell_call_output", "call_id", "s0", "output", List.of(
                        Map.of("stdout", "a.txt", "stderr", "", "outcome", Map.of("type", "exit", "exit_code", 0)))),
                Map.of("type", "local_shell_call", "call_id", "l0", "action", Map.of("type", "exec", "command", List.of("pwd"))),
                Map.of("type", "local_shell_call_output", "id", "l0", "output", "/tmp")),
                "tools", List.of(Map.of("type", "shell", "environment", Map.of("type", "local")), Map.of("type", "local_shell")),
                "tool_choice", Map.of("type", "shell"));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body, List.of());
        List<?> tools = (List<?>) chat.get("tools");
        assertThat(((Map<?, ?>) ((Map<?, ?>) tools.get(0)).get("function")).get("name")).isEqualTo("shell");
        assertThat(((Map<?, ?>) ((Map<?, ?>) tools.get(1)).get("function")).get("name")).isEqualTo("local_shell");
        assertThat(chat.get("tool_choice")).isEqualTo(Map.of("type", "function", "function", Map.of("name", "shell")));
        List<?> msgs = (List<?>) chat.get("messages");
        Map<?, ?> replayed = (Map<?, ?>) ((List<?>) ((Map<?, ?>) msgs.get(1)).get("tool_calls")).get(0);
        assertThat(((Map<?, ?>) replayed.get("function")).get("name")).isEqualTo("shell");
        assertThat(((Map<?, ?>) replayed.get("function")).get("arguments")).isEqualTo("{\"commands\":[\"ls\"]}");
        assertThat(((Map<?, ?>) msgs.get(2)).get("content").toString()).contains("stdout:\na.txt").contains("exit code: 0");
        assertThat(((Map<?, ?>) msgs.get(2)).get("tool_call_id")).isEqualTo("s0");
        assertThat(((Map<?, ?>) msgs.get(4)).get("tool_call_id")).isEqualTo("l0");
        assertThat(((Map<?, ?>) msgs.get(4)).get("content")).isEqualTo("/tmp");

        var f = RouterTestSupportAccess.scriptedToolThenText("a", "shell", "{\"commands\":[\"ls -l\"],\"timeout_ms\":500}", "unused");
        String out = call(mvc(f), "{\"model\":\"a/m\",\"input\":\"x\",\"tools\":[{\"type\":\"shell\",\"environment\":{\"type\":\"local\"}}]}");
        assertThat(out).contains("\"type\":\"shell_call\"").contains("\"commands\":[\"ls -l\"]").contains("\"timeout_ms\":500")
                .contains("\"environment\":{\"type\":\"local\"}").contains("\"id\":\"sh_").doesNotContain("\"arguments\"");

        var call = new LlmToolCall("c1", "local_shell", "{\"command\":[\"ls\"]}");
        var chunks = Flux.just(new LlmStreamChunk("s", "a", "m", "", false, null, null, List.of(call)),
                LlmStreamChunk.done("s", "a", "m", LlmUsage.of(3, 2)));
        var events = OpenAiResponsesController.sse(chunks, Map.of("model", "m", "tools", List.of(Map.of("type", "local_shell"))),
                "m", "resp_1", (r, a) -> { }).collectList().block();
        assertThat(events.get(events.size() - 1).data()).contains("\"type\":\"local_shell_call\"").contains("\"command\":[\"ls\"]");
    }

    @Test
    void applyPatchToolIsBridgedAsFunctionAndAnsweredAsApplyPatchCall() throws Exception {
        Map<String, Object> op = Map.of("type", "update_file", "path", "a.txt", "diff", "@@\n-a\n+b");
        Map<String, Object> body = Map.of("model", "m", "input", List.of(
                Map.of("role", "user", "content", "patch"),
                Map.of("type", "apply_patch_call", "call_id", "p0", "status", "completed", "operation", op),
                Map.of("type", "apply_patch_call_output", "call_id", "p0", "status", "failed", "output", "no such file")),
                "tools", List.of(Map.of("type", "apply_patch")), "tool_choice", Map.of("type", "apply_patch"));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body, List.of());
        Map<?, ?> fn = (Map<?, ?>) ((Map<?, ?>) ((List<?>) chat.get("tools")).get(0)).get("function");
        assertThat(fn.get("name")).isEqualTo("apply_patch");
        assertThat(chat.get("tool_choice")).isEqualTo(Map.of("type", "function", "function", Map.of("name", "apply_patch")));
        List<?> msgs = (List<?>) chat.get("messages");
        Map<?, ?> replayed = (Map<?, ?>) ((List<?>) ((Map<?, ?>) msgs.get(1)).get("tool_calls")).get(0);
        assertThat(((Map<?, ?>) replayed.get("function")).get("arguments").toString()).contains("\"operation\"").contains("a.txt");
        assertThat(((Map<?, ?>) msgs.get(2)).get("content")).isEqualTo("status: failed\nno such file");

        var f = RouterTestSupportAccess.scriptedToolThenText("a", "apply_patch",
                "{\"operation\":{\"type\":\"delete_file\",\"path\":\"x.txt\"}}", "unused");
        String out = call(mvc(f), "{\"model\":\"a/m\",\"input\":\"x\",\"tools\":[{\"type\":\"apply_patch\"}]}");
        assertThat(out).contains("\"type\":\"apply_patch_call\"").contains("\"operation\":{\"type\":\"delete_file\",\"path\":\"x.txt\"}")
                .contains("\"id\":\"apc_").doesNotContain("custom_tool_call");
    }

    @Test
    void streamCutByLengthEndsWithResponseIncomplete() {
        var chunks = Flux.just(new LlmStreamChunk("s", "a", "m", "par", false, null, null, null),
                new LlmStreamChunk("s", "a", "m", "", true, LlmUsage.of(3, 2), null, null, "length"));
        var events = OpenAiResponsesController.sse(chunks, Map.of("model", "m", "max_output_tokens", 2), "m", "resp_1",
                (r, a) -> { }).collectList().block();
        var last = events.get(events.size() - 1);
        assertThat(last.event()).isEqualTo("response.incomplete");
        assertThat(last.data()).contains("\"status\":\"incomplete\"").contains("\"reason\":\"max_output_tokens\"");
        assertThat(events.stream().map(e -> e.event())).doesNotContain("response.completed");
    }

    @Test
    void refusalIsAContentPartWithRefusalEvents() {
        var msg = new com.llmate.model.LlmMessage(MessageRole.ASSISTANT, "", null, null, null);
        msg.setRefusal("I cannot help with that.");
        var resp = new com.llmate.model.LlmChatResponse("id", "a", "m", List.of(new com.llmate.model.LlmChoice(0, msg, "stop")),
                LlmUsage.of(1, 1), java.time.Instant.now());
        var output = OpenAiResponsesController.outputOf(resp, java.util.Set.of());
        @SuppressWarnings("unchecked")
        var content = (List<Map<String, Object>>) output.get(0).get("content");
        assertThat(content).containsExactly(Map.of("type", "refusal", "refusal", "I cannot help with that."));

        var events = new java.util.ArrayList<org.springframework.http.codec.ServerSentEvent<String>>();
        OpenAiResponsesController.itemEvents(events, new int[] {0}, output.get(0), 0);
        assertThat(events.stream().map(e -> e.event()).toList()).containsSubsequence("response.content_part.added",
                "response.refusal.delta", "response.refusal.done", "response.content_part.done");
    }

    @Test
    void computerToolIsBridgedAsFunctionWithScreenshotFollowUp() throws Exception {
        Map<String, Object> body = Map.of("model", "m", "input", List.of(
                Map.of("role", "user", "content", "open the menu"),
                Map.of("type", "computer_call", "call_id", "u0", "action", Map.of("type", "click", "x", 1, "y", 2, "button", "left")),
                Map.of("type", "computer_call_output", "call_id", "u0",
                        "output", Map.of("type", "computer_screenshot", "image_url", "data:image/png;base64,AAAA"))),
                "tools", List.of(Map.of("type", "computer_use_preview", "environment", "browser", "display_width", 1024, "display_height", 768)));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body, List.of());
        Map<?, ?> fn = (Map<?, ?>) ((Map<?, ?>) ((List<?>) chat.get("tools")).get(0)).get("function");
        assertThat(fn.get("name")).isEqualTo("computer_use_preview");
        List<?> msgs = (List<?>) chat.get("messages");
        Map<?, ?> replayed = (Map<?, ?>) ((List<?>) ((Map<?, ?>) msgs.get(1)).get("tool_calls")).get(0);
        assertThat(((Map<?, ?>) replayed.get("function")).get("arguments").toString()).contains("\"click\"");
        assertThat(((Map<?, ?>) msgs.get(2)).get("role")).isEqualTo("tool");
        assertThat(((Map<?, ?>) msgs.get(3)).get("role")).isEqualTo("user");
        assertThat(((Map<?, ?>) msgs.get(3)).get("content").toString()).contains("data:image/png;base64,AAAA");

        var f = RouterTestSupportAccess.scriptedToolThenText("a", "computer", "{\"action\":{\"type\":\"screenshot\"}}", "unused");
        String out = call(mvc(f), "{\"model\":\"a/m\",\"input\":\"x\",\"tools\":[{\"type\":\"computer\"}]}");
        assertThat(out).contains("\"type\":\"computer_call\"").contains("\"action\":{\"type\":\"screenshot\"}")
                .contains("\"pending_safety_checks\":[]").contains("\"id\":\"cu_");
    }

    @Test
    void signedReasoningAnswerIsReplayedAsThinkingBlockOnPreviousResponseId() throws Exception {
        // LLMate_work-g0c.2: the stored turn of a signed reasoning answer keeps its thinking block for the next turn
        var thinking = List.<Map<String, Object>>of(Map.of("type", "thinking", "thinking", "Add six and seven.",
                "signature", "sig-9"));
        var f = RouterTestSupportAccess.scriptedThinkingThenText("a", "13", thinking, "15");
        MockMvc m = mvc(f);
        String first = call(m, "{\"model\":\"a/m\",\"input\":\"6+7?\"}");
        String id = com.jayway.jsonpath.JsonPath.read(first, "$.id");
        assertThat(first).contains("\"type\":\"reasoning\"").contains("\"encrypted_content\":\"sig-9\"");

        call(m, "{\"model\":\"a/m\",\"previous_response_id\":\"" + id + "\",\"input\":\"and 2?\"}");
        var assistant = f.lastRequest().getMessages().stream()
                .filter(x -> x.getRole() == MessageRole.ASSISTANT).findFirst().orElseThrow();
        assertThat(assistant.getContent()).isEqualTo("13");
        assertThat(assistant.getThinkingBlocks()).containsExactlyElementsOf(thinking);
    }

    private String call(MockMvc m, String json) throws Exception {
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(json))
                .andExpect(request().asyncStarted()).andReturn();
        return m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
    }

    @Test
    void inputItemsAfterCursorStartsAfterTheItemAndIncludeIsAccepted() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "hello");
        MockMvc m = mvc(f);
        String first = call(m, "{\"model\":\"a/m\",\"input\":[{\"role\":\"user\",\"content\":\"a\"},"
                + "{\"role\":\"user\",\"content\":\"b\"},{\"role\":\"user\",\"content\":\"c\"}]}");
        String id = com.jayway.jsonpath.JsonPath.read(first, "$.id");
        String base = "/v1/responses/" + id + "/input_items";
        // ascending order: the ids of the three items in input order
        String asc = m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get(base + "?order=asc"))
                .andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
        String idA = com.jayway.jsonpath.JsonPath.read(asc, "$.data[0].id");
        String idB = com.jayway.jsonpath.JsonPath.read(asc, "$.data[1].id");
        // after=<first item> starts at the second; include is accepted (a value the store does not produce)
        m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get(base + "?order=asc&after=" + idA
                + "&include=message.input_image.image_url"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.data[0].id").value(idB))
                .andExpect(jsonPath("$.data[0].content[0].text").value("b"));
        // an unknown cursor is a 400
        m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get(base + "?after=msg_nope"))
                .andExpect(status().isBadRequest());
    }

    @Test
    void storedResponseChainsRetrievesListsInputAndDeletes() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "hello");
        MockMvc m = mvc(f);
        String first = call(m, "{\"model\":\"a/m\",\"instructions\":\"be brief\",\"input\":\"hi\"}");
        String id = com.jayway.jsonpath.JsonPath.read(first, "$.id");

        m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get("/v1/responses/" + id))
                .andExpect(status().isOk()).andExpect(jsonPath("$.id").value(id))
                .andExpect(jsonPath("$.output[0].content[0].text").value("hello"));
        m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get("/v1/responses/" + id + "/input_items"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.object").value("list"))
                .andExpect(jsonPath("$.data[0].content[0].text").value("hi")).andExpect(jsonPath("$.has_more").value(false));

        // second turn: history = user "hi" + assistant "hello", new instructions replace the old ones
        call(m, "{\"model\":\"a/m\",\"instructions\":\"be long\",\"previous_response_id\":\"" + id + "\",\"input\":\"again\"}");
        var msgs = f.lastRequest().getMessages();
        assertThat(msgs).extracting(x -> x.getContent()).containsExactly("be long", "hi", "hello", "again");

        // store=false is not kept
        String ephemeral = call(m, "{\"model\":\"a/m\",\"input\":\"x\",\"store\":false}");
        String eid = com.jayway.jsonpath.JsonPath.read(ephemeral, "$.id");
        m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get("/v1/responses/" + eid))
                .andExpect(status().isNotFound());

        m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete("/v1/responses/" + id))
                .andExpect(status().isOk()).andExpect(jsonPath("$.deleted").value(true));
        m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get("/v1/responses/" + id))
                .andExpect(status().isNotFound());
        m.perform(post("/v1/responses/" + eid + "/cancel")).andExpect(status().isNotFound());
    }

    @Test
    void inputTokensEstimatesThePrompt() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "x");
        mvc(f).perform(post("/v1/responses/input_tokens").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"hello there\"}"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.object").value("response.input_tokens"))
                .andExpect(jsonPath("$.input_tokens").isNumber());
    }

    @Test
    void backgroundResponseIsQueuedThenPolledAndCancelRefusedOnForeground() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "bg answer");
        MockMvc m = mvc(f);
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"hi\",\"background\":true}"))
                .andExpect(request().asyncStarted()).andReturn();
        String first = m.perform(asyncDispatch(started)).andReturn().getResponse().getContentAsString();
        assertThat((String) com.jayway.jsonpath.JsonPath.read(first, "$.status")).isIn("queued", "completed");
        String id = com.jayway.jsonpath.JsonPath.read(first, "$.id");
        String last = "";
        for (int i = 0; i < 100; i++) {
            last = m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get("/v1/responses/" + id))
                    .andReturn().getResponse().getContentAsString();
            if ("completed".equals(com.jayway.jsonpath.JsonPath.read(last, "$.status"))) {
                break;
            }
            Thread.sleep(50);
        }
        assertThat((String) com.jayway.jsonpath.JsonPath.read(last, "$.status")).isEqualTo("completed");
        assertThat((String) com.jayway.jsonpath.JsonPath.read(last, "$.output[0].content[0].text")).isEqualTo("bg answer");
        assertThat((Boolean) com.jayway.jsonpath.JsonPath.read(last, "$.background")).isTrue();
        // cancel on a finished background response returns it unchanged
        m.perform(post("/v1/responses/" + id + "/cancel")).andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("completed"));
        // background + store=false is refused
        m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"hi\",\"background\":true,\"store\":false}"))
                .andExpect(status().isBadRequest());
    }

    @Test
    void backgroundWithStreamSendsQueuedThenTheStoredEvents() throws Exception {
        var f = RouterTestSupportAccess.scriptedStream("a", () -> reactor.core.publisher.Flux.just(
                com.llmate.model.LlmStreamChunk.token("s", "a", "m", "bg answer"),
                com.llmate.model.LlmStreamChunk.done("s", "a", "m", com.llmate.model.LlmUsage.of(1, 1))));
        var store = new ResponseStore(new com.llmate.store.InMemorySharedStore());
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway(), store, new ConversationStore()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"hi\",\"background\":true,\"stream\":true}"))
                .andExpect(request().asyncStarted()).andReturn();
        var first = m.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn();
        // the Mono's entity carries the event stream, a second async phase
        String body = first.getRequest().isAsyncStarted()
                ? m.perform(asyncDispatch(first)).andReturn().getResponse().getContentAsString()
                : first.getResponse().getContentAsString();
        assertThat(body).startsWith("event:response.queued");
        assertThat(body).contains("event:response.created").contains("event:response.output_text.delta")
                .contains("event:response.completed").contains("bg answer");
        assertThat(body.indexOf("response.queued")).isLessThan(body.indexOf("response.created"));
    }

    @Test
    @SuppressWarnings("unchecked")
    void backgroundStreamStoresItsEventsWhileTheRunIsStillGoing() throws Exception {
        var sink = reactor.core.publisher.Sinks.many().unicast().<com.llmate.model.LlmStreamChunk>onBackpressureBuffer();
        var f = RouterTestSupportAccess.scriptedStream("a", () -> sink.asFlux());
        var store = new ResponseStore(new com.llmate.store.InMemorySharedStore());
        var controller = new OpenAiResponsesController(f.gateway(), store, new ConversationStore());
        var entity = controller.responses(new java.util.LinkedHashMap<>(java.util.Map.of("model", "a/m", "input", "hi",
                "background", true, "stream", true)), java.util.Map.of()).block();
        var queued = ((reactor.core.publisher.Flux<org.springframework.http.codec.ServerSentEvent<String>>) entity.getBody()).blockFirst();
        assertThat((Integer) com.jayway.jsonpath.JsonPath.read(queued.data(), "$.sequence_number")).isEqualTo(0);
        String id = com.jayway.jsonpath.JsonPath.read(queued.data(), "$.response.id");

        sink.tryEmitNext(com.llmate.model.LlmStreamChunk.token("s", "a", "m", "Hel"));
        List<ResponseStore.Event> events = List.of();
        for (int i = 0; i < 100 && events.stream().noneMatch(e -> e.event().equals("response.output_text.delta")); i++) {
            Thread.sleep(50);
            events = store.events(id);
        }
        // the delta is stored while the run is not over: the response is still queued
        assertThat(events.stream().map(ResponseStore.Event::event)).contains("response.created", "response.output_text.delta")
                .doesNotContain("response.completed");
        assertThat(store.load(id).orElseThrow().response().get("status")).isEqualTo("queued");
        assertThat((Integer) com.jayway.jsonpath.JsonPath.read(events.get(0).data(), "$.sequence_number")).isEqualTo(1);

        sink.tryEmitNext(com.llmate.model.LlmStreamChunk.token("s", "a", "m", "lo"));
        sink.tryEmitNext(com.llmate.model.LlmStreamChunk.done("s", "a", "m", com.llmate.model.LlmUsage.of(1, 1)));
        sink.tryEmitComplete();
        for (int i = 0; i < 100 && !"completed".equals(store.load(id).orElseThrow().response().get("status")); i++) {
            Thread.sleep(50);
        }
        var entry = store.load(id).orElseThrow().response();
        assertThat(entry.get("status")).isEqualTo("completed");
        assertThat(entry.get("background")).isEqualTo(true);
        events = store.events(id);
        assertThat(events.get(events.size() - 1).event()).isEqualTo("response.completed");
        for (int i = 0; i < events.size(); i++) {
            assertThat((Integer) com.jayway.jsonpath.JsonPath.read(events.get(i).data(), "$.sequence_number")).isEqualTo(i + 1);
        }
        assertThat((String) com.jayway.jsonpath.JsonPath.read(events.get(events.size() - 1).data(), "$.response.output[0].content[0].text"))
                .isEqualTo("Hello");
    }

    @Test
    @SuppressWarnings("unchecked")
    void backgroundStreamThatFailsEndsFailedWithItsLastEventStored() throws Exception {
        var f = RouterTestSupportAccess.scriptedStream("a", () -> reactor.core.publisher.Flux.error(new IllegalStateException("boom")));
        var store = new ResponseStore(new com.llmate.store.InMemorySharedStore());
        var controller = new OpenAiResponsesController(f.gateway(), store, new ConversationStore());
        var entity = controller.responses(new java.util.LinkedHashMap<>(java.util.Map.of("model", "a/m", "input", "hi",
                "background", true, "stream", true)), java.util.Map.of()).block();
        var queued = ((reactor.core.publisher.Flux<org.springframework.http.codec.ServerSentEvent<String>>) entity.getBody()).blockFirst();
        String id = com.jayway.jsonpath.JsonPath.read(queued.data(), "$.response.id");
        for (int i = 0; i < 100 && "queued".equals(store.load(id).orElseThrow().response().get("status")); i++) {
            Thread.sleep(50);
        }
        assertThat(store.load(id).orElseThrow().response().get("status")).isEqualTo("failed");
        var events = store.events(id);
        assertThat(events.get(events.size() - 1).event()).isEqualTo("response.failed");
    }

    @Test
    void backgroundResponseEventsAreStoredInOrder() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "bg answer");
        var store = new ResponseStore(new com.llmate.store.InMemorySharedStore());
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway(), store, new ConversationStore()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"hi\",\"background\":true}"))
                .andExpect(request().asyncStarted()).andReturn();
        String first = m.perform(asyncDispatch(started)).andReturn().getResponse().getContentAsString();
        String id = com.jayway.jsonpath.JsonPath.read(first, "$.id");
        List<ResponseStore.Event> events = List.of();
        for (int i = 0; i < 100 && events.isEmpty(); i++) {
            events = store.events(id);
            Thread.sleep(50);
        }
        assertThat(events).isNotEmpty();
        assertThat(events.get(0).event()).isEqualTo("response.created");
        assertThat(events.get(1).event()).isEqualTo("response.in_progress");
        assertThat(events.get(events.size() - 1).event()).isEqualTo("response.completed");
        assertThat(events.stream().map(ResponseStore.Event::event)).contains("response.output_text.delta");
        // sequence numbers run 0..n-1 in the order the events were stored
        for (int i = 0; i < events.size(); i++) {
            Integer seq = com.jayway.jsonpath.JsonPath.read(events.get(i).data(), "$.sequence_number");
            assertThat(seq).isEqualTo(i);
        }
    }

    @Test
    void resumeStreamReplaysEventsAfterStartingAfterAndEndsWithCompleted() throws Exception {
        var f = RouterTestSupportAccess.scripted("a", "bg answer");
        var store = new ResponseStore(new com.llmate.store.InMemorySharedStore());
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(f.gateway(), store, new ConversationStore()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"input\":\"hi\",\"background\":true}"))
                .andExpect(request().asyncStarted()).andReturn();
        String id = com.jayway.jsonpath.JsonPath.read(m.perform(asyncDispatch(started)).andReturn().getResponse().getContentAsString(), "$.id");
        for (int i = 0; i < 100 && store.events(id).isEmpty(); i++) {
            Thread.sleep(50);
        }
        int total = store.events(id).size();
        var resumed = m.perform(org.springframework.test.web.servlet.request.MockMvcRequestBuilders
                .get("/v1/responses/" + id).param("stream", "true").param("starting_after", "3"))
                .andExpect(request().asyncStarted()).andReturn();
        String sse = m.perform(asyncDispatch(resumed)).andReturn().getResponse().getContentAsString();
        java.util.regex.Matcher seqs = java.util.regex.Pattern.compile("\"sequence_number\":(\\d+)").matcher(sse);
        List<Integer> got = new java.util.ArrayList<>();
        while (seqs.find()) {
            got.add(Integer.parseInt(seqs.group(1)));
        }
        assertThat(got).hasSize(total - 4);
        for (int i = 0; i < got.size(); i++) {
            assertThat(got.get(i)).isEqualTo(4 + i);
        }
        assertThat(sse).contains("event:response.completed");
        assertThat(sse).doesNotContain("event:response.created");
    }
}
