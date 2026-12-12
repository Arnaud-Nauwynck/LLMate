package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.openai.ConversationStore;
import com.llmate.openai.OpenAiCompletionsController;
import com.llmate.openai.OpenAiConversationsController;
import com.llmate.openai.OpenAiController;
import com.llmate.openai.OpenAiResponsesController;
import com.llmate.openai.ResponseStore;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.openai.OpenApiExamples;
import com.llmate.routing.RouterTestSupport.Rig;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.test.web.servlet.ResultActions;
import org.springframework.test.web.servlet.RequestBuilder;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/**
 * LLMate_work-kdk.3: one row per documented /v1 operation of the in-flight parity work.
 *
 * <p>A row either replays the operation's first documented request against the endpoint, or is skipped with the
 * bead that will replay it. A replay checks the 200 response against the documented response schema: every
 * required top-level key is present with the documented JSON type. The skips show up in the surefire report with
 * their bead id.
 */
class OpenAiSpecConformanceTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    /** One operation. {@code replayBead} is null when the row is replayed here, else the bead that covers it. */
    record Row(String operationId, String replayBead) {
        boolean replayed() {
            return replayBead == null;
        }

        @Override
        public String toString() {
            return operationId;
        }
    }

    static Stream<Row> operations() {
        return Stream.of(
                new Row("createChatCompletion", null),
                new Row("createEmbedding", null),
                new Row("createModeration", null),
                new Row("createImage", null),
                new Row("listModels", null),
                new Row("retrieveModel", null),
                new Row("createCompletion", null),
                new Row("createSpeech", null),
                new Row("createTranscription", null),
                new Row("createTranslation", null),
                new Row("createResponse", null),
                new Row("getResponse", null),
                new Row("deleteResponse", null),
                new Row("listInputItems", null),
                new Row("createConversation", null),
                new Row("createConversationItems", null),
                new Row("listConversationItems", null),
                new Row("getConversationItem", null),
                new Row("deleteConversationItem", null));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("operations")
    void documentedRequestGetsTheDocumentedResponse(Row row) throws Exception {
        assumeTrue(OpenApiExamples.available(), "openai-spec not copied into src/test/resources");
        assumeTrue(row.replayed(), "not replayed yet, tracked by " + row.replayBead());
        if (row.operationId().equals("createSpeech")) {
            assertAudioAnswer(replaySpeech(), row.operationId());
            return;
        }
        JsonNode actual = replay(row.operationId());
        assertConforms(row.operationId(), actual);
    }

    /** Speech answers with the audio bytes, not JSON: the documented example is checked by status, type and length. */
    private static void assertAudioAnswer(MvcResult result, String operationId) throws Exception {
        assertThat(result.getResponse().getStatus())
                .as("%s answered with status %s", operationId, result.getResponse().getStatus()).isEqualTo(200);
        assertThat(result.getResponse().getContentType()).as("%s content type", operationId).startsWith("audio/");
        assertThat(result.getResponse().getContentAsByteArray()).as("%s audio bytes", operationId).isNotEmpty();
    }

    /** Sends the first documented example of the operation to the endpoint and returns the 200 body. */
    private static JsonNode replay(String operationId) throws Exception {
        return switch (operationId) {
            case "createChatCompletion" -> {
                var f = RouterTestSupportAccess.scripted("a", "hello");
                MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiController(f.gateway(), f.props()))
                        .setControllerAdvice(new OpenAiExceptionHandler()).build();
                yield body(async(m, postExample(operationId)), operationId);
            }
            case "createCompletion" -> {
                var f = RouterTestSupportAccess.scripted("a", "hello");
                MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiCompletionsController(f.gateway()))
                        .setControllerAdvice(new OpenAiExceptionHandler()).build();
                yield body(async(m, postExample(operationId)), operationId);
            }
            case "createTranscription" -> {
                var stt = new OpenAiTranscriptionEndpointTest.Stt();
                yield body(OpenAiTranscriptionEndpointTest.mvc(stt).perform(multipartExample(operationId)), operationId);
            }
            case "createTranslation" -> {
                var stt = new OpenAiTranslationEndpointTest.Stt();
                yield body(OpenAiTranslationEndpointTest.mvc(stt).perform(multipartExample(operationId)), operationId);
            }
            case "createResponse" -> body(async(responsesMvc(), postExample(operationId)), operationId);
            case "getResponse" -> {
                MockMvc m = responsesMvc();
                yield body(m.perform(get("/v1/responses/" + createdResponseId(m))), operationId);
            }
            case "deleteResponse" -> {
                MockMvc m = responsesMvc();
                yield body(m.perform(delete("/v1/responses/" + createdResponseId(m))), operationId);
            }
            case "listInputItems" -> {
                MockMvc m = responsesMvc();
                yield body(m.perform(get("/v1/responses/" + createdResponseId(m) + "/input_items")), operationId);
            }
            case "createConversation" -> body(responsesMvc().perform(conversationExample()), operationId);
            case "createConversationItems" -> {
                MockMvc m = responsesMvc();
                yield body(m.perform(post("/v1/conversations/" + createdConversationId(m) + "/items")
                        .contentType(MediaType.APPLICATION_JSON).content(exampleJson(operationId))), operationId);
            }
            case "listConversationItems" -> {
                MockMvc m = responsesMvc();
                yield body(m.perform(get("/v1/conversations/" + createdConversationId(m) + "/items").param("limit", "10")),
                        operationId);
            }
            case "getConversationItem" -> {
                MockMvc m = responsesMvc();
                String conv = createdConversationId(m);
                yield body(m.perform(get("/v1/conversations/" + conv + "/items/" + firstItemId(m, conv))), operationId);
            }
            case "deleteConversationItem" -> {
                MockMvc m = responsesMvc();
                String conv = createdConversationId(m);
                yield body(m.perform(delete("/v1/conversations/" + conv + "/items/" + firstItemId(m, conv))), operationId);
            }
            case "createEmbedding", "createModeration", "createImage" ->
                    body(embeddingMvc().perform(postExample(operationId)), operationId);
            case "listModels" -> {
                var f = RouterTestSupportAccess.scriptedGroup("a", "hello", "grp");
                yield body(modelsMvc(f).perform(get("/v1/models")), operationId);
            }
            case "retrieveModel" -> {
                var f = RouterTestSupportAccess.scriptedGroup("a", "hello", "grp");
                MockMvc m = modelsMvc(f);
                JsonNode list = body(m.perform(get("/v1/models")), "listModels");
                assertThat(list.path("data").isEmpty()).as("listModels gave no model to retrieve").isFalse();
                String id = list.path("data").get(0).path("id").asText();
                yield body(m.perform(get("/v1/models/" + id)), operationId);
            }
            default -> throw new IllegalArgumentException("no replay for " + operationId);
        };
    }

    /** A POST of the documented request body, with the model routed to the fake provider {@code a}. */
    private static RequestBuilder postExample(String operationId) throws Exception {
        Map<String, Object> req = new LinkedHashMap<>(OpenApiExamples.request(operationId));
        if (req.get("model") instanceof String model) {
            req.put("model", "a/" + model);
        }
        String path = switch (operationId) {
            case "createChatCompletion" -> "/v1/chat/completions";
            case "createEmbedding" -> "/v1/embeddings";
            case "createModeration" -> "/v1/moderations";
            case "createImage" -> "/v1/images/generations";
            case "createCompletion" -> "/v1/completions";
            case "createSpeech" -> "/v1/audio/speech";
            case "createResponse" -> "/v1/responses";
            default -> throw new IllegalArgumentException("no path for " + operationId);
        };
        return post(path).contentType(MediaType.APPLICATION_JSON).content(JSON.writeValueAsString(req));
    }

    /** Responses and conversations sharing one conversation store, as the endpoints do (the conversation parameter). */
    private static MockMvc responsesMvc() {
        var f = RouterTestSupportAccess.scripted("a", "hello");
        var conversations = new ConversationStore();
        return MockMvcBuilders.standaloneSetup(
                        new OpenAiResponsesController(f.gateway(), new ResponseStore(), conversations),
                        new OpenAiConversationsController(conversations))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    /** Creates a response from the documented createResponse example; its id is what get / delete / list chain on. */
    private static String createdResponseId(MockMvc m) throws Exception {
        return body(async(m, postExample("createResponse")), "createResponse").path("id").asText();
    }

    /** Creates a conversation from the documented createConversation example (it holds the example's one item). */
    private static String createdConversationId(MockMvc m) throws Exception {
        return body(m.perform(conversationExample()), "createConversation").path("id").asText();
    }

    /** The id of the first item listed in a conversation. */
    private static String firstItemId(MockMvc m, String conversationId) throws Exception {
        JsonNode list = body(m.perform(get("/v1/conversations/" + conversationId + "/items")), "listConversationItems");
        assertThat(list.path("data").isEmpty()).as("the conversation lists no item").isFalse();
        return list.path("data").get(0).path("id").asText();
    }

    /** A POST of the documented createConversation body. */
    private static RequestBuilder conversationExample() throws Exception {
        return post("/v1/conversations").contentType(MediaType.APPLICATION_JSON).content(exampleJson("createConversation"));
    }

    /** The documented request body of an operation, as JSON text. */
    private static String exampleJson(String operationId) throws Exception {
        return JSON.writeValueAsString(OpenApiExamples.request(operationId));
    }

    /**
     * A multipart POST of the documented {@code -F} fields: the {@code @path} upload becomes a small audio file, and the
     * model is routed to the fake provider {@code a}.
     */
    private static RequestBuilder multipartExample(String operationId) {
        String path = operationId.equals("createTranscription") ? "/v1/audio/transcriptions" : "/v1/audio/translations";
        var req = multipart(path);
        for (OpenApiExamples.FormField f : OpenApiExamples.formFields(operationId)) {
            if (f.file()) {
                String name = f.value().substring(f.value().lastIndexOf('/') + 1);
                req.file(new MockMultipartFile(f.name(), name, "audio/mpeg", new byte[] {1, 2, 3}));
            } else {
                req.param(f.name(), f.name().equals("model") ? "a/" + f.value() : f.value());
            }
        }
        return req;
    }

    /** Speech through the endpoint with a fake TTS provider {@code a}; the documented request body, as JSON. */
    private static MvcResult replaySpeech() throws Exception {
        var tts = new OpenAiSpeechEndpointTest.Tts();
        Rig r = new Rig().build();
        r.registry = new com.llmate.provider.ProviderRegistry(List.of(tts));
        r.router = new LlmRouter(r.registry, r.props);
        r.gateway = new com.llmate.gateway.LlmGateway(r.router, r.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), r.props, new RetryPolicy(r.props), RoutingMetrics.none(),
                r.sleeps::add, () -> 0.0);
        MockMvc m = MockMvcBuilders.standaloneSetup(new OpenAiController(r.gateway, r.props))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        return m.perform(postExample("createSpeech")).andReturn();
    }

    /** The chat controller answers asynchronously: dispatch the async result before reading the body. */
    private static ResultActions async(MockMvc m, RequestBuilder rb) throws Exception {
        MvcResult started = m.perform(rb).andExpect(request().asyncStarted()).andReturn();
        return m.perform(asyncDispatch(started));
    }

    private static MockMvc modelsMvc(RouterTestSupportAccess.Fixture f) {
        return MockMvcBuilders.standaloneSetup(new OpenAiController(f.gateway(), f.props()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    /** Rig with the embeddings / moderation / image adapter, as in {@link OpenAiEmbeddingsEndpointTest}. */
    private static MockMvc embeddingMvc() {
        Rig r = new Rig().build();
        r.registry = new com.llmate.provider.ProviderRegistry(List.of(new OpenAiEmbeddingsEndpointTest.EmbAdapter()));
        r.router = new LlmRouter(r.registry, r.props);
        r.gateway = new com.llmate.gateway.LlmGateway(r.router, r.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), r.props, new RetryPolicy(r.props), RoutingMetrics.none(),
                r.sleeps::add, () -> 0.0);
        return MockMvcBuilders.standaloneSetup(new OpenAiController(r.gateway, r.props))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static JsonNode body(ResultActions actions, String operationId) throws Exception {
        MvcResult result = actions.andReturn();
        String content = result.getResponse().getContentAsString();
        assertThat(result.getResponse().getStatus())
                .as("%s answered with status %s: %s", operationId, result.getResponse().getStatus(), content)
                .isEqualTo(200);
        return JSON.readTree(content);
    }

    /** Checks the response against each documented alternative (oneOf); one matching alternative is enough. */
    static void assertConforms(String operationId, JsonNode actual) {
        List<String> problems = new ArrayList<>();
        for (JsonNode schema : OpenApiExamples.responseSchemas(operationId)) {
            List<String> own = problemsAgainst(schema, actual);
            if (own.isEmpty()) {
                return;
            }
            problems.addAll(own);
        }
        fail(operationId + " does not match the documented response: " + problems);
    }

    static List<String> problemsAgainst(JsonNode schema, JsonNode actual) {
        List<String> out = new ArrayList<>();
        for (JsonNode key : schema.path("required")) {
            String name = key.asText();
            JsonNode value = actual.get(name);
            if (value == null) {
                out.add("missing " + name);
                continue;
            }
            JsonNode prop = OpenApiExamples.resolve(schema.path("properties").path(name));
            if (value.isNull() && prop.path("nullable").asBoolean(false)) {
                continue;
            }
            String type = prop.path("type").asText("");
            if (!typeMatches(type, value)) {
                out.add(name + " is not " + type);
            }
        }
        return out;
    }

    /** Untyped schemas (and types given as a list) are not checked here. */
    static boolean typeMatches(String type, JsonNode value) {
        return switch (type) {
            case "string" -> value.isTextual();
            case "integer" -> value.isIntegralNumber();
            case "number" -> value.isNumber();
            case "boolean" -> value.isBoolean();
            case "array" -> value.isArray();
            case "object" -> value.isObject();
            default -> true;
        };
    }

    /** The checker itself, on a hand-made schema: a missing key and a wrong type are both reported. */
    @Test
    void theCheckerReportsMissingKeysAndWrongTypes() throws Exception {
        JsonNode schema = JSON.readTree("{\"required\":[\"object\",\"data\",\"total\"],"
                + "\"properties\":{\"object\":{\"type\":\"string\"},\"data\":{\"type\":\"array\"},"
                + "\"total\":{\"type\":\"integer\"}}}");
        JsonNode good = JSON.readTree("{\"object\":\"list\",\"data\":[],\"total\":3}");
        JsonNode bad = JSON.readTree("{\"object\":7,\"data\":{}}");
        assertThat(problemsAgainst(schema, good)).isEmpty();
        assertThat(problemsAgainst(schema, bad)).containsExactlyInAnyOrder(
                "object is not string", "data is not array", "missing total");
    }
}
