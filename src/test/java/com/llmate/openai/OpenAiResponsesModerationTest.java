package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.config.LlmateProperties;
import com.llmate.gateway.LlmGateway;
import com.llmate.memory.LlmChatMemoryService;
import com.llmate.model.LlmCapability;
import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmChatResponse;
import com.llmate.model.LlmChoice;
import com.llmate.model.LlmMessage;
import com.llmate.model.LlmModerationRequest;
import com.llmate.model.LlmModerationResponse;
import com.llmate.model.LlmStreamChunk;
import com.llmate.model.LlmUsage;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.provider.ProviderRegistry;
import com.llmate.routing.LlmRouter;
import com.llmate.routing.RetryPolicy;
import com.llmate.routing.RoutingMetrics;
import java.time.Instant;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import reactor.core.publisher.Flux;

/** Responses {@code moderation} (LLMate_work-yve): input and output sides, block mode, and the refused combinations. */
class OpenAiResponsesModerationTest {

    /** The moderation requests the fake adapter received, in order. */
    static final List<LlmModerationRequest> SEEN = new java.util.concurrent.CopyOnWriteArrayList<>();

    /** Answers "fine" to chat; flags any moderated text, or image URL, that contains "bad". */
    static final class ChatAndModeration implements LlmProviderAdapter {
        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.CHAT, LlmCapability.MODERATION); }
        @Override public LlmChatResponse chat(LlmChatRequest r) {
            return new LlmChatResponse("id", "a", "m", List.of(new LlmChoice(0, LlmMessage.assistant("fine"), "stop")),
                    LlmUsage.of(1, 1), Instant.now());
        }
        @Override public Flux<LlmStreamChunk> chatStream(LlmChatRequest r) { throw new UnsupportedOperationException(); }
        @Override public LlmModerationResponse moderate(LlmModerationRequest r) {
            SEEN.add(r);
            boolean flagged = (r.getInput() != null && r.getInput().contains("bad"))
                    || (r.getInputParts() != null && r.getInputParts().toString().contains("bad"));
            return new LlmModerationResponse("a", r.getModel(), flagged, java.util.Map.of("violence", flagged),
                    java.util.Map.of("violence", flagged ? 0.9 : 0.01), null);
        }
    }

    private static MockMvc mvc() {
        var props = new LlmateProperties();
        var registry = new ProviderRegistry(List.of(new ChatAndModeration()));
        var router = new LlmRouter(registry, props);
        var gateway = new LlmGateway(router, registry, List.of(), new LlmChatMemoryService(), props,
                new RetryPolicy(props), RoutingMetrics.none(), d -> { }, () -> 0.0);
        return MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(gateway))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static String body(String text, String policy) {
        return "{\"model\":\"a/m\",\"moderation\":{\"model\":\"a/omni-moderation-latest\"" + policy + "},\"input\":["
                + "{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"" + text + "\"}]}]}";
    }

    @Test
    void scoreModeReportsBothSidesAndAnswers() throws Exception {
        MockMvc m = mvc();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content(body("hello", ""))).andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].content[0].text").value("fine"))
                .andExpect(jsonPath("$.moderation.input.type").value("moderation_result"))
                .andExpect(jsonPath("$.moderation.input.flagged").value(false))
                .andExpect(jsonPath("$.moderation.input.categories.violence").value(false))
                .andExpect(jsonPath("$.moderation.output.type").value("moderation_result"))
                .andExpect(jsonPath("$.moderation.output.flagged").value(false));
    }

    @Test
    void blockModeRefusesAFlaggedInputWithoutAnswering() throws Exception {
        MockMvc m = mvc();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content(body("a bad thing", ",\"policy\":{\"input\":{\"mode\":\"block\"}}")))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.code").value("moderation_blocked"))
                .andExpect(jsonPath("$.error.param").value("moderation"));
    }

    @Test
    void scoreModeKeepsAFlaggedInputAndReportsIt() throws Exception {
        MockMvc m = mvc();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content(body("a bad thing", ""))).andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk())
                .andExpect(jsonPath("$.moderation.input.flagged").value(true));
    }

    @Test
    void streamedRequestWithModerationIsRefused() throws Exception {
        mvc().perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content(body("hello", "").replace("\"model\":\"a/m\"", "\"model\":\"a/m\",\"stream\":true")))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.code").value("unsupported_parameter"))
                .andExpect(jsonPath("$.error.param").value("moderation"));
    }

    @Test
    void anUnknownPolicyModeIsRefused() throws Exception {
        mvc().perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content(body("hello", ",\"policy\":{\"input\":{\"mode\":\"maybe\"}}")))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("moderation.policy.input.mode"));
    }

    private static String imageBody(String moderationModel, String imageUrl, String policy) {
        return "{\"model\":\"a/m\",\"moderation\":{\"model\":\"" + moderationModel + "\"" + policy + "},\"input\":["
                + "{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"what is this\"},"
                + "{\"type\":\"input_image\",\"image_url\":\"" + imageUrl + "\",\"detail\":\"low\"}]}]}";
    }

    @Test
    void inputImagesAreModeratedWithTheTextOnAMultimodalModel() throws Exception {
        SEEN.clear();
        MockMvc m = mvc();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content(imageBody("a/omni-moderation-latest", "https://img.test/cat.png", "")))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk())
                .andExpect(jsonPath("$.moderation.input.flagged").value(false))
                .andExpect(jsonPath("$.moderation.input.category_applied_input_types.violence[1]").value("image"));

        LlmModerationRequest input = SEEN.get(0);
        assertThat(input.getInput()).isNull();
        assertThat(input.getInputParts()).hasSize(2);
        assertThat(input.getInputParts().get(0)).containsEntry("type", "text");
        assertThat(String.valueOf(input.getInputParts().get(0).get("text"))).contains("what is this");
        assertThat(input.getInputParts().get(1)).containsEntry("type", "image_url");
        assertThat(input.getInputParts().get(1).get("image_url"))
                .isEqualTo(java.util.Map.of("url", "https://img.test/cat.png", "detail", "low"));
    }

    @Test
    void blockModeRefusesAFlaggedInputImage() throws Exception {
        MockMvc m = mvc();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content(imageBody("a/omni-moderation-latest", "https://img.test/bad.png",
                        ",\"policy\":{\"input\":{\"mode\":\"block\"}}")))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.code").value("moderation_blocked"));
    }

    @Test
    void aTextOnlyModerationModelStillGetsTheTextAlone() throws Exception {
        SEEN.clear();
        MockMvc m = mvc();
        var started = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON)
                .content(imageBody("a/text-moderation-latest", "https://img.test/bad.png", "")))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(started)).andExpect(status().isOk())
                .andExpect(jsonPath("$.moderation.input.flagged").value(false));

        assertThat(SEEN.get(0).getInputParts()).isNull();
        assertThat(SEEN.get(0).getInput()).contains("what is this");
    }
}
