package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.model.LlmChatRequest;
import com.llmate.model.LlmChatResponse;
import com.llmate.model.LlmChoice;
import com.llmate.model.LlmMessage;
import com.llmate.model.LlmModerationRequest;
import com.llmate.model.LlmModerationResponse;
import com.llmate.openai.OpenAiController.OpenAiBadRequest;
import com.llmate.routing.RouterTestSupportAccess;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import com.jayway.jsonpath.JsonPath;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;

/** The chat {@code moderation} parameter (LLMate_work-a4u.16): input and output moderated, reported in the spec shape. */
class ChatModerationTest {

    private static LlmChatRequest chat(String userText) {
        return LlmChatRequest.builder().model("m").messages(List.of(LlmMessage.user(userText))).build();
    }

    private static LlmChatResponse answer(String text) {
        return new LlmChatResponse("id", "p", "m", List.of(new LlmChoice(0, LlmMessage.assistant(text), "stop")),
                com.llmate.model.LlmUsage.of(1, 1), Instant.now());
    }

    @Test
    void moderationIsAbsentUnlessAskedFor() {
        assertThat(OpenAiController.moderationParam(Map.of("model", "m"))).isNull();
        assertThat(OpenAiController.moderationParam(Map.of("moderation", Map.of("model", "omni-moderation-latest"))))
                .isEqualTo(Map.of("model", "omni-moderation-latest"));
    }

    @Test
    void aModerationWithoutAModelIsRefused() {
        assertThatThrownBy(() -> OpenAiController.moderationParam(Map.of("moderation", Map.of())))
                .isInstanceOf(OpenAiBadRequest.class).hasMessageContaining("moderation.model");
        assertThatThrownBy(() -> OpenAiController.moderationParam(Map.of("moderation", "omni")))
                .isInstanceOf(OpenAiBadRequest.class).hasMessageContaining("must be an object");
    }

    @Test
    void flaggedInputAndCleanOutputAreReportedInTheSpecShape() {
        var categories = Map.of("violence", true, "sexual", false);
        var scores = Map.of("violence", 0.9, "sexual", 0.01);
        java.util.function.Function<LlmModerationRequest, LlmModerationResponse> moderate = req -> req.getInput().contains("bad")
                ? new LlmModerationResponse("p", "omni-moderation-latest", true, categories, scores)
                : new LlmModerationResponse("p", "omni-moderation-latest", false, Map.of("violence", false), Map.of("violence", 0.0));

        @SuppressWarnings("unchecked")
        Map<String, Object> out = OpenAiController.chatModeration(Map.of("model", "omni-moderation-latest"),
                chat("something bad"), answer("a friendly reply"), moderate);

        @SuppressWarnings("unchecked")
        Map<String, Object> input = (Map<String, Object>) out.get("input");
        assertThat(input).containsEntry("type", "moderation_results").containsEntry("model", "omni-moderation-latest");
        @SuppressWarnings("unchecked")
        Map<String, Object> flagged = (Map<String, Object>) ((List<Object>) input.get("results")).get(0);
        assertThat(flagged).containsEntry("type", "moderation_result").containsEntry("flagged", true)
                .containsEntry("categories", categories).containsEntry("category_scores", scores);
        assertThat(flagged.get("category_applied_input_types")).isEqualTo(Map.of("violence", List.of("text"), "sexual", List.of("text")));

        @SuppressWarnings("unchecked")
        Map<String, Object> output = (Map<String, Object>) out.get("output");
        @SuppressWarnings("unchecked")
        Map<String, Object> clean = (Map<String, Object>) ((List<Object>) output.get("results")).get(0);
        assertThat(clean).containsEntry("flagged", false);
    }

    @Test
    void aFailedModerationCallIsReportedAsAnErrorOnThatSide() {
        java.util.function.Function<LlmModerationRequest, LlmModerationResponse> broken = req -> {
            throw new IllegalStateException("moderation down");
        };
        Map<String, Object> out = OpenAiController.chatModeration(Map.of("model", "m"), chat("hi"), answer("hello"), broken);
        assertThat(out.get("input")).isEqualTo(Map.of("type", "error", "code", "moderation_failed", "message", "moderation down"));
        assertThat(out.get("output")).isEqualTo(Map.of("type", "error", "code", "moderation_failed", "message", "moderation down"));
    }

    @Test
    void aStreamWithModerationEndsWithTheModerationChunkOfTheStreamedText() {
        var hel = new com.llmate.model.LlmStreamChunk();
        hel.setDeltaContent("hel");
        var lo = new com.llmate.model.LlmStreamChunk();
        lo.setDeltaContent("lo");
        lo.setFinished(true);
        lo.setFinishReason("stop");
        List<String> seen = new java.util.ArrayList<>();
        java.util.function.Function<String, Map<String, Object>> moderation = text -> {
            seen.add(text);
            return Map.of("output", text);
        };
        List<String> events = OpenAiController.sse(reactor.core.publisher.Flux.just(hel, lo), "m", false, moderation)
                .map(e -> e.data()).collectList().block();

        assertThat(seen).containsExactly("hello");
        assertThat(events).hasSize(4); // two deltas, the finish chunk, the moderation chunk, then [DONE]
        assertThat(events.get(3)).isEqualTo("[DONE]");
        var last = JsonPath.parse(events.get(2));
        assertThat((Object) last.read("$.moderation")).isEqualTo(Map.of("output", "hello"));
        assertThat((java.util.List<Object>) last.read("$.choices")).isEmpty();
    }

    @Test
    void aStreamWithoutModerationIsUnchanged() {
        var a = new com.llmate.model.LlmStreamChunk();
        a.setDeltaContent("x");
        a.setFinished(true);
        a.setFinishReason("stop");
        List<String> events = OpenAiController.sse(reactor.core.publisher.Flux.just(a), "m", false)
                .map(e -> e.data()).collectList().block();
        assertThat(events).hasSize(2); // the finish chunk (with its delta), then [DONE]: no moderation chunk
        assertThat(events.get(0)).doesNotContain("moderation");
    }

    @Test
    void aWireStreamsModerationUsesTheTextOfItsRawFrames() {
        var frame = new com.llmate.model.LlmStreamChunk();
        frame.setWireData("{\"id\":\"s\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"wired\"}}]}");
        List<String> seen = new java.util.ArrayList<>();
        List<String> events = OpenAiController.sse(reactor.core.publisher.Flux.just(frame), "m", false, text -> {
            seen.add(text);
            return Map.of();
        }).map(e -> e.data()).collectList().block();
        assertThat(seen).containsExactly("wired");
        assertThat(events).hasSize(3); // the raw frame, the moderation chunk, [DONE]
    }

    /** A user message with text and an image part, as the chat request carries it. */
    private static LlmChatRequest chatWithImage(String text, String imageUrl, String detail) {
        LlmMessage withImage = LlmMessage.builder().role(com.llmate.model.MessageRole.USER).content(text)
                .images(List.of(imageUrl)).imageDetails(detail == null ? null : java.util.Arrays.asList(detail)).build();
        return LlmChatRequest.builder().model("m").messages(List.of(withImage)).build();
    }

    @Test
    void imagePartsAreModeratedWithTheirTextOnAnImageCapableModel() {
        List<LlmModerationRequest> seen = new java.util.ArrayList<>();
        java.util.function.Function<LlmModerationRequest, LlmModerationResponse> moderate = req -> {
            seen.add(req);
            return new LlmModerationResponse("p", "omni-moderation-latest", false, Map.of("violence", false), Map.of("violence", 0.0));
        };
        Map<String, Object> out = OpenAiController.chatModeration(Map.of("model", "omni-moderation-latest"),
                chatWithImage("describe", "https://example.test/a.png", "low"), answer("a picture"), moderate);

        assertThat(seen).hasSize(2); // the multimodal input, then the output text
        assertThat(seen.get(0).getInput()).isNull();
        assertThat(seen.get(0).getInputParts()).containsExactly(
                Map.of("type", "text", "text", "describe"),
                Map.of("type", "image_url", "image_url", Map.of("url", "https://example.test/a.png", "detail", "low")));
        assertThat(seen.get(1).getInputParts()).isNull();
        assertThat(seen.get(1).getInput()).isEqualTo("a picture");

        @SuppressWarnings("unchecked")
        Map<String, Object> input = (Map<String, Object>) out.get("input");
        @SuppressWarnings("unchecked")
        Map<String, Object> result = (Map<String, Object>) ((List<Object>) input.get("results")).get(0);
        assertThat(result.get("category_applied_input_types")).isEqualTo(Map.of("violence", List.of("text", "image")));
    }

    @Test
    void imagePartsAreSkippedOnATextOnlyModerationModel() {
        List<LlmModerationRequest> seen = new java.util.ArrayList<>();
        java.util.function.Function<LlmModerationRequest, LlmModerationResponse> moderate = req -> {
            seen.add(req);
            return new LlmModerationResponse("p", "text-moderation-latest", false, Map.of("violence", false), Map.of("violence", 0.0));
        };
        OpenAiController.chatModeration(Map.of("model", "text-moderation-latest"),
                chatWithImage("describe", "https://example.test/a.png", null), answer("a picture"), moderate);

        assertThat(seen.get(0).getInput()).isEqualTo("describe");
        assertThat(seen.get(0).getInputParts()).isNull();
    }

    @Test
    void chatAnswerIsServedAndTheWireBodyDoesNotCarryModeration() throws Exception {
        // the scripted fixture has no moderation provider: the answer is still served, the moderation side reports an error
        var f = RouterTestSupportAccess.scripted("a", "hello");
        var m = MockMvcBuilders.standaloneSetup(new OpenAiController(f.gateway(), f.props()))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
        String body = "{\"model\":\"a/m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                + "\"moderation\":{\"model\":\"omni-moderation-latest\"}}";
        var started = m.perform(post("/v1/chat/completions").contentType(MediaType.APPLICATION_JSON).content(body))
                .andExpect(request().asyncStarted()).andReturn();
        String json = m.perform(asyncDispatch(started)).andReturn().getResponse().getContentAsString();

        var ctx = JsonPath.parse(json);
        assertThat((String) ctx.read("$.choices[0].message.content")).isEqualTo("hello");
        assertThat((String) ctx.read("$.moderation.input.type")).isEqualTo("error");
        assertThat((String) ctx.read("$.moderation.output.type")).isEqualTo("error");
        // `moderation` is LLMate's to run: it is not in the body a wire deployment would forward
        assertThat(f.lastRequest().getWireBody()).doesNotContainKey("moderation");
    }
}
