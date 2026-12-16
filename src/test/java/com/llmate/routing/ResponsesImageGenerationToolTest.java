package com.llmate.routing;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.content;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.model.*;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.openai.OpenAiResponsesController;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.routing.RouterTestSupport.Rig;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** The Responses image_generation tool on a model no wire deployment serves: run on the images gateway. */
class ResponsesImageGenerationToolTest {

    static final class Adapter implements LlmProviderAdapter {
        static volatile LlmImageRequest lastImage;
        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.CHAT, LlmCapability.IMAGE_GENERATION); }
        @Override public LlmChatResponse chat(LlmChatRequest r) {
            boolean withTool = r.getTools() != null && !r.getTools().isEmpty();
            LlmMessage m = withTool
                    ? new LlmMessage(MessageRole.ASSISTANT, "", List.of(new LlmToolCall("call_1", "llmate_image_generation", "{\"prompt\":\"a red cat\"}")), null, null)
                    : LlmMessage.assistant("Here is your cat.");
            return LlmChatResponse.builder().id("c").provider("a").model(r.getModel())
                    .choices(List.of(LlmChoice.builder().index(0).message(m).finishReason(withTool ? "tool_calls" : "stop").build())).build();
        }
        @Override public LlmImageResponse generateImage(LlmImageRequest r) {
            lastImage = r;
            return LlmImageResponse.builder().provider("a").model(r.getModel())
                    .images(List.of(new LlmImageResponse.GeneratedImage(null, "QUJD", "a very red cat"))).build();
        }
    }

    private MockMvc mvc() {
        Rig r = new Rig().build();
        r.registry = new com.llmate.provider.ProviderRegistry(List.of(new Adapter()));
        r.router = new LlmRouter(r.registry, r.props);
        r.gateway = new com.llmate.gateway.LlmGateway(r.router, r.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), r.props, new RetryPolicy(r.props), RoutingMetrics.none(),
                r.sleeps::add, () -> 0.0);
        return MockMvcBuilders.standaloneSetup(new OpenAiResponsesController(r.gateway))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static final String BODY = "{\"model\":\"a/chat\",\"input\":\"draw a cat\",\"tools\":[{\"type\":\"image_generation\","
            + "\"model\":\"a/img\",\"size\":\"512x512\",\"output_format\":\"webp\"}]%s}";

    @Test
    void blockingRunsTheImageToolAndAnswers() throws Exception {
        MockMvc m = mvc();
        MvcResult res = m.perform(post("/v1/responses").contentType(MediaType.APPLICATION_JSON).content(BODY.formatted("")))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(res)).andExpect(status().isOk())
                .andExpect(jsonPath("$.output[0].type").value("image_generation_call"))
                .andExpect(jsonPath("$.output[0].status").value("completed"))
                .andExpect(jsonPath("$.output[0].result").value("QUJD"))
                .andExpect(jsonPath("$.output[0].size").value("512x512"))
                .andExpect(jsonPath("$.output[0].output_format").value("webp"))
                .andExpect(jsonPath("$.output[0].revised_prompt").value("a very red cat"))
                .andExpect(jsonPath("$.output[1].type").value("message"))
                .andExpect(jsonPath("$.output[1].content[0].text").value("Here is your cat."));
        org.assertj.core.api.Assertions.assertThat(Adapter.lastImage.getPrompt()).isEqualTo("a red cat");
    }

    @SuppressWarnings("unchecked")
    @Test
    void streamedReplaysTheItems() throws Exception {
        Rig r = new Rig().build();
        r.registry = new com.llmate.provider.ProviderRegistry(List.of(new Adapter()));
        r.router = new LlmRouter(r.registry, r.props);
        r.gateway = new com.llmate.gateway.LlmGateway(r.router, r.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), r.props, new RetryPolicy(r.props), RoutingMetrics.none(),
                r.sleeps::add, () -> 0.0);
        Map<String, Object> body = new com.fasterxml.jackson.databind.ObjectMapper()
                .readValue(BODY.formatted(",\"stream\":true"), Map.class);
        var entity = new OpenAiResponsesController(r.gateway).responses(body, Map.of()).block();
        List<String> names = ((reactor.core.publisher.Flux<org.springframework.http.codec.ServerSentEvent<String>>) entity.getBody())
                .map(e -> e.event()).collectList().block();
        org.assertj.core.api.Assertions.assertThat(names).first().isEqualTo("response.created");
        org.assertj.core.api.Assertions.assertThat(names).last().isEqualTo("response.completed");
        org.assertj.core.api.Assertions.assertThat(names).contains("response.output_item.done", "response.output_text.delta");
    }
}
