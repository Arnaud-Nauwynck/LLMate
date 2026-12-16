package com.llmate.routing;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.model.*;
import com.llmate.openai.ChatCompletionStore;
import com.llmate.openai.OpenAiController;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.openai.OpenAiStoredCompletionsController;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.routing.RouterTestSupport.Rig;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** store=true on chat completions, and the list / retrieve / update / delete / messages endpoints over it. */
class StoredChatCompletionsTest {

    static final class ChatAdapter implements LlmProviderAdapter {
        final AtomicInteger n = new AtomicInteger();
        @Override public String providerId() { return "a"; }
        @Override public Set<LlmCapability> capabilities() { return Set.of(LlmCapability.CHAT, LlmCapability.STREAMING); }
        @Override public reactor.core.publisher.Flux<LlmStreamChunk> chatStream(LlmChatRequest r) {
            return reactor.core.publisher.Flux.just(LlmStreamChunk.token("s1", "a", r.getModel(), "h"),
                    LlmStreamChunk.token("s1", "a", r.getModel(), "i"), LlmStreamChunk.done("s1", "a", r.getModel(), null));
        }
        @Override public LlmChatResponse chat(LlmChatRequest r) {
            return LlmChatResponse.builder().id("c" + n.incrementAndGet()).provider("a").model(r.getModel())
                    .choices(List.of(LlmChoice.builder().index(0).message(LlmMessage.assistant("hi")).finishReason("stop").build()))
                    .build();
        }
    }

    private MockMvc mvc() {
        Rig r = new Rig().build();
        r.registry = new com.llmate.provider.ProviderRegistry(List.of(new ChatAdapter()));
        r.router = new LlmRouter(r.registry, r.props);
        r.gateway = new com.llmate.gateway.LlmGateway(r.router, r.registry, List.of(),
                new com.llmate.memory.LlmChatMemoryService(), r.props, new RetryPolicy(r.props), RoutingMetrics.none(),
                r.sleeps::add, () -> 0.0);
        ChatCompletionStore store = new ChatCompletionStore();
        OpenAiController chat = new OpenAiController(r.gateway, r.props);
        chat.setCompletionStore(store);
        return MockMvcBuilders.standaloneSetup(chat, new OpenAiStoredCompletionsController(store))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static String chat(MockMvc m, String extra) throws Exception {
        MvcResult res = m.perform(post("/v1/chat/completions").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"messages\":[{\"role\":\"user\",\"content\":\"yo\"}]" + extra + "}"))
                .andExpect(request().asyncStarted()).andReturn();
        res = m.perform(asyncDispatch(res)).andExpect(status().isOk()).andReturn();
        return com.jayway.jsonpath.JsonPath.read(res.getResponse().getContentAsString(), "$.id");
    }

    @Test
    void storedCompletionCanBeListedRetrievedUpdatedAndDeleted() throws Exception {
        MockMvc m = mvc();
        String id = chat(m, ",\"store\":true,\"metadata\":{\"k\":\"v\"}");
        chat(m, ",\"store\":true");
        String unstored = chat(m, "");

        m.perform(get("/v1/chat/completions/" + id)).andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("chat.completion"))
                .andExpect(jsonPath("$.metadata.k").value("v"));
        m.perform(get("/v1/chat/completions/" + unstored)).andExpect(status().isNotFound());
        m.perform(get("/v1/chat/completions")).andExpect(jsonPath("$.data.length()").value(2))
                .andExpect(jsonPath("$.first_id").value(id));
        m.perform(get("/v1/chat/completions").param("metadata[k]", "v")).andExpect(jsonPath("$.data.length()").value(1));
        m.perform(get("/v1/chat/completions").param("model", "other")).andExpect(jsonPath("$.data.length()").value(0));
        m.perform(get("/v1/chat/completions/" + id + "/messages")).andExpect(jsonPath("$.data[0].role").value("user"))
                .andExpect(jsonPath("$.data[0].content").value("yo")).andExpect(jsonPath("$.data[0].id").exists());
        m.perform(post("/v1/chat/completions/" + id).contentType(MediaType.APPLICATION_JSON).content("{\"metadata\":{\"k\":\"w\"}}"))
                .andExpect(jsonPath("$.metadata.k").value("w"));
        m.perform(delete("/v1/chat/completions/" + id)).andExpect(jsonPath("$.deleted").value(true))
                .andExpect(jsonPath("$.object").value("chat.completion.deleted"));
        m.perform(get("/v1/chat/completions/" + id)).andExpect(status().isNotFound());
        m.perform(get("/v1/chat/completions")).andExpect(jsonPath("$.data.length()").value(1));
    }

    @Test
    void streamedStoreTrueRequestIsStoredAsACompletion() throws Exception {
        MockMvc m = mvc();
        MvcResult res = m.perform(post("/v1/chat/completions").contentType(MediaType.APPLICATION_JSON)
                .content("{\"model\":\"a/m\",\"stream\":true,\"store\":true,\"metadata\":{\"k\":\"v\"},"
                        + "\"messages\":[{\"role\":\"user\",\"content\":\"yo\"}]}"))
                .andExpect(request().asyncStarted()).andReturn();
        m.perform(asyncDispatch(res)).andExpect(status().isOk());
        // MockMvc may hand the response over before the stream has ended: wait for the store
        String id = null;
        for (int i = 0; i < 100 && id == null; i++) {
            String list = m.perform(get("/v1/chat/completions")).andReturn().getResponse().getContentAsString();
            List<String> ids = com.jayway.jsonpath.JsonPath.read(list, "$.data[*].id");
            id = ids.isEmpty() ? null : ids.get(0);
            if (id == null) {
                Thread.sleep(20);
            }
        }
        org.assertj.core.api.Assertions.assertThat(id).isNotNull();

        m.perform(get("/v1/chat/completions/" + id)).andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("chat.completion"))
                .andExpect(jsonPath("$.choices[0].message.content").value("hi"))
                .andExpect(jsonPath("$.choices[0].finish_reason").value("stop"))
                .andExpect(jsonPath("$.metadata.k").value("v"));
        m.perform(get("/v1/chat/completions/" + id + "/messages")).andExpect(jsonPath("$.data[0].content").value("yo"));
    }
}
