package com.llmate.routing;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.content;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.codeinterpreter.CodeInterpreterService;
import com.llmate.config.LlmateProperties;
import com.llmate.openai.FileStore;
import com.llmate.openai.OpenAiContainersController;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.openai.OpenAiFileFetcher;
import com.llmate.openai.OpenAiFilesController;
import com.llmate.openai.OpenAiPassthroughController;
import com.llmate.openai.WireIdAffinity;
import com.llmate.routing.ResponsesCodeInterpreterToolTest.FakeSandbox;
import com.llmate.store.InMemorySharedStore;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.request.MockMultipartHttpServletRequestBuilder;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/** LLMate's own {@code /v1/files} store, and code_interpreter {@code file_ids} read from it (LLMate_work-in9). */
class FilesApiTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private final LlmateProperties props = new LlmateProperties();
    private final AtomicLong clock = new AtomicLong(1_000_000_000L);
    private final FakeSandbox sandbox = new FakeSandbox();
    private OpenAiPassthroughController passthrough;
    private FileStore store;

    private MockMvc mvc() {
        store = new FileStore(new InMemorySharedStore(), props.getFiles(), clock::get);
        var beans = new org.springframework.beans.factory.support.StaticListableBeanFactory();
        if (passthrough != null) {
            beans.addBean("passthrough", passthrough);
        }
        var files = new OpenAiFilesController(store, beans.getBeanProvider(OpenAiPassthroughController.class), props,
                new WireIdAffinity());
        OpenAiFileFetcher fetcher = new OpenAiFileFetcher(null, props, new WireIdAffinity());
        fetcher.setFileStore(store);
        props.getCodeInterpreter().setEnabled(true);
        props.getCodeInterpreter().setBackend("fake");
        sandbox.clock = clock;
        var service = new CodeInterpreterService(props, List.of(sandbox), clock::get, false);
        var containers = new OpenAiContainersController(service, fetcher,
                beans.getBeanProvider(OpenAiPassthroughController.class), props, new WireIdAffinity());
        return MockMvcBuilders.standaloneSetup(files, containers).setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    private static MockMultipartHttpServletRequestBuilder upload(String key, String name, String text, String purpose) {
        var b = multipart("/v1/files").file(new MockMultipartFile("file", name, "text/plain", text.getBytes(StandardCharsets.UTF_8)));
        if (purpose != null) {
            b.param("purpose", purpose);
        }
        return key == null ? b : (MockMultipartHttpServletRequestBuilder) b.header("Authorization", "Bearer " + key);
    }

    private static String idOf(org.springframework.test.web.servlet.ResultActions r) throws Exception {
        return JSON.readTree(r.andReturn().getResponse().getContentAsString()).path("id").asText();
    }

    @Test
    void uploadsListsReadsAndDeletesFilesOfTheirOwnerOnly() throws Exception {
        MockMvc m = mvc();
        String first = idOf(m.perform(upload("a", "dir/data.csv", "a,b\n1,2\n", "user_data")).andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("file"))
                .andExpect(jsonPath("$.filename").value("data.csv"))
                .andExpect(jsonPath("$.purpose").value("user_data"))
                .andExpect(jsonPath("$.bytes").value(8))
                .andExpect(jsonPath("$.created_at").value(1_000_000))
                .andExpect(jsonPath("$.expires_at").value(1_000_000 + 30 * 24 * 3600))
                .andExpect(jsonPath("$.status").value("processed")));
        assertThat(first).matches("file-[A-Za-z0-9]{24}");
        clock.addAndGet(1000);
        String second = idOf(m.perform(upload("a", "n.txt", "hi", "assistants").param("expires_after[anchor]", "created_at")
                .param("expires_after[seconds]", "3600")).andExpect(jsonPath("$.expires_at").value(1_000_001 + 3600)));
        m.perform(upload("b", "theirs.txt", "x", "user_data")).andExpect(status().isOk());

        m.perform(get("/v1/files").header("Authorization", "Bearer a")).andExpect(status().isOk())
                .andExpect(jsonPath("$.object").value("list"))
                .andExpect(jsonPath("$.data.length()").value(2))
                .andExpect(jsonPath("$.data[0].id").value(second))
                .andExpect(jsonPath("$.has_more").value(false));
        m.perform(get("/v1/files?purpose=user_data&order=asc").header("Authorization", "Bearer a"))
                .andExpect(jsonPath("$.data.length()").value(1)).andExpect(jsonPath("$.data[0].id").value(first));
        m.perform(get("/v1/files?limit=1&order=asc").header("Authorization", "Bearer a"))
                .andExpect(jsonPath("$.data[0].id").value(first)).andExpect(jsonPath("$.has_more").value(true));
        m.perform(get("/v1/files?after=" + second).header("Authorization", "Bearer a"))
                .andExpect(jsonPath("$.data[0].id").value(first));

        m.perform(get("/v1/files/" + first).header("Authorization", "Bearer a")).andExpect(status().isOk())
                .andExpect(jsonPath("$.filename").value("data.csv"));
        m.perform(get("/v1/files/" + first + "/content").header("Authorization", "Bearer a")).andExpect(status().isOk())
                .andExpect(content().bytes("a,b\n1,2\n".getBytes(StandardCharsets.UTF_8)))
                .andExpect(header().string("Content-Disposition", org.hamcrest.Matchers.containsString("data.csv")));
        m.perform(get("/v1/files/" + first).header("Authorization", "Bearer b")).andExpect(status().isNotFound());
        m.perform(get("/v1/files/" + first + "/content").header("Authorization", "Bearer b")).andExpect(status().isNotFound());
        m.perform(delete("/v1/files/" + first).header("Authorization", "Bearer b")).andExpect(status().isNotFound());

        m.perform(delete("/v1/files/" + first).header("Authorization", "Bearer a")).andExpect(status().isOk())
                .andExpect(jsonPath("$.deleted").value(true));
        m.perform(get("/v1/files/" + first).header("Authorization", "Bearer a")).andExpect(status().isNotFound());

        // expiry
        clock.addAndGet(3600_000L);
        m.perform(get("/v1/files/" + second).header("Authorization", "Bearer a")).andExpect(status().isNotFound());
        m.perform(get("/v1/files").header("Authorization", "Bearer a")).andExpect(jsonPath("$.data.length()").value(0));
    }

    @Test
    void refusesBadUploads() throws Exception {
        MockMvc m = mvc();
        m.perform(upload("a", "x.txt", "x", null)).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("purpose"));
        m.perform(upload("a", "x.txt", "x", "nope")).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("purpose"));
        m.perform(multipart("/v1/files").param("purpose", "user_data")).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("file"));
        m.perform(upload("a", "x.txt", "x", "user_data").param("expires_after[anchor]", "created_at")
                .param("expires_after[seconds]", "10")).andExpect(status().isBadRequest());
        props.getFiles().setMaxBytes(3);
        m.perform(upload("a", "x.txt", "four", "user_data")).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.param").value("file"));
        props.getFiles().setMaxBytes(100);
        props.getFiles().setMaxFilesPerOwner(1);
        m.perform(upload("a", "x.txt", "x", "user_data")).andExpect(status().isOk());
        m.perform(upload("a", "y.txt", "y", "user_data")).andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error.code").value("quota_exceeded"));
        m.perform(upload("b", "y.txt", "y", "user_data")).andExpect(status().isOk());
        assertThat(store.list(CodeInterpreterService.ownerOf(java.util.Map.of("Authorization", "Bearer a")))).hasSize(1);
    }

    @Test
    void containersReadFileIdsFromTheStore() throws Exception {
        MockMvc m = mvc();
        String file = idOf(m.perform(upload("a", "data.csv", "a,b\n", "user_data")));
        String out = m.perform(post("/v1/containers").header("Authorization", "Bearer a").contentType(MediaType.APPLICATION_JSON)
                .content("{\"name\":\"x\",\"file_ids\":[\"" + file + "\"]}")).andExpect(status().isOk())
                .andReturn().getResponse().getContentAsString();
        assertThat(sandbox.files.get(JSON.readTree(out).path("id").asText())).containsOnlyKeys("/mnt/data/data.csv");
        // another key's file, or an unknown one, is a 404 (no passthrough to ask)
        m.perform(post("/v1/containers").header("Authorization", "Bearer b").contentType(MediaType.APPLICATION_JSON)
                .content("{\"name\":\"x\",\"file_ids\":[\"" + file + "\"]}")).andExpect(status().isNotFound());
        m.perform(post("/v1/containers").header("Authorization", "Bearer a").contentType(MediaType.APPLICATION_JSON)
                .content("{\"name\":\"x\",\"file_ids\":[\"file-nope\"]}")).andExpect(status().isNotFound());
    }

    @Test
    void forwardsWhenAPassthroughDeploymentIsNamed() throws Exception {
        passthrough = org.mockito.Mockito.mock(OpenAiPassthroughController.class);
        org.mockito.Mockito.when(passthrough.forward(org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any()))
                .thenReturn(ResponseEntity.ok().contentType(MediaType.APPLICATION_JSON)
                        .body("{\"id\":\"file-openai\",\"object\":\"file\"}".getBytes(StandardCharsets.UTF_8)));
        MockMvc m = mvc();
        // no deployment named: native, and unknown ids are a 404 here
        String mine = idOf(m.perform(upload("a", "x.txt", "x", "user_data")).andExpect(status().isOk()));
        m.perform(get("/v1/files/file-openai").header("Authorization", "Bearer a")).andExpect(status().isNotFound());
        org.mockito.Mockito.verifyNoInteractions(passthrough);

        // a header names one: forwarded, but own files are still served here
        m.perform(upload("a", "x.txt", "x", "user_data").header("x-llmate-model", "openai/gpt"))
                .andExpect(jsonPath("$.id").value("file-openai"));
        m.perform(get("/v1/files").header("x-llmate-model", "openai/gpt")).andExpect(jsonPath("$.id").value("file-openai"));
        props.getOpenaiPassthrough().setDefaultModel("openai/gpt");
        m.perform(get("/v1/files/file-openai")).andExpect(jsonPath("$.id").value("file-openai"));
        m.perform(get("/v1/files/" + mine).header("Authorization", "Bearer a")).andExpect(jsonPath("$.filename").value("x.txt"));
        org.mockito.Mockito.verify(passthrough, org.mockito.Mockito.times(3))
                .forward(org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any());

        // mode=native ignores the default model
        props.getFiles().setMode("native");
        m.perform(get("/v1/files/file-openai")).andExpect(status().isNotFound());
        m.perform(upload("a", "y.txt", "y", "user_data")).andExpect(jsonPath("$.filename").value("y.txt"));
        // mode=passthrough forwards everything, even with no deployment named
        props.getFiles().setMode("passthrough");
        props.getOpenaiPassthrough().setDefaultModel(null);
        m.perform(get("/v1/files")).andExpect(jsonPath("$.id").value("file-openai"));
    }
}
