package com.llmate.routing;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.llmate.config.LlmateProperties;
import com.llmate.gateway.LlmGateway;
import com.llmate.memory.LlmChatMemoryService;
import com.llmate.openai.OpenAiController;
import com.llmate.openai.OpenAiExceptionHandler;
import com.llmate.provider.ProviderRegistry;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/**
 * {@code /v1/models/{id}} reports {@code shutdown_date} for a model the catalogue marks as deprecated, and omits it otherwise.
 * The group {@code grp} runs {@code openai-compatible/m}, whose catalogue entry comes from a catalogue file overlaid on the
 * bundled one.
 */
class ModelsShutdownDateTest {

    @TempDir
    Path dir;

    private MockMvc mvc(String catalogJson) throws Exception {
        Path file = dir.resolve("catalog.json");
        Files.writeString(file, catalogJson);
        var adapter = new RouterTestSupport.FakeAdapter("x").thenOk("x");
        var props = new LlmateProperties();
        props.getRouting().setModelCatalogFile(file.toString());
        var entry = new LlmateProperties.ModelEntry();
        entry.setName("grp");
        entry.setProvider("openai-compatible");
        entry.setModel("m");
        entry.setApiKey("k");
        entry.setBaseUrl("http://x");
        props.getModelList().add(entry);
        var providers = new ProviderRegistry(List.of(adapter));
        var deployments = new DeploymentRegistry(props, providers, List.of(new DeploymentGroupTest.FakeFactory()), () -> 0.0);
        var router = new LlmRouter(providers, props, deployments);
        var gateway = new LlmGateway(router, providers, List.of(), new LlmChatMemoryService(), props,
                new RetryPolicy(props), RoutingMetrics.none(), d -> { }, () -> 0.0);
        return MockMvcBuilders.standaloneSetup(new OpenAiController(gateway, props))
                .setControllerAdvice(new OpenAiExceptionHandler()).build();
    }

    @Test
    void aDeprecatedModelReportsItsShutdownDate() throws Exception {
        mvc("{\"openai-compatible/m\":{\"in\":8000,\"mode\":\"chat\",\"shutdownDate\":\"2026-06-01\"}}")
                .perform(get("/v1/models/grp")).andExpect(status().isOk())
                .andExpect(jsonPath("$.shutdown_date").value("2026-06-01"));
    }

    @Test
    void aLiteLlmDeprecationDateIsTheShutdownDateToo() throws Exception {
        mvc("{\"openai-compatible/m\":{\"max_input_tokens\":8000,\"deprecation_date\":\"2026-07-01\"}}")
                .perform(get("/v1/models/grp")).andExpect(status().isOk())
                .andExpect(jsonPath("$.shutdown_date").value("2026-07-01"));
    }

    @Test
    void aModelWithoutADeprecationOmitsShutdownDate() throws Exception {
        mvc("{\"openai-compatible/m\":{\"in\":8000,\"mode\":\"chat\"}}")
                .perform(get("/v1/models/grp")).andExpect(status().isOk())
                .andExpect(jsonPath("$.shutdown_date").doesNotExist());
    }
}
