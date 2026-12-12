package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

class OpenApiExamplesTest {

    @BeforeAll
    static void needTheCopiedSpecs() {
        assumeTrue(OpenApiExamples.available(), "openai-spec not copied into src/test/resources");
    }

    @Test
    void chatCompletionRequestIsTheDocumentedBody() {
        Map<String, Object> req = OpenApiExamples.request("createChatCompletion");
        assertThat(req).containsKeys("model", "messages");
        assertThat((List<?>) req.get("messages")).isNotEmpty();
    }

    @Test
    void chatCompletionHasSeveralExamplesWithTitles() {
        List<OpenApiExamples.Example> examples = OpenApiExamples.examples("createChatCompletion");
        assertThat(examples).hasSizeGreaterThan(1);
        assertThat(examples.get(0).title()).isEqualTo("Default");
    }

    @Test
    void embeddingResponseIsTheDocumentedEnvelope() {
        Map<String, Object> res = OpenApiExamples.response("createEmbedding");
        assertThat(res).containsKeys("object", "data", "model", "usage");
        assertThat(res.get("object")).isEqualTo("list");
    }

    @Test
    void requestBodyIsReadFromTheCurlDataArgument() {
        String curl = "curl https://x \\\n  -d '{\n  \"model\": \"m\"\n}'\n";
        assertThat(OpenApiExamples.requestBodyOfCurl(curl)).isEqualTo("{\n  \"model\": \"m\"\n}");
    }
}
