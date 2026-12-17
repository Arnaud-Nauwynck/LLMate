package com.llmate.codeinterpreter;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.config.LlmateProperties;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The kubernetes sandbox: hardened pod through the API, readiness wait, executor calls, delete (LLMate_work-3lh.5.2). */
class KubernetesSandboxTest {

    private static final ObjectMapper JSON = new ObjectMapper();

    private final List<String> apiCalls = new CopyOnWriteArrayList<>();
    private final List<String> apiAuth = new CopyOnWriteArrayList<>();
    private final List<JsonNode> created = new CopyOnWriteArrayList<>();
    private final List<String> execAuth = new CopyOnWriteArrayList<>();
    private final List<JsonNode> execBodies = new CopyOnWriteArrayList<>();
    private final AtomicInteger polls = new AtomicInteger();
    private volatile String podPhase = "Running";
    private HttpServer api;
    private HttpServer executor;

    @TempDir
    Path tmp;

    @AfterEach
    void stop() {
        if (api != null) {
            api.stop(0);
        }
        if (executor != null) {
            executor.stop(0);
        }
    }

    private static void reply(HttpExchange ex, int status, String body) throws IOException {
        byte[] out = body.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().add("Content-Type", "application/json");
        ex.sendResponseHeaders(status, out.length);
        ex.getResponseBody().write(out);
        ex.close();
    }

    private KubernetesSandbox sandbox(String execAnswer) throws IOException {
        api = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        api.createContext("/", ex -> {
            String call = ex.getRequestMethod() + " " + ex.getRequestURI();
            apiCalls.add(call);
            apiAuth.add(ex.getRequestHeaders().getFirst("Authorization"));
            byte[] in = ex.getRequestBody().readAllBytes();
            if ("POST".equals(ex.getRequestMethod())) {
                created.add(JSON.readTree(in));
                reply(ex, 201, "{}");
            } else if ("GET".equals(ex.getRequestMethod())) {
                // ready on the second poll
                boolean ready = polls.incrementAndGet() >= 2;
                reply(ex, 200, "{\"status\":{\"phase\":\"" + podPhase + "\",\"podIP\":\"127.0.0.1\",\"conditions\":[{\"type\":\"Ready\","
                        + "\"status\":\"" + (ready ? "True" : "False") + "\"}]}}");
            } else {
                reply(ex, 200, "{}");
            }
        });
        api.start();
        executor = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        executor.createContext("/exec", ex -> {
            execAuth.add(ex.getRequestHeaders().getFirst("Authorization"));
            execBodies.add(JSON.readTree(ex.getRequestBody().readAllBytes()));
            reply(ex, 200, execAnswer);
        });
        executor.start();
        Path token = tmp.resolve("token");
        Files.writeString(token, "sa-token\n");
        LlmateProperties props = new LlmateProperties();
        var k = props.getCodeInterpreter().getKubernetes();
        k.setApiServer("http://127.0.0.1:" + api.getAddress().getPort());
        k.setTokenFile(token.toString());
        k.setCaFile(tmp.resolve("missing-ca.crt").toString());
        k.setNamespace("sbx");
        k.setImage("registry/llmate-sandbox@sha256:abc");
        k.setExecutorPort(executor.getAddress().getPort());
        k.setStartTimeoutSeconds(5);
        return new KubernetesSandbox(props);
    }

    @Test
    void createsAHardenedPodRunsCodeAndDeletesIt() throws Exception {
        var s = sandbox("{\"logs\":\"4\\n\",\"images\":[\"iVBO\"],\"error\":null,\"timed_out\":false}");
        String id = s.create("4g");
        assertThat(id).matches("cntr_[0-9a-f]{32}");
        assertThat(apiCalls.get(0)).isEqualTo("POST /api/v1/namespaces/sbx/pods");
        assertThat(apiAuth).allMatch("Bearer sa-token"::equals);
        assertThat(polls.get()).isEqualTo(2);

        JsonNode pod = created.get(0);
        JsonNode spec = pod.path("spec");
        JsonNode c = spec.path("containers").path(0);
        String podName = pod.path("metadata").path("name").asText();
        assertThat(podName).isEqualTo("llmate-sbx-" + id.substring(5));
        assertThat(pod.path("metadata").path("labels").path("app").asText()).isEqualTo("llmate-sandbox");
        assertThat(spec.path("runtimeClassName").asText()).isEqualTo("gvisor");
        assertThat(spec.path("automountServiceAccountToken").asBoolean(true)).isFalse();
        assertThat(spec.path("enableServiceLinks").asBoolean(true)).isFalse();
        assertThat(spec.path("restartPolicy").asText()).isEqualTo("Never");
        assertThat(spec.path("dnsPolicy").asText()).isEqualTo("None");
        assertThat(spec.path("activeDeadlineSeconds").asInt()).isEqualTo(3600);
        assertThat(spec.path("securityContext").path("runAsNonRoot").asBoolean()).isTrue();
        assertThat(spec.path("securityContext").path("seccompProfile").path("type").asText()).isEqualTo("RuntimeDefault");
        assertThat(c.path("image").asText()).isEqualTo("registry/llmate-sandbox@sha256:abc");
        assertThat(c.path("securityContext").path("readOnlyRootFilesystem").asBoolean()).isTrue();
        assertThat(c.path("securityContext").path("allowPrivilegeEscalation").asBoolean(true)).isFalse();
        assertThat(c.path("securityContext").path("capabilities").path("drop").path(0).asText()).isEqualTo("ALL");
        assertThat(c.path("resources").path("limits").path("memory").asText()).isEqualTo("4Gi");
        assertThat(spec.path("volumes").toString()).contains("\"sizeLimit\":\"1Gi\"");
        String token = c.path("env").path(0).path("value").asText();
        assertThat(token).hasSize(64);

        var r = s.exec(id, "print(2+2)", Duration.ofSeconds(30));
        assertThat(r.logs()).isEqualTo("4\n");
        assertThat(r.pngImages()).containsExactly("iVBO");
        assertThat(r.error()).isNull();
        assertThat(execAuth.get(0)).isEqualTo("Bearer " + token);
        assertThat(execBodies.get(0).path("code").asText()).isEqualTo("print(2+2)");
        assertThat(execBodies.get(0).path("timeout").asInt()).isEqualTo(30);

        s.destroy(id);
        assertThat(apiCalls).last().isEqualTo("DELETE /api/v1/namespaces/sbx/pods/" + podName + "?gracePeriodSeconds=0");
        assertThat(s.exec(id, "x", Duration.ofSeconds(1)).error()).contains("does not exist");
    }

    @Test
    void aPodThatEndsWhileStartingIsDeletedAndReported() throws Exception {
        var s = sandbox("{}");
        podPhase = "Failed";
        assertThatThrownBy(() -> s.create("1g")).isInstanceOf(IllegalStateException.class).hasMessageContaining("Failed");
        assertThat(apiCalls).last().asString().startsWith("DELETE /api/v1/namespaces/sbx/pods/llmate-sbx-");
    }

    /** The environment variables the helm chart sets bind to llmate.code-interpreter.* (relaxed binding drops the dashes). */
    @Test
    void helmEnvironmentVariablesBind() {
        var env = new org.springframework.core.env.SystemEnvironmentPropertySource("systemEnvironment", java.util.Map.of(
                "LLMATE_CODEINTERPRETER_ENABLED", "true",
                "LLMATE_CODEINTERPRETER_BACKEND", "kubernetes",
                "LLMATE_CODEINTERPRETER_MAXMEMORY", "16g",
                "LLMATE_CODEINTERPRETER_KUBERNETES_NAMESPACE", "sbx",
                "LLMATE_CODEINTERPRETER_KUBERNETES_IMAGE", "img@sha256:1",
                "LLMATE_CODEINTERPRETER_KUBERNETES_RUNTIMECLASSNAME", "kata"));
        var props = new LlmateProperties();
        new org.springframework.boot.context.properties.bind.Binder(
                org.springframework.boot.context.properties.source.ConfigurationPropertySources.from(env))
                .bind("llmate", org.springframework.boot.context.properties.bind.Bindable.ofInstance(props));
        var ci = props.getCodeInterpreter();
        assertThat(ci.isEnabled()).isTrue();
        assertThat(ci.getBackend()).isEqualTo("kubernetes");
        assertThat(ci.getMaxMemory()).isEqualTo("16g");
        assertThat(ci.getKubernetes().getNamespace()).isEqualTo("sbx");
        assertThat(ci.getKubernetes().getImage()).isEqualTo("img@sha256:1");
        assertThat(ci.getKubernetes().getRuntimeClassName()).isEqualTo("kata");
    }

    @Test
    void aGonePodIsAnErrorNotACrash() throws Exception {
        var s = sandbox("{\"logs\":\"\",\"images\":[],\"error\":null,\"timed_out\":true}");
        String id = s.create("1g");
        assertThat(s.exec(id, "while True: pass", Duration.ofSeconds(1)).timedOut()).isTrue();
        executor.stop(0);
        executor = null;
        assertThat(s.exec(id, "print(1)", Duration.ofSeconds(1)).error()).contains("no longer running");
    }

    /** A cancelled request interrupts the thread that then destroys the container: the DELETE must still be sent. */
    @Test
    void destroyFromAnInterruptedThreadStillDeletesThePod() throws Exception {
        var s = sandbox("{}");
        String id = s.create("1g");
        Thread.currentThread().interrupt();
        try {
            s.destroy(id);
            assertThat(Thread.currentThread().isInterrupted()).isTrue();
        } finally {
            Thread.interrupted();
        }
        assertThat(apiCalls).last().asString().startsWith("DELETE /api/v1/namespaces/sbx/pods/llmate-sbx-" + id.substring(5));
    }
}
