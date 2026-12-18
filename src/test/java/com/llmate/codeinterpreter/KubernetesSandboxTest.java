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
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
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
    private final java.util.Set<String> deleted = java.util.concurrent.ConcurrentHashMap.newKeySet();
    private final List<String> execAuth = new CopyOnWriteArrayList<>();
    private final List<JsonNode> execBodies = new CopyOnWriteArrayList<>();
    private final AtomicInteger polls = new AtomicInteger();
    private volatile String podPhase = "Running";
    /** Extra fields of the pod status, e.g. {@code ,"containerStatuses":[...]}. */
    private volatile String statusExtra = "";
    private HttpServer api;
    /** Released after each test: an executor handler that hangs (as a killed gVisor sandbox does) waits on it. */
    private final java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);
    private HttpServer executor;

    @TempDir
    Path tmp;

    @AfterEach
    void stop() {
        release.countDown();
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
            } else if ("GET".equals(ex.getRequestMethod()) && ex.getRequestURI().toString().contains("labelSelector")) {
                var items = JSON.createArrayNode();
                for (JsonNode c : created) {
                    var item = c.deepCopy();
                    ((com.fasterxml.jackson.databind.node.ObjectNode) item.get("metadata")).put("creationTimestamp", "2026-12-17T08:00:00Z");
                    items.add(item);
                }
                reply(ex, 200, JSON.createObjectNode().set("items", items).toString());
            } else if ("GET".equals(ex.getRequestMethod())) {
                // ready on the second poll; the pod as created (metadata, spec) plus its status
                boolean ready = polls.incrementAndGet() >= 2;
                String name = ex.getRequestURI().getPath().substring(ex.getRequestURI().getPath().lastIndexOf('/') + 1);
                JsonNode pod = created.stream().filter(c -> name.equals(c.path("metadata").path("name").asText())).findFirst()
                        .orElse(null);
                if (pod == null || deleted.contains(name)) {
                    reply(ex, 404, "{}");
                    return;
                }
                var out = pod.deepCopy();
                ((com.fasterxml.jackson.databind.node.ObjectNode) out).set("status", JSON.readTree("{\"phase\":\"" + podPhase
                        + "\",\"podIP\":\"127.0.0.1\",\"conditions\":[{\"type\":\"Ready\",\"status\":\""
                        + (ready ? "True" : "False") + "\"}]" + statusExtra + "}"));
                reply(ex, 200, out.toString());
            } else {
                if ("DELETE".equals(ex.getRequestMethod())) {
                    String path = ex.getRequestURI().getPath();
                    deleted.add(path.substring(path.lastIndexOf('/') + 1));
                }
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
        this.props = props;
        return new KubernetesSandbox(props);
    }

    private LlmateProperties props;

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

    /** An OOM kill ends the gVisor sandbox mid-exec: the error says so, from the pod's container status. */
    @Test
    void anOomKilledPodIsReportedAsOutOfMemory() throws Exception {
        var s = sandbox("{}");
        String id = s.create("1g");
        executor.stop(0);
        executor = null;
        podPhase = "Failed";
        statusExtra = ",\"containerStatuses\":[{\"name\":\"python\",\"state\":{\"terminated\":"
                + "{\"reason\":\"OOMKilled\",\"exitCode\":137}}}]";
        var oom = s.exec(id, "b = bytearray(2**31)", Duration.ofSeconds(5));
        assertThat(oom.ended()).isTrue();
        assertThat(oom.error()).contains("ran out of memory (limit 1Gi)").contains("larger memory_limit");
        assertThatThrownBy(() -> s.shell(id, List.of("true"), Duration.ofSeconds(5), 100))
                .isInstanceOf(CodeSandbox.ContainerEndedException.class).hasMessageContaining("ran out of memory");

        statusExtra = ",\"containerStatuses\":[{\"name\":\"python\",\"state\":{\"terminated\":"
                + "{\"reason\":\"Error\",\"exitCode\":128}}}]";
        assertThat(s.exec(id, "print(1)", Duration.ofSeconds(5)).error())
                .isEqualTo("the sandbox container ended (Error) with exit code 128");
    }

    /** The killed gVisor sandbox leaves the exec connection hanging: at the timeout the pod status tells it was an OOM. */
    @Test
    void anOomKillThatHangsTheConnectionIsNotReportedAsATimeout() throws Exception {
        var s = sandbox("{}");
        String id = s.create("1g");
        executor.removeContext("/exec");
        executor.createContext("/exec", ex -> {
            try {
                release.await(20, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            ex.close();
        });
        s.execGrace = Duration.ofMillis(300);
        statusExtra = ",\"containerStatuses\":[{\"name\":\"python\",\"state\":{\"terminated\":"
                + "{\"reason\":\"OOMKilled\",\"exitCode\":137}}}]";
        var r = s.exec(id, "b = bytearray(2**31)", Duration.ZERO);
        assertThat(r.timedOut()).isFalse();
        assertThat(r.error()).contains("ran out of memory");

        statusExtra = "";
        assertThat(s.exec(id, "while True: pass", Duration.ZERO).timedOut()).isTrue();
    }

    /** The pod status is watched while the code runs: an OOM kill ends the call at once, not at the exec timeout. */
    @Test
    void anOomKillMidExecEndsTheCallWithoutWaitingForTheTimeout() throws Exception {
        var s = sandbox("{}");
        String id = s.create("1g");
        executor.removeContext("/exec");
        executor.createContext("/exec", ex -> {
            try {
                release.await(20, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            ex.close();
        });
        s.watchInterval = Duration.ofMillis(100);
        var killer = Executors.newSingleThreadScheduledExecutor();
        killer.schedule(() -> statusExtra = ",\"containerStatuses\":[{\"name\":\"python\",\"state\":{\"terminated\":"
                + "{\"reason\":\"OOMKilled\",\"exitCode\":137}}}]", 300, TimeUnit.MILLISECONDS);
        long t0 = System.nanoTime();
        var r = s.exec(id, "b = bytearray(2**31)", Duration.ofSeconds(30));
        long ms = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t0);
        killer.shutdownNow();
        assertThat(r.timedOut()).isFalse();
        assertThat(r.error()).contains("ran out of memory (limit 1Gi)");
        assertThat(r.ended()).isTrue();
        assertThat(ms).isLessThan(5_000);
    }

    /** Watching does not disturb a slow execution of a pod that keeps running. */
    @Test
    void aSlowExecutionOfARunningPodIsAnsweredThroughTheWatch() throws Exception {
        var s = sandbox("{}");
        String id = s.create("1g");
        executor.removeContext("/exec");
        executor.createContext("/exec", ex -> {
            try {
                Thread.sleep(700);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            reply(ex, 200, "{\"logs\":\"done\\n\",\"images\":[],\"error\":null,\"timed_out\":false}");
        });
        s.watchInterval = Duration.ofMillis(100);
        int before = apiCalls.size();
        var r = s.exec(id, "import time; time.sleep(0.7)", Duration.ofSeconds(30));
        assertThat(r.logs()).isEqualTo("done\n");
        assertThat(r.error()).isNull();
        assertThat(apiCalls.size() - before).isGreaterThanOrEqualTo(3);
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

    /** Another LLMate instance (shared store) runs code in, lists and deletes a pod it did not create (LLMate_work-3lh.5.7). */
    @Test
    void anotherInstanceFindsThePodThroughTheApi() throws Exception {
        var first = sandbox("{\"logs\":\"hi\\n\",\"images\":[],\"error\":null,\"timed_out\":false}");
        String id = first.create("1g");
        String token = created.get(0).path("spec").path("containers").path(0).path("env").path(0).path("value").asText();
        var other = new KubernetesSandbox(props);
        assertThat(other.exec(id, "print('hi')", Duration.ofSeconds(5)).logs()).isEqualTo("hi\n");
        assertThat(execAuth).last().isEqualTo("Bearer " + token);
        assertThat(other.list()).extracting(CodeSandbox.Listed::id).containsExactly(id);
        assertThat(apiCalls).anyMatch(c -> c.equals("GET /api/v1/namespaces/sbx/pods?labelSelector=app%3Dllmate-sandbox"));
        assertThat(other.exec("cntr_" + "0".repeat(32), "x", Duration.ofSeconds(1)).error()).contains("does not exist");
        other.destroy(id);
        assertThat(apiCalls).last().isEqualTo("DELETE /api/v1/namespaces/sbx/pods/llmate-sbx-" + id.substring(5)
                + "?gracePeriodSeconds=0");
    }

    /**
     * Files in and out of a container through the real executor ({@code deploy/sandbox/executor.py}, run with python3;
     * skipped without it): upload, list, read, delete, the files an execution wrote, and paths outside /mnt/data refused
     * (LLMate_work-3lh.5.4).
     */
    @Test
    void filesGoThroughTheRealExecutor() throws Exception {
        org.junit.jupiter.api.Assumptions.assumeTrue(python3(), "python3 is not installed");
        var s = sandbox("{}");
        Path data = Files.createDirectories(tmp.resolve("data"));
        int port;
        try (var sock = new java.net.ServerSocket(0)) {
            port = sock.getLocalPort();
        }
        var pb = new ProcessBuilder("python3", "-I", Path.of("deploy/sandbox/executor.py").toAbsolutePath().toString())
                .redirectErrorStream(true).redirectOutput(tmp.resolve("executor.log").toFile());
        pb.environment().put("SANDBOX_TOKEN", "tok");
        pb.environment().put("SANDBOX_PORT", String.valueOf(port));
        pb.environment().put("SANDBOX_DATA_DIR", data.toString());
        Process py = pb.start();
        try {
            awaitPort(port);
            // a pod another instance created: found through the API, with its token in the spec
            String id = "cntr_" + "ab".repeat(16);
            created.add(JSON.readTree("{\"metadata\":{\"name\":\"llmate-sbx-" + id.substring(5) + "\",\"labels\":{\"app\":"
                    + "\"llmate-sandbox\",\"llmate.ai/container\":\"" + id + "\"}},\"spec\":{\"containers\":[{\"env\":"
                    + "[{\"name\":\"SANDBOX_TOKEN\",\"value\":\"tok\"}]}]}}"));
            polls.set(5);
            props.getCodeInterpreter().getKubernetes().setExecutorPort(port);
            var k = new KubernetesSandbox(props);
            String root = data.toRealPath().toString();

            k.writeFile(id, root + "/in.csv", "a,b\n1,2\n".getBytes(StandardCharsets.UTF_8));
            assertThat(k.listFiles(id)).containsExactly(new CodeSandbox.FileInfo(root + "/in.csv", 8));
            var r = k.exec(id, "open('" + root + "/out.txt', 'w').write(open('" + root + "/in.csv').read().upper())",
                    Duration.ofSeconds(10));
            assertThat(r.error()).isNull();
            assertThat(r.files()).containsExactly(new CodeSandbox.FileInfo(root + "/out.txt", 8));
            assertThat(new String(k.readFile(id, root + "/out.txt"), StandardCharsets.UTF_8)).isEqualTo("A,B\n1,2\n");
            assertThat(k.readFile(id, root + "/missing")).isNull();
            k.deleteFile(id, root + "/in.csv");
            assertThat(k.listFiles(id)).extracting(CodeSandbox.FileInfo::path).containsExactly(root + "/out.txt");
            assertThatThrownBy(() -> k.writeFile(id, root + "/../escape", new byte[] {1})).hasMessageContaining("HTTP 400");
            assertThat(k.readFile(id, "/etc/passwd")).isNull();
            assertThat(Files.exists(tmp.resolve("escape"))).isFalse();
        } finally {
            py.destroyForcibly();
        }
    }

    private static boolean python3() {
        try {
            return new ProcessBuilder("python3", "--version").start().waitFor() == 0;
        } catch (IOException | InterruptedException e) {
            return false;
        }
    }

    private static void awaitPort(int port) throws InterruptedException {
        for (int i = 0; i < 100; i++) {
            try (var c = new java.net.Socket("127.0.0.1", port)) {
                return;
            } catch (IOException e) {
                Thread.sleep(50);
            }
        }
        throw new IllegalStateException("the executor did not start");
    }
}
