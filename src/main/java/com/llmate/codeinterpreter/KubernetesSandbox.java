package com.llmate.codeinterpreter;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.config.LlmateProperties;
import java.io.ByteArrayInputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyStore;
import java.security.SecureRandom;
import java.security.cert.CertificateFactory;
import java.security.cert.X509Certificate;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import javax.net.ssl.SSLContext;
import javax.net.ssl.TrustManagerFactory;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

/**
 * The {@code kubernetes} {@link CodeSandbox}: one pod per container in a dedicated namespace, created and deleted through
 * the API server's REST API with LLMate's service account (a Role allowing only pods create/get/list/delete there). The pod
 * runs the executor of {@code deploy/sandbox} and is reached on its pod IP with a per-pod random token; LLMate needs no
 * {@code pods/exec}. Every pod gets the hardening of the security design (LLMate_work-3lh.5): the gVisor RuntimeClass,
 * non-root, read-only root fs, all capabilities dropped, no privilege escalation, seccomp RuntimeDefault, no service
 * account token, no service links, no DNS, CPU/memory/storage limits and a hard lifetime. Egress is denied by the
 * namespace's NetworkPolicy (helm chart). A timed-out execution ends its pod, so later calls on it report it gone.
 */
@Component
@ConditionalOnProperty(name = "llmate.code-interpreter.backend", havingValue = "kubernetes")
public class KubernetesSandbox implements CodeSandbox {

    static final String APP_LABEL = "llmate-sandbox";
    private static final String POD_PREFIX = "llmate-sbx-";
    private static final java.util.regex.Pattern ID = java.util.regex.Pattern.compile("cntr_[0-9a-f]{32}");
    private static final System.Logger LOG = System.getLogger(KubernetesSandbox.class.getName());
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final SecureRandom RANDOM = new SecureRandom();
    private static final Map<String, String> MEMORY = Map.of("1g", "1Gi", "4g", "4Gi", "16g", "16Gi", "64g", "64Gi");

    /** A running pod: its name, IP and executor token. */
    private record Pod(String name, String ip, String token) { }

    private final LlmateProperties.KubernetesSandboxConfig cfg;
    private final String apiServer;
    private final HttpClient api;
    private final HttpClient executor = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
    private final Map<String, Pod> pods = new ConcurrentHashMap<>();

    public KubernetesSandbox(LlmateProperties props) {
        this.cfg = props.getCodeInterpreter().getKubernetes();
        String server = cfg.getApiServer();
        if (server == null || server.isBlank()) {
            String host = System.getenv("KUBERNETES_SERVICE_HOST");
            String port = System.getenv("KUBERNETES_SERVICE_PORT");
            if (host == null) {
                throw new IllegalStateException("llmate.code-interpreter.kubernetes.api-server is not set and LLMate is not"
                        + " running in a cluster (no KUBERNETES_SERVICE_HOST)");
            }
            server = "https://" + (host.contains(":") ? "[" + host + "]" : host) + ":" + (port == null ? "443" : port);
        }
        this.apiServer = server.endsWith("/") ? server.substring(0, server.length() - 1) : server;
        HttpClient.Builder b = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10));
        if (cfg.getCaFile() != null && Files.isReadable(Path.of(cfg.getCaFile()))) {
            b.sslContext(trusting(Path.of(cfg.getCaFile())));
        }
        this.api = b.build();
    }

    @Override
    public String name() {
        return "kubernetes";
    }

    @Override
    public String create(String memoryLimit) {
        String suffix = hex(16);
        String id = "cntr_" + suffix;
        String podName = POD_PREFIX + suffix;
        String token = hex(32);
        String memory = MEMORY.getOrDefault(memoryLimit, "1Gi");
        send("POST", podsPath(), podSpec(podName, id, token, memory), 201);
        try {
            String ip = awaitReady(podName);
            pods.put(id, new Pod(podName, ip, token));
            return id;
        } catch (RuntimeException e) {
            deletePod(podName);
            throw e;
        }
    }

    @Override
    public ShellResult shell(String containerId, List<String> commands, Duration timeout, int maxOutput) {
        Pod pod = pod(containerId);
        if (pod == null) {
            throw new IllegalStateException("the sandbox container " + containerId + " does not exist");
        }
        try {
            String body = JSON.writeValueAsString(Map.of("commands", commands, "timeout", timeout.toSeconds(), "max_output", maxOutput));
            HttpRequest req = HttpRequest.newBuilder(URI.create("http://" + hostOf(pod.ip()) + ":" + cfg.getExecutorPort() + "/shell"))
                    .timeout(timeout.multipliedBy(Math.max(1, commands.size())).plusSeconds(15))
                    .header("Content-Type", "application/json").header("Authorization", "Bearer " + pod.token())
                    .POST(HttpRequest.BodyPublishers.ofString(body)).build();
            HttpResponse<String> resp = sendWatching(pod, req);
            if (resp.statusCode() != 200) {
                throw new IllegalStateException("the sandbox answered HTTP " + resp.statusCode() + " to /shell");
            }
            List<CommandResult> out = new ArrayList<>();
            JsonNode answer = JSON.readTree(resp.body());
            answer.path("results").forEach(r -> out.add(new CommandResult(r.path("stdout").asText(""),
                    r.path("stderr").asText(""), r.path("exit_code").isNumber() ? r.path("exit_code").asInt() : null,
                    r.path("timed_out").asBoolean(false))));
            return new ShellResult(out, files(answer.path("files")));
        } catch (SandboxEnded e) {
            throw new ContainerEndedException(e.getMessage(), e);
        } catch (java.io.IOException e) {
            String ended = endedBecause(pod.name(), END_STATUS_WAIT);
            if (ended != null) {
                throw new ContainerEndedException(ended, e);
            }
            throw new IllegalStateException("the sandbox container " + containerId + " is not reachable: " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("interrupted while running a shell command in the sandbox", e);
        }
    }

    @Override
    public ExecResult exec(String containerId, String code, Duration timeout) {
        Pod pod = pod(containerId);
        if (pod == null) {
            return new ExecResult("", List.of(), "the sandbox container " + containerId + " does not exist", false);
        }
        try {
            String body = JSON.writeValueAsString(Map.of("code", code, "timeout", timeout.toSeconds()));
            HttpRequest req = HttpRequest.newBuilder(URI.create("http://" + hostOf(pod.ip()) + ":" + cfg.getExecutorPort() + "/exec"))
                    .timeout(timeout.plus(execGrace)).header("Content-Type", "application/json")
                    .header("Authorization", "Bearer " + pod.token())
                    .POST(HttpRequest.BodyPublishers.ofString(body)).build();
            HttpResponse<String> resp = sendWatching(pod, req);
            if (resp.statusCode() != 200) {
                return new ExecResult("", List.of(), "the sandbox answered HTTP " + resp.statusCode(), false);
            }
            JsonNode r = JSON.readTree(resp.body());
            List<String> images = new ArrayList<>();
            r.path("images").forEach(i -> images.add(i.asText()));
            return new ExecResult(r.path("logs").asText(""), images, r.path("error").isTextual() ? r.path("error").asText() : null,
                    r.path("timed_out").asBoolean(false), files(r.path("files")));
        } catch (SandboxEnded e) {
            return ExecResult.ended(e.getMessage());
        } catch (java.net.http.HttpTimeoutException e) {
            // a gVisor sandbox killed mid-exec (OOM) does not reset the connection: it hangs until this timeout, unless
            // the watch in sendWatching saw the pod end first
            String ended = endedBecause(pod.name(), Duration.ZERO);
            return ended != null ? ExecResult.ended(ended) : new ExecResult("", List.of(), null, true);
        } catch (java.io.IOException e) {
            String ended = endedBecause(pod.name(), END_STATUS_WAIT);
            return ended != null ? ExecResult.ended(ended) : new ExecResult("", List.of(), "the sandbox container is no longer"
                    + " running (a previous execution may have timed out): " + e.getMessage(), false);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("interrupted while running code in the sandbox", e);
        }
    }

    @Override
    public List<FileInfo> listFiles(String containerId) {
        HttpResponse<byte[]> r = files(containerId, "GET", "/files", null, null);
        try {
            return files(JSON.readTree(r.body()).path("files"));
        } catch (java.io.IOException e) {
            throw new IllegalStateException("the sandbox answered a bad file list", e);
        }
    }

    @Override
    public void writeFile(String containerId, String path, byte[] data) {
        files(containerId, "PUT", "/files", path, data);
    }

    @Override
    public byte[] readFile(String containerId, String path) {
        HttpResponse<byte[]> r = files(containerId, "GET", "/files/content", path, null);
        return r.statusCode() == 404 ? null : r.body();
    }

    @Override
    public void deleteFile(String containerId, String path) {
        files(containerId, "DELETE", "/files", path, null);
    }

    private static List<FileInfo> files(JsonNode list) {
        List<FileInfo> out = new ArrayList<>();
        list.forEach(f -> out.add(new FileInfo(f.path("path").asText(), f.path("bytes").asLong())));
        return out;
    }

    /** A file call to the executor of a container; 2xx or 404 is returned, anything else throws. */
    private HttpResponse<byte[]> files(String containerId, String method, String route, String path, byte[] body) {
        Pod pod = pod(containerId);
        if (pod == null) {
            throw new IllegalStateException("the sandbox container " + containerId + " is not running");
        }
        String query = path == null ? "" : "?path=" + java.net.URLEncoder.encode(path, java.nio.charset.StandardCharsets.UTF_8);
        HttpRequest req = HttpRequest.newBuilder(URI.create("http://" + hostOf(pod.ip()) + ":" + cfg.getExecutorPort() + route + query))
                .timeout(Duration.ofSeconds(120)).header("Authorization", "Bearer " + pod.token())
                .method(method, body == null ? HttpRequest.BodyPublishers.noBody() : HttpRequest.BodyPublishers.ofByteArray(body))
                .build();
        try {
            HttpResponse<byte[]> r = executor.send(req, HttpResponse.BodyHandlers.ofByteArray());
            if (r.statusCode() / 100 != 2 && r.statusCode() != 404) {
                throw new IllegalStateException("the sandbox answered HTTP " + r.statusCode() + " to " + method + " " + route + ": "
                        + new String(r.body(), java.nio.charset.StandardCharsets.UTF_8));
            }
            return r;
        } catch (java.io.IOException e) {
            throw new IllegalStateException("the sandbox container " + containerId + " is not reachable: " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("interrupted while calling the sandbox", e);
        }
    }

    @Override
    public void destroy(String containerId) {
        Pod pod = pods.remove(containerId);
        if (pod != null) {
            deletePod(pod.name());
        } else if (ID.matcher(containerId == null ? "" : containerId).matches()) {
            // created by another LLMate instance: its pod name follows from the id
            deletePod(POD_PREFIX + containerId.substring(5));
        }
    }

    /**
     * The pod of a container: known here, or created by another LLMate instance (shared store), then read from the API
     * (its IP, and the executor token from its spec; the Role allows get). Null when it is gone or not running.
     */
    private Pod pod(String containerId) {
        Pod known = pods.get(containerId);
        if (known != null || containerId == null || !ID.matcher(containerId).matches()) {
            return known;
        }
        String podName = POD_PREFIX + containerId.substring(5);
        JsonNode p;
        try {
            p = send("GET", podsPath() + "/" + podName, null, 200);
        } catch (RuntimeException e) {
            return null;
        }
        String ip = p.path("status").path("podIP").asText("");
        String token = "";
        for (JsonNode env : p.path("spec").path("containers").path(0).path("env")) {
            if ("SANDBOX_TOKEN".equals(env.path("name").asText())) {
                token = env.path("value").asText("");
            }
        }
        if (!"Running".equals(p.path("status").path("phase").asText()) || ip.isEmpty() || token.isEmpty()
                || !containerId.equals(p.path("metadata").path("labels").path("llmate.ai/container").asText())) {
            return null;
        }
        Pod pod = new Pod(podName, ip, token);
        pods.put(containerId, pod);
        return pod;
    }

    /**
     * Why the pod of a lost connection ended, read from its container status, or null when it cannot be told (pod gone,
     * still running). The kubelet reports the termination a moment after the runtime kills the container (an OOM kill
     * ends the whole gVisor sandbox at once), so the status is polled for up to {@code wait}.
     */
    String endedBecause(String podName, Duration wait) {
        long deadline = System.nanoTime() + wait.toNanos();
        while (true) {
            JsonNode p;
            try {
                p = send("GET", podsPath() + "/" + podName, null, 200);
            } catch (RuntimeException e) {
                return null;
            }
            JsonNode status = p.path("status").path("containerStatuses").path(0);
            JsonNode t = status.path("state").path("terminated");
            if (t.isMissingNode()) {
                t = status.path("lastState").path("terminated");
            }
            if (!t.isMissingNode()) {
                String reason = t.path("reason").asText("");
                if ("OOMKilled".equals(reason)) {
                    String limit = p.path("spec").path("containers").path(0).path("resources").path("limits").path("memory").asText("");
                    return "the sandbox container ran out of memory" + (limit.isEmpty() ? "" : " (limit " + limit + ")")
                            + " and was stopped: its Python state and files are lost; create a new container, with a larger"
                            + " memory_limit if needed";
                }
                return "the sandbox container ended" + (reason.isEmpty() ? "" : " (" + reason + ")") + " with exit code "
                        + t.path("exitCode").asInt();
            }
            if (System.nanoTime() > deadline) {
                return null;
            }
            try {
                Thread.sleep(250);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return null;
            }
        }
    }

    static final Duration END_STATUS_WAIT = Duration.ofSeconds(3);

    /** How often the pod status is read while an execution runs (tests shorten it). */
    Duration watchInterval = Duration.ofSeconds(2);

    /** The pod ended while a call to its executor was waiting: the message says why. */
    static final class SandboxEnded extends java.io.IOException {
        SandboxEnded(String message) {
            super(message);
        }
    }

    /**
     * Sends a call to the executor of {@code pod} and waits for its answer, reading the pod status every
     * {@link #watchInterval}: an OOM-killed gVisor sandbox does not reset the connection, so without the watch the call
     * would wait for its whole timeout. The call is cancelled and {@link SandboxEnded} thrown as soon as the container
     * is terminated; a status that cannot be read lets the call go on.
     */
    private HttpResponse<String> sendWatching(Pod pod, HttpRequest req) throws java.io.IOException, InterruptedException {
        java.util.concurrent.CompletableFuture<HttpResponse<String>> call = executor.sendAsync(req, HttpResponse.BodyHandlers.ofString());
        try {
            while (true) {
                try {
                    return call.get(watchInterval.toMillis(), java.util.concurrent.TimeUnit.MILLISECONDS);
                } catch (java.util.concurrent.TimeoutException stillRunning) {
                    String ended = endedBecause(pod.name(), Duration.ZERO);
                    if (ended != null) {
                        call.cancel(true);
                        throw new SandboxEnded(ended);
                    }
                } catch (java.util.concurrent.ExecutionException e) {
                    Throwable c = e.getCause();
                    if (c instanceof java.io.IOException io) {
                        throw io;
                    }
                    if (c instanceof RuntimeException r) {
                        throw r;
                    }
                    throw new java.io.IOException(c);
                }
            }
        } catch (InterruptedException e) {
            call.cancel(true);
            throw e;
        }
    }

    /** How long past the execution timeout the executor may take to answer (tests shorten it). */
    Duration execGrace = Duration.ofSeconds(15);

    /** The sandbox pods of the namespace (label {@code app=llmate-sandbox}; the Role allows list). */
    @Override
    public List<Listed> list() {
        JsonNode r = send("GET", podsPath() + "?labelSelector=app%3D" + APP_LABEL, null, 200);
        List<Listed> out = new ArrayList<>();
        for (JsonNode item : r.path("items")) {
            String id = item.path("metadata").path("labels").path("llmate.ai/container").asText("");
            String ts = item.path("metadata").path("creationTimestamp").asText("");
            if (!id.isEmpty()) {
                out.add(new Listed(id, ts.isEmpty() ? java.time.Instant.EPOCH : java.time.Instant.parse(ts)));
            }
        }
        return out;
    }

    /** The pod of a container: hardened as the security design asks. */
    Map<String, Object> podSpec(String podName, String containerId, String token, String memory) {
        Map<String, Object> container = new LinkedHashMap<>();
        container.put("name", "python");
        container.put("image", cfg.getImage());
        container.put("imagePullPolicy", "IfNotPresent");
        container.put("ports", List.of(Map.of("containerPort", cfg.getExecutorPort())));
        container.put("env", List.of(Map.of("name", "SANDBOX_TOKEN", "value", token),
                Map.of("name", "SANDBOX_PORT", "value", String.valueOf(cfg.getExecutorPort()))));
        container.put("securityContext", Map.of("allowPrivilegeEscalation", false, "readOnlyRootFilesystem", true,
                "privileged", false, "runAsNonRoot", true, "capabilities", Map.of("drop", List.of("ALL"))));
        container.put("resources", Map.of(
                "limits", Map.of("memory", memory, "cpu", cfg.getCpu(), "ephemeral-storage", cfg.getDataSize()),
                "requests", Map.of("memory", memory, "cpu", "100m")));
        container.put("volumeMounts", List.of(Map.of("name", "data", "mountPath", "/mnt/data"),
                Map.of("name", "tmp", "mountPath", "/tmp")));
        container.put("readinessProbe", Map.of("httpGet", Map.of("path", "/healthz", "port", cfg.getExecutorPort()),
                "periodSeconds", 1));
        Map<String, Object> spec = new LinkedHashMap<>();
        if (cfg.getRuntimeClassName() != null && !cfg.getRuntimeClassName().isBlank()) {
            spec.put("runtimeClassName", cfg.getRuntimeClassName());
        }
        spec.put("restartPolicy", "Never");
        spec.put("automountServiceAccountToken", false);
        spec.put("enableServiceLinks", false);
        spec.put("hostNetwork", false);
        spec.put("hostPID", false);
        spec.put("hostIPC", false);
        spec.put("activeDeadlineSeconds", cfg.getMaxLifetimeSeconds());
        spec.put("terminationGracePeriodSeconds", 0);
        // no resolver: the code has no network, and no DNS to exfiltrate through
        spec.put("dnsPolicy", "None");
        spec.put("dnsConfig", Map.of("nameservers", List.of("127.0.0.1")));
        spec.put("securityContext", Map.of("runAsNonRoot", true, "runAsUser", 10001, "runAsGroup", 10001, "fsGroup", 10001,
                "seccompProfile", Map.of("type", "RuntimeDefault")));
        spec.put("containers", List.of(container));
        spec.put("volumes", List.of(Map.of("name", "data", "emptyDir", Map.of("sizeLimit", cfg.getDataSize())),
                Map.of("name", "tmp", "emptyDir", Map.of("medium", "Memory", "sizeLimit", "64Mi"))));
        return Map.of("apiVersion", "v1", "kind", "Pod",
                "metadata", Map.of("name", podName, "labels", Map.of("app", APP_LABEL, "llmate.ai/container", containerId)),
                "spec", spec);
    }

    private String awaitReady(String podName) {
        long deadline = System.nanoTime() + Duration.ofSeconds(cfg.getStartTimeoutSeconds()).toNanos();
        while (true) {
            JsonNode pod = send("GET", podsPath() + "/" + podName, null, 200);
            String phase = pod.path("status").path("phase").asText("");
            if ("Failed".equals(phase) || "Succeeded".equals(phase)) {
                throw new IllegalStateException("sandbox pod " + podName + " ended while starting (" + phase + ")");
            }
            String ip = pod.path("status").path("podIP").asText("");
            boolean ready = false;
            for (JsonNode c : pod.path("status").path("conditions")) {
                ready |= "Ready".equals(c.path("type").asText()) && "True".equals(c.path("status").asText());
            }
            if (ready && !ip.isEmpty()) {
                return ip;
            }
            if (System.nanoTime() > deadline) {
                throw new IllegalStateException("sandbox pod " + podName + " not ready after " + cfg.getStartTimeoutSeconds()
                        + " s (image pull, RuntimeClass '" + cfg.getRuntimeClassName() + "' or quota?)");
            }
            try {
                Thread.sleep(500);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("interrupted while starting a sandbox pod", e);
            }
        }
    }

    /**
     * Deletes a pod, also from an interrupted thread: a cancelled request (client gone, async timeout) interrupts the
     * thread that then cleans up, and the HTTP client would refuse to send the DELETE. The interrupt is restored after.
     */
    private void deletePod(String podName) {
        boolean interrupted = Thread.interrupted();
        try {
            send("DELETE", podsPath() + "/" + podName + "?gracePeriodSeconds=0", null, 0);
        } catch (RuntimeException e) {
            LOG.log(System.Logger.Level.WARNING, "could not delete sandbox pod " + podName
                    + ", left to its activeDeadlineSeconds: " + e.getMessage());
        } finally {
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }
    }

    private String podsPath() {
        return "/api/v1/namespaces/" + cfg.getNamespace() + "/pods";
    }

    /** One API call; {@code expected} 0 accepts any 2xx (and 404 on delete). */
    private JsonNode send(String method, String path, Object body, int expected) {
        try {
            HttpRequest.Builder rb = HttpRequest.newBuilder(URI.create(apiServer + path)).timeout(Duration.ofSeconds(30))
                    .header("Accept", "application/json");
            String token = cfg.getTokenFile() != null && Files.isReadable(Path.of(cfg.getTokenFile()))
                    ? Files.readString(Path.of(cfg.getTokenFile())).trim() : null;
            if (token != null && !token.isEmpty()) {
                rb.header("Authorization", "Bearer " + token);
            }
            if (body != null) {
                rb.header("Content-Type", "application/json")
                        .method(method, HttpRequest.BodyPublishers.ofString(JSON.writeValueAsString(body)));
            } else {
                rb.method(method, HttpRequest.BodyPublishers.noBody());
            }
            HttpResponse<String> resp = api.send(rb.build(), HttpResponse.BodyHandlers.ofString());
            int s = resp.statusCode();
            boolean ok = expected == 0 ? s / 100 == 2 || ("DELETE".equals(method) && s == 404) : s == expected || s / 100 == 2;
            if (!ok) {
                throw new IllegalStateException("Kubernetes API " + method + " " + path + " answered " + s + ": "
                        + resp.body().substring(0, Math.min(500, resp.body().length())));
            }
            return resp.body().isBlank() ? JSON.createObjectNode() : JSON.readTree(resp.body());
        } catch (java.io.IOException e) {
            throw new IllegalStateException("Kubernetes API " + method + " " + path + " failed: " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("interrupted calling the Kubernetes API", e);
        }
    }

    private static String hostOf(String ip) {
        return ip.contains(":") ? "[" + ip + "]" : ip;
    }

    private static String hex(int bytes) {
        byte[] b = new byte[bytes];
        RANDOM.nextBytes(b);
        return HexFormat.of().formatHex(b);
    }

    private static SSLContext trusting(Path caFile) {
        try {
            KeyStore ks = KeyStore.getInstance(KeyStore.getDefaultType());
            ks.load(null, null);
            int i = 0;
            for (var cert : CertificateFactory.getInstance("X.509")
                    .generateCertificates(new ByteArrayInputStream(Files.readAllBytes(caFile)))) {
                ks.setCertificateEntry("ca-" + i++, (X509Certificate) cert);
            }
            TrustManagerFactory tmf = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm());
            tmf.init(ks);
            SSLContext ctx = SSLContext.getInstance("TLS");
            ctx.init(null, tmf.getTrustManagers(), null);
            return ctx;
        } catch (Exception e) {
            throw new IllegalStateException("cannot load the Kubernetes CA " + caFile + ": " + e.getMessage(), e);
        }
    }
}
