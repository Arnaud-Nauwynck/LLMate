package com.llmate.codeinterpreter;

import com.llmate.config.LlmateProperties;
import com.llmate.exception.LlmRateLimitException;
import jakarta.annotation.PreDestroy;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.function.LongSupplier;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Service;

/**
 * The {@code code_interpreter} emulation's access to the configured {@link CodeSandbox} ({@code llmate.code-interpreter.*}):
 * picks the backend, caps the memory a request may ask for, and bounds what an execution returns (timeout, output
 * characters, images). Exists only with {@code llmate.code-interpreter.enabled=true}; a missing backend fails the startup.
 *
 * <p>Containers outlive a response, as OpenAI's do: a later request reuses one by its id ({@code container: "cntr_..."})
 * when it comes from the same owner (the API key: a hash of the {@code Authorization} header), others get a 404. A
 * container is destroyed after {@code idle-timeout-seconds} unused, {@code max-lifetime-seconds} after its creation, or when
 * an execution timed out (its executor ends). The containers are kept in the shared store ({@code llmate.store}), so with
 * redis or jdbc every instance sees them. Caps: live containers per key and in all, and execution seconds per key per
 * rolling minute (429 past them). Every creation, execution and destruction goes to the {@code llmate.audit.code-interpreter}
 * log, with the code's size and SHA-256 (its text only with {@code log-code}).
 *
 * <p>Files: a container's {@code /mnt/data} files get ids ({@code cfile_...}), kept in the store with their path, size and
 * source ({@code user} when uploaded, {@code assistant} when the code wrote them); listing them reconciles with what the
 * sandbox holds. The {@code /v1/containers} API and the {@code container_file_citation} annotations use them.
 */
@Service
@ConditionalOnProperty(name = "llmate.code-interpreter.enabled", havingValue = "true")
public class CodeInterpreterService {

    /** The memory limits of the OpenAI container API, smallest first. */
    public static final List<String> MEMORY_LIMITS = List.of("1g", "4g", "16g", "64g");

    /** Owner of requests without an Authorization header. */
    public static final String ANONYMOUS = "anonymous";

    private static final Logger AUDIT = LoggerFactory.getLogger("llmate.audit.code-interpreter");

    private static final com.fasterxml.jackson.databind.ObjectMapper JSON = new com.fasterxml.jackson.databind.ObjectMapper();
    /** Index of the containers: {id or pending token: {"o": owner, "t": created ms, "p": pending}}. */
    private static final String INDEX = "ci:ids";
    private static final String SESSION = "ci:c:";
    private static final String USAGE = "ci:s:";
    private static final String FILES = "ci:f:";
    private static final String CHARGED = "ci:p:";
    /** Where container files live; uploads land at its top level. */
    public static final String DATA_DIR = "/mnt/data";
    /** A reservation older than this is a creation that died with its instance; a listed pod the store does not know
     * and older than this is an orphan. */
    static final long ORPHAN_MS = 600_000;

    private final LlmateProperties.CodeInterpreterConfig cfg;
    private final CodeSandbox sandbox;
    private final com.llmate.store.SharedStore store;
    private final LongSupplier clock;
    private final ScheduledExecutorService reaper;

    /**
     * A live container as the store keeps it: who created it, its memory, when it was created and last used, its name
     * and its own idle timeout in seconds (0: {@code idle-timeout-seconds}).
     */
    record Session(String owner, String memory, long createdMs, long lastUsedMs, String name, int idleSeconds) { }

    /** A live container as the API shows it. */
    public record ContainerInfo(String id, String name, String memory, long createdMs, long lastUsedMs, int idleSeconds) { }

    /** A file of a container: its id, absolute path, size, when it was first seen, and its source (user or assistant). */
    public record ContainerFile(String id, String containerId, String path, long bytes, long createdMs, String source) {
        /** The file name (last path segment). */
        public String filename() {
            return path.substring(path.lastIndexOf('/') + 1);
        }
    }

    /** No container with this id for this owner (unknown, someone else's, or expired). */
    public static final class ContainerNotFoundException extends RuntimeException {
        public ContainerNotFoundException(String id) {
            super("No container found with id '" + id + "'.");
        }
    }

    /** No file with this id in the container. */
    public static final class ContainerFileNotFoundException extends RuntimeException {
        public ContainerFileNotFoundException(String id) {
            super("No file found with id '" + id + "'.");
        }
    }

    /**
     * Containers live in the shared store ({@code llmate.store}): with redis or jdbc, any LLMate instance reuses, runs in
     * and expires a container another one created, and the caps and the execution window count all instances.
     */
    @Autowired
    public CodeInterpreterService(LlmateProperties props, List<CodeSandbox> sandboxes, com.llmate.store.SharedStore store) {
        this(props, sandboxes, store, System::currentTimeMillis, true);
    }

    /** With its own in-memory store (one instance). */
    public CodeInterpreterService(LlmateProperties props, List<CodeSandbox> sandboxes, LongSupplier clock, boolean reap) {
        this(props, sandboxes, new com.llmate.store.InMemorySharedStore(), clock, reap);
    }

    /** {@code clock} in ms; {@code reap} starts the background expiry (every 30 s). */
    public CodeInterpreterService(LlmateProperties props, List<CodeSandbox> sandboxes, com.llmate.store.SharedStore store,
            LongSupplier clock, boolean reap) {
        this.cfg = props.getCodeInterpreter();
        this.store = store;
        this.clock = clock;
        String backend = cfg.getBackend();
        this.sandbox = sandboxes.stream().filter(s -> s.name().equals(backend)).findFirst()
                .orElseThrow(() -> new IllegalStateException("llmate.code-interpreter.enabled=true but no sandbox backend named '"
                        + backend + "' (llmate.code-interpreter.backend); available: "
                        + sandboxes.stream().map(CodeSandbox::name).toList()));
        if (!MEMORY_LIMITS.contains(cfg.getMaxMemory())) {
            throw new IllegalStateException("llmate.code-interpreter.max-memory must be one of " + MEMORY_LIMITS);
        }
        if (reap) {
            this.reaper = Executors.newSingleThreadScheduledExecutor(r -> {
                Thread t = new Thread(r, "code-interpreter-reaper");
                t.setDaemon(true);
                return t;
            });
            reaper.scheduleWithFixedDelay(this::reapQuietly, 30, 30, TimeUnit.SECONDS);
        } else {
            this.reaper = null;
        }
    }

    public LlmateProperties.CodeInterpreterConfig config() {
        return cfg;
    }

    /** True when {@code memoryLimit} is a known limit no larger than {@code max-memory}; null means the smallest. */
    public boolean allowsMemory(String memoryLimit) {
        return memoryLimit == null
                || MEMORY_LIMITS.contains(memoryLimit) && MEMORY_LIMITS.indexOf(memoryLimit) <= MEMORY_LIMITS.indexOf(cfg.getMaxMemory());
    }

    /** The owner of a request: a hash of its Authorization header (any case), or {@link #ANONYMOUS}. */
    public static String ownerOf(Map<String, String> headers) {
        if (headers != null) {
            for (var e : headers.entrySet()) {
                if ("authorization".equalsIgnoreCase(e.getKey()) && e.getValue() != null && !e.getValue().isBlank()) {
                    return "key:" + sha256(e.getValue().trim()).substring(0, 16);
                }
            }
        }
        return ANONYMOUS;
    }

    /** The live container {@code id} of {@code owner}, touched; a {@link ContainerNotFoundException} otherwise. */
    public String reuse(String owner, String id) {
        Session s = session(id);
        if (s == null || !s.owner().equals(owner) || expired(s, clock.getAsLong())) {
            throw new ContainerNotFoundException(id);
        }
        touch(id, s);
        return id;
    }

    /** True while the container is live (not expired, destroyed, or ended by a timed-out execution). */
    public boolean alive(String id) {
        Session s = session(id);
        return s != null && !expired(s, clock.getAsLong());
    }

    /** The memory limit of a live container, else null. */
    public String memoryOf(String id) {
        Session s = session(id);
        return s == null ? null : s.memory();
    }

    /** A new container of {@code owner}; a 429 past {@code max-containers-per-key} or {@code max-containers}. */
    public String create(String owner, String memoryLimit) {
        return create(owner, memoryLimit, null, 0);
    }

    /** As above, with a name and its own idle timeout ({@code idleSeconds}, 0: {@code idle-timeout-seconds}). */
    public String create(String owner, String memoryLimit, String name, int idleSeconds) {
        String memory = memoryLimit == null ? MEMORY_LIMITS.get(0) : memoryLimit;
        String token = reserve(owner);
        String id;
        try {
            id = sandbox.create(memory);
        } catch (RuntimeException e) {
            updateIndex(ix -> ix.remove(token));
            throw e;
        }
        long now = clock.getAsLong();
        writeSession(id, new Session(owner, memory, now, now, name == null ? "" : name, Math.max(0, idleSeconds)));
        updateIndex(ix -> {
            ix.remove(token);
            ix.put(id, Map.of("o", owner, "t", now, "p", false));
        });
        AUDIT.info("code_interpreter container={} owner={} event=created memory={}", id, owner, memory);
        return id;
    }

    /** Backwards-compatible creation for the anonymous owner. */
    public String create(String memoryLimit) {
        return create(ANONYMOUS, memoryLimit);
    }

    /** Takes a slot for a creation of {@code owner} in the index (atomically against the caps); returns its token. */
    private String reserve(String owner) {
        String token = "pending:" + java.util.UUID.randomUUID();
        long now = clock.getAsLong();
        updateIndex(ix -> {
            Map<String, Session> live = liveSessions(ix);
            long mine = 0;
            long all = 0;
            for (var e : ix.entrySet()) {
                boolean pending = Boolean.TRUE.equals(e.getValue().get("p"));
                if (pending ? now - ((Number) e.getValue().get("t")).longValue() < ORPHAN_MS : live.containsKey(e.getKey())) {
                    all++;
                    if (owner.equals(e.getValue().get("o"))) {
                        mine++;
                    }
                }
            }
            if (cfg.getMaxContainersPerKey() > 0 && mine >= cfg.getMaxContainersPerKey()) {
                throw new LlmRateLimitException("Too many code_interpreter containers for this API key (" + mine + ", at most "
                        + cfg.getMaxContainersPerKey() + "); reuse one or wait for one to expire");
            }
            if (cfg.getMaxContainers() > 0 && all >= cfg.getMaxContainers()) {
                throw new LlmRateLimitException("Too many code_interpreter containers on this gateway (at most "
                        + cfg.getMaxContainers() + "); try again later");
            }
            ix.put(token, Map.of("o", owner, "t", now, "p", true));
        });
        return token;
    }

    /** The live (stored, not expired) sessions of the index's containers. */
    private Map<String, Session> liveSessions(Map<String, Map<String, Object>> ix) {
        List<String> ids = ix.entrySet().stream().filter(e -> !Boolean.TRUE.equals(e.getValue().get("p"))).map(Map.Entry::getKey).toList();
        Map<String, Session> out = new java.util.HashMap<>();
        if (ids.isEmpty()) {
            return out;
        }
        long now = clock.getAsLong();
        store.getMany(ids.stream().map(id -> SESSION + id).toList()).forEach((k, v) -> {
            Session s = parse(v);
            if (s != null && !expired(s, now)) {
                out.put(k.substring(SESSION.length()), s);
            }
        });
        return out;
    }

    /**
     * Execution seconds {@code owner} used in the last minute, over all instances: per-minute counters, the previous
     * minute weighted by how much of it is still within the last 60 s.
     */
    double secondsUsed(String owner) {
        long now = clock.getAsLong();
        long bucket = now / 60_000;
        double frac = (now % 60_000) / 60_000.0;
        Map<String, String> v = store.getMany(List.of(USAGE + owner + ":" + bucket, USAGE + owner + ":" + (bucket - 1)));
        double cur = Double.parseDouble(v.getOrDefault(USAGE + owner + ":" + bucket, "0"));
        double prev = Double.parseDouble(v.getOrDefault(USAGE + owner + ":" + (bucket - 1), "0"));
        return cur + prev * (1 - frac);
    }

    /**
     * One execution in a container of {@code owner}, its logs cut at {@code max-output-chars} and its images at
     * {@code max-images}; a 429 when the key used its {@code sandbox-seconds-per-minute}. A timed-out execution ends the
     * container.
     */
    public CodeSandbox.ExecResult exec(String owner, String containerId, String code) {
        if (cfg.getSandboxSecondsPerMinute() > 0 && secondsUsed(owner) >= cfg.getSandboxSecondsPerMinute()) {
            throw new LlmRateLimitException("code_interpreter execution time of this API key is used up ("
                    + cfg.getSandboxSecondsPerMinute() + " s per minute); try again shortly", Duration.ofSeconds(60), null);
        }
        long start = clock.getAsLong();
        Session s = session(containerId);
        if (s != null) {
            touch(containerId, s);
        }
        CodeSandbox.ExecResult r = sandbox.exec(containerId, code, Duration.ofSeconds(cfg.getExecTimeoutSeconds()));
        long end = clock.getAsLong();
        store.increment(USAGE + owner + ":" + (end / 60_000), Math.max(0, end - start) / 1000.0, Duration.ofMinutes(3));
        s = session(containerId);
        if (s != null) {
            touch(containerId, s);
        }
        audit(containerId, owner, code, end - start, r);
        if (r.timedOut()) {
            destroy(containerId, "timed_out");
        } else if (r.ended()) {
            // the pod is gone (OOM kill ...): free it and its records now, not at the idle expiry
            destroy(containerId, "ended");
        }
        String logs = r.logs();
        if (logs.length() > cfg.getMaxOutputChars()) {
            logs = logs.substring(0, cfg.getMaxOutputChars()) + "\n[output truncated at " + cfg.getMaxOutputChars() + " characters]";
        }
        List<String> images = r.pngImages().size() > cfg.getMaxImages() ? r.pngImages().subList(0, cfg.getMaxImages()) : r.pngImages();
        List<CodeSandbox.FileInfo> files = r.files().size() > cfg.getMaxFiles() ? r.files().subList(0, cfg.getMaxFiles()) : r.files();
        if (!files.isEmpty() && !r.timedOut() && !r.ended()) {
            try {
                updateFiles(containerId, fs -> files.forEach(f -> register(fs, f.path(), f.bytes(), "assistant")));
            } catch (RuntimeException e) {
                LoggerFactory.getLogger(CodeInterpreterService.class).warn("code_interpreter files of {} not recorded: {}",
                        containerId, e.getMessage());
            }
        }
        return new CodeSandbox.ExecResult(logs, images, r.error(), r.timedOut(), files, r.ended());
    }

    /**
     * True the first time a container is charged (its {@code container-price}, as spend of the deployment that answered
     * the response using it), false afterwards: a container is paid once, by the first response that runs code in it,
     * whether it was created there or through {@code /v1/containers}. Atomic across instances.
     */
    public boolean charge(String id) {
        return store.compareAndSet(CHARGED + id, null, "1", Duration.ofSeconds(cfg.getMaxLifetimeSeconds() + 600L));
    }

    /** The live container {@code id} of {@code owner}; a {@link ContainerNotFoundException} otherwise. */
    public ContainerInfo info(String owner, String id) {
        Session s = session(id);
        if (s == null || !s.owner().equals(owner) || expired(s, clock.getAsLong())) {
            throw new ContainerNotFoundException(id);
        }
        return infoOf(id, s);
    }

    /** The live containers of {@code owner}, oldest first. */
    public List<ContainerInfo> list(String owner) {
        return liveSessions(index()).entrySet().stream().filter(e -> e.getValue().owner().equals(owner))
                .map(e -> infoOf(e.getKey(), e.getValue()))
                .sorted(java.util.Comparator.comparingLong(ContainerInfo::createdMs).thenComparing(ContainerInfo::id)).toList();
    }

    /** Destroys a live container of {@code owner}; a {@link ContainerNotFoundException} otherwise. */
    public void destroyOwned(String owner, String id) {
        info(owner, id);
        destroy(id, "deleted");
    }

    private ContainerInfo infoOf(String id, Session s) {
        return new ContainerInfo(id, s.name(), s.memory(), s.createdMs(), s.lastUsedMs(),
                s.idleSeconds() > 0 ? s.idleSeconds() : cfg.getIdleTimeoutSeconds());
    }

    /**
     * Copies a file into the container of {@code owner} at {@code /mnt/data/<filename>} (the file name only: folders
     * are dropped), replacing one at the same path. An IllegalArgumentException for a bad name or a file too large.
     */
    public ContainerFile addFile(String owner, String id, String filename, byte[] data) {
        Session s = session(id);
        info(owner, id);
        String name = filename == null ? "" : filename.substring(Math.max(filename.lastIndexOf('/'), filename.lastIndexOf('\\')) + 1).strip();
        if (name.isEmpty() || name.equals(".") || name.equals("..") || name.indexOf('\0') >= 0) {
            throw new IllegalArgumentException("a file name is required");
        }
        if (data.length > cfg.getMaxFileBytes()) {
            throw new IllegalArgumentException("the file is larger than " + cfg.getMaxFileBytes() + " bytes");
        }
        String path = DATA_DIR + "/" + name;
        sandbox.writeFile(id, path, data);
        touch(id, s);
        ContainerFile[] out = new ContainerFile[1];
        updateFiles(id, fs -> out[0] = register(fs, path, data.length, "user"));
        AUDIT.info("code_interpreter container={} owner={} event=file_added path={} bytes={}", id, owner, path, data.length);
        ContainerFile f = out[0];
        return new ContainerFile(f.id(), id, f.path(), f.bytes(), f.createdMs(), f.source());
    }

    /** The files of the container of {@code owner}, as the sandbox holds them now (new ones are the code's), oldest first. */
    public List<ContainerFile> files(String owner, String id) {
        info(owner, id);
        List<CodeSandbox.FileInfo> held = sandbox.listFiles(id);
        List<CodeSandbox.FileInfo> listed = held.size() > cfg.getMaxFiles() ? held.subList(0, cfg.getMaxFiles()) : held;
        List<ContainerFile> out = new java.util.ArrayList<>();
        updateFiles(id, fs -> {
            out.clear();
            java.util.Set<String> paths = new java.util.HashSet<>();
            for (CodeSandbox.FileInfo f : listed) {
                paths.add(f.path());
                register(fs, f.path(), f.bytes(), "assistant");
            }
            fs.values().removeIf(v -> !paths.contains(String.valueOf(v.get("p"))));
            fs.forEach((fid, v) -> out.add(fileOf(id, fid, v)));
        });
        out.sort(java.util.Comparator.comparingLong(ContainerFile::createdMs).thenComparing(ContainerFile::path));
        return out;
    }

    /** One file of the container of {@code owner}; a not-found exception for an unknown container or file. */
    public ContainerFile file(String owner, String id, String fileId) {
        info(owner, id);
        Map<String, Object> v = filesMap(id).get(fileId);
        if (v == null) {
            throw new ContainerFileNotFoundException(fileId);
        }
        return fileOf(id, fileId, v);
    }

    /** The bytes of a file of the container of {@code owner}; a not-found exception when it is gone. */
    public byte[] fileContent(String owner, String id, String fileId) {
        ContainerFile f = file(owner, id, fileId);
        byte[] data = sandbox.readFile(id, f.path());
        if (data == null) {
            updateFiles(id, fs -> fs.remove(fileId));
            throw new ContainerFileNotFoundException(fileId);
        }
        touch(id, session(id));
        return data;
    }

    /** Deletes a file of the container of {@code owner}. */
    public void deleteFile(String owner, String id, String fileId) {
        ContainerFile f = file(owner, id, fileId);
        sandbox.deleteFile(id, f.path());
        updateFiles(id, fs -> fs.remove(fileId));
        AUDIT.info("code_interpreter container={} owner={} event=file_deleted path={}", id, owner, f.path());
    }

    /** The recorded files of a container by path (no owner check: for the response that ran the code). */
    public Map<String, ContainerFile> filesByPath(String id) {
        Map<String, ContainerFile> out = new java.util.LinkedHashMap<>();
        filesMap(id).forEach((fid, v) -> out.put(String.valueOf(v.get("p")), fileOf(id, fid, v)));
        return out;
    }

    /** Records a file (path, size) in {@code fs}: the entry of its path is updated, else a new one is added. */
    private ContainerFile register(Map<String, Map<String, Object>> fs, String path, long bytes, String source) {
        for (var e : fs.entrySet()) {
            if (path.equals(e.getValue().get("p"))) {
                Map<String, Object> v = new java.util.LinkedHashMap<>(e.getValue());
                v.put("b", bytes);
                if ("user".equals(source)) {
                    v.put("s", source);
                }
                e.setValue(v);
                return fileOf(null, e.getKey(), v);
            }
        }
        String fid = "cfile_" + java.util.UUID.randomUUID().toString().replace("-", "");
        Map<String, Object> v = new java.util.LinkedHashMap<>();
        v.put("p", path);
        v.put("b", bytes);
        v.put("t", clock.getAsLong());
        v.put("s", source);
        fs.put(fid, v);
        return fileOf(null, fid, v);
    }

    private ContainerFile fileOf(String containerId, String fid, Map<String, Object> v) {
        return new ContainerFile(fid, containerId, String.valueOf(v.get("p")), ((Number) v.get("b")).longValue(),
                ((Number) v.get("t")).longValue(), String.valueOf(v.get("s")));
    }

    private Map<String, Map<String, Object>> filesMap(String id) {
        return index(store.get(FILES + id).orElse(null));
    }

    private void updateFiles(String id, java.util.function.Consumer<Map<String, Map<String, Object>>> change) {
        updateJson(FILES + id, change, Duration.ofSeconds(cfg.getMaxLifetimeSeconds() + 600L));
    }

    /**
     * The shell commands of one hosted {@code shell} call in a container of {@code owner}, each at most
     * {@code exec-timeout-seconds} (or {@code timeoutSeconds} when shorter), its streams cut at {@code maxOutput}
     * ({@code shell-max-output-chars} at most). Counts against the same per-minute execution seconds as {@code exec}. A
     * timed-out command is killed by the executor and does not end the container.
     */
    public CodeSandbox.ShellResult shell(String owner, String containerId, List<String> commands, int timeoutSeconds,
            int maxOutput) {
        if (cfg.getSandboxSecondsPerMinute() > 0 && secondsUsed(owner) >= cfg.getSandboxSecondsPerMinute()) {
            throw new LlmRateLimitException("code_interpreter execution time of this API key is used up ("
                    + cfg.getSandboxSecondsPerMinute() + " s per minute); try again shortly", Duration.ofSeconds(60), null);
        }
        List<String> cmds = commands.size() > cfg.getShellMaxCommands() ? commands.subList(0, cfg.getShellMaxCommands()) : commands;
        int timeout = Math.max(1, Math.min(timeoutSeconds, cfg.getExecTimeoutSeconds()));
        int limit = Math.max(0, Math.min(maxOutput, cfg.getShellMaxOutputChars()));
        long start = clock.getAsLong();
        Session s = session(containerId);
        if (s != null) {
            touch(containerId, s);
        }
        CodeSandbox.ShellResult sr;
        try {
            sr = sandbox.shell(containerId, cmds, Duration.ofSeconds(timeout), limit);
        } catch (CodeSandbox.ContainerEndedException e) {
            long ms = clock.getAsLong() - start;
            store.increment(USAGE + owner + ":" + (clock.getAsLong() / 60_000), Math.max(0, ms) / 1000.0, Duration.ofMinutes(3));
            destroy(containerId, "ended");
            throw e;
        }
        long end = clock.getAsLong();
        store.increment(USAGE + owner + ":" + (end / 60_000), Math.max(0, end - start) / 1000.0, Duration.ofMinutes(3));
        s = session(containerId);
        if (s != null) {
            touch(containerId, s);
        }
        String joined = String.join("\n", cmds);
        AUDIT.info("code_interpreter container={} owner={} event=shell commands={} chars={} sha256={} duration_ms={} exit_codes={}{}",
                containerId, owner, cmds.size(), joined.length(), sha256(joined), end - start,
                sr.commands().stream().map(c -> c.timedOut() ? "timeout" : String.valueOf(c.exitCode())).toList(),
                cfg.isLogCode() ? " commands_text=" + joined : "");
        List<CodeSandbox.FileInfo> files = sr.files().size() > cfg.getMaxFiles() ? sr.files().subList(0, cfg.getMaxFiles()) : sr.files();
        if (!files.isEmpty()) {
            try {
                updateFiles(containerId, fs -> files.forEach(f -> register(fs, f.path(), f.bytes(), "assistant")));
            } catch (RuntimeException e) {
                LoggerFactory.getLogger(CodeInterpreterService.class).warn("shell files of {} not recorded: {}", containerId, e.getMessage());
            }
        }
        return new CodeSandbox.ShellResult(sr.commands(), files);
    }

    /** The number of commands a hosted shell call runs at most. */
    public int shellMaxCommands() {
        return cfg.getShellMaxCommands();
    }

    /** Backwards-compatible execution for the anonymous owner. */
    public CodeSandbox.ExecResult exec(String containerId, String code) {
        return exec(ANONYMOUS, containerId, code);
    }

    private void audit(String id, String owner, String code, long ms, CodeSandbox.ExecResult r) {
        String outcome = r.timedOut() ? "timed_out" : r.ended() ? "ended" : r.error() != null && !r.error().isBlank() ? "error" : "ok";
        if (cfg.isLogCode()) {
            AUDIT.info("code_interpreter container={} owner={} event=exec code_chars={} code_sha256={} duration_ms={} outcome={} code={}",
                    id, owner, code.length(), sha256(code), ms, outcome, code);
        } else {
            AUDIT.info("code_interpreter container={} owner={} event=exec code_chars={} code_sha256={} duration_ms={} outcome={}",
                    id, owner, code.length(), sha256(code), ms, outcome);
        }
    }

    public void destroy(String containerId) {
        destroy(containerId, "destroyed");
    }

    private void destroy(String containerId, String why) {
        Session s = session(containerId);
        store.delete(SESSION + containerId);
        store.delete(FILES + containerId);
        store.delete(CHARGED + containerId);
        updateIndex(ix -> ix.remove(containerId));
        try {
            sandbox.destroy(containerId);
        } finally {
            AUDIT.info("code_interpreter container={} owner={} event={}", containerId, s == null ? "-" : s.owner(), why);
        }
    }

    private boolean expired(Session s, long now) {
        return now - s.lastUsedMs() >= (s.idleSeconds() > 0 ? s.idleSeconds() : cfg.getIdleTimeoutSeconds()) * 1000L
                || now - s.createdMs() >= cfg.getMaxLifetimeSeconds() * 1000L;
    }

    /**
     * Destroys the idle and too old containers (of every instance: the index is shared), drops reservations of creations
     * that died, and deletes the backend's containers the store does not know once they are older than
     * {@link #ORPHAN_MS} (left by a crashed instance, or by one with its own in-memory store). Returns how many were
     * destroyed.
     */
    public int reap() {
        long now = clock.getAsLong();
        Map<String, Map<String, Object>> ix = index();
        Map<String, Session> live = liveSessions(ix);
        int n = 0;
        for (var e : ix.entrySet()) {
            String id = e.getKey();
            if (Boolean.TRUE.equals(e.getValue().get("p"))) {
                if (now - ((Number) e.getValue().get("t")).longValue() >= ORPHAN_MS) {
                    updateIndex(x -> x.remove(id));
                }
            } else if (!live.containsKey(id)) {
                Session s = session(id);
                destroy(id, s != null && now - s.createdMs() >= cfg.getMaxLifetimeSeconds() * 1000L ? "expired_lifetime"
                        : "expired_idle");
                n++;
            }
        }
        List<CodeSandbox.Listed> running = sandbox.list();
        if (running != null) {
            Map<String, Map<String, Object>> known = index();
            for (CodeSandbox.Listed l : running) {
                if (!known.containsKey(l.id()) && now - l.created().toEpochMilli() >= ORPHAN_MS) {
                    sandbox.destroy(l.id());
                    AUDIT.info("code_interpreter container={} owner=- event=orphan_deleted", l.id());
                    n++;
                }
            }
        }
        return n;
    }

    private void reapQuietly() {
        try {
            reap();
        } catch (RuntimeException e) {
            LoggerFactory.getLogger(CodeInterpreterService.class).warn("code_interpreter expiry failed: {}", e.getMessage());
        }
    }

    /** Live containers of all instances (for tests and metrics). */
    public int liveContainers() {
        return liveSessions(index()).size();
    }

    /**
     * Stops the expiry. Containers are left running: another instance sharing the store keeps serving them, and an
     * instance with its own store deletes them as orphans after its restart.
     */
    @PreDestroy
    public void shutdown() {
        if (reaper != null) {
            reaper.shutdownNow();
        }
    }

    private Session session(String id) {
        return id == null ? null : store.get(SESSION + id).map(CodeInterpreterService::parse).orElse(null);
    }

    private void touch(String id, Session s) {
        if (s != null) {
            writeSession(id, new Session(s.owner(), s.memory(), s.createdMs(), clock.getAsLong(), s.name(), s.idleSeconds()));
        }
    }

    /** Kept in the store a little past the lifetime (garbage only: expiry is decided on the stored times). */
    private void writeSession(String id, Session s) {
        try {
            store.set(SESSION + id, JSON.writeValueAsString(Map.of("o", s.owner(), "m", s.memory(), "t", s.createdMs(),
                    "u", s.lastUsedMs(), "n", s.name(), "i", s.idleSeconds())), Duration.ofSeconds(cfg.getMaxLifetimeSeconds() + 600L));
        } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
            throw new IllegalStateException(e);
        }
    }

    private static Session parse(String v) {
        try {
            var n = JSON.readTree(v);
            return new Session(n.path("o").asText(), n.path("m").asText(), n.path("t").asLong(), n.path("u").asLong(),
                    n.path("n").asText(""), n.path("i").asInt(0));
        } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
            return null;
        }
    }

    private Map<String, Map<String, Object>> index() {
        return index(store.get(INDEX).orElse(null));
    }

    /** Applies {@code change} to the index with compare-and-set, retrying when another instance wrote in between. */
    private void updateIndex(java.util.function.Consumer<Map<String, Map<String, Object>>> change) {
        updateJson(INDEX, change, null);
    }

    /** Applies {@code change} to the JSON map at {@code key} with compare-and-set, retrying on concurrent writes. */
    private void updateJson(String key, java.util.function.Consumer<Map<String, Map<String, Object>>> change, Duration ttl) {
        for (int attempt = 0; attempt < 100; attempt++) {
            String before = store.get(key).orElse(null);
            Map<String, Map<String, Object>> ix = index(before);
            change.accept(ix);
            try {
                String after = JSON.writeValueAsString(ix);
                if (after.equals(before) || store.compareAndSet(key, before, after, ttl)) {
                    return;
                }
            } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
                throw new IllegalStateException(e);
            }
        }
        throw new IllegalStateException("code_interpreter " + key + ": too much contention");
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Map<String, Object>> index(String v) {
        if (v == null) {
            return new java.util.LinkedHashMap<>();
        }
        try {
            return (Map<String, Map<String, Object>>) JSON.readValue(v, java.util.LinkedHashMap.class);
        } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
            return new java.util.LinkedHashMap<>();
        }
    }

    static String sha256(String s) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(s.getBytes(StandardCharsets.UTF_8)));
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
