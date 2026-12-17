package com.llmate.codeinterpreter;

import com.llmate.config.LlmateProperties;
import java.time.Duration;
import java.util.List;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Service;

/**
 * The {@code code_interpreter} emulation's access to the configured {@link CodeSandbox} ({@code llmate.code-interpreter.*}):
 * picks the backend, caps the memory a request may ask for, and bounds what an execution returns (timeout, output
 * characters, images). Exists only with {@code llmate.code-interpreter.enabled=true}; a missing backend fails the startup.
 */
@Service
@ConditionalOnProperty(name = "llmate.code-interpreter.enabled", havingValue = "true")
public class CodeInterpreterService {

    /** The memory limits of the OpenAI container API, smallest first. */
    public static final List<String> MEMORY_LIMITS = List.of("1g", "4g", "16g", "64g");

    private final LlmateProperties.CodeInterpreterConfig cfg;
    private final CodeSandbox sandbox;

    public CodeInterpreterService(LlmateProperties props, List<CodeSandbox> sandboxes) {
        this.cfg = props.getCodeInterpreter();
        String backend = cfg.getBackend();
        this.sandbox = sandboxes.stream().filter(s -> s.name().equals(backend)).findFirst()
                .orElseThrow(() -> new IllegalStateException("llmate.code-interpreter.enabled=true but no sandbox backend named '"
                        + backend + "' (llmate.code-interpreter.backend); available: "
                        + sandboxes.stream().map(CodeSandbox::name).toList()));
        if (!MEMORY_LIMITS.contains(cfg.getMaxMemory())) {
            throw new IllegalStateException("llmate.code-interpreter.max-memory must be one of " + MEMORY_LIMITS);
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

    public String create(String memoryLimit) {
        return sandbox.create(memoryLimit == null ? MEMORY_LIMITS.get(0) : memoryLimit);
    }

    /** One execution, its logs cut at {@code max-output-chars} and its images at {@code max-images}. */
    public CodeSandbox.ExecResult exec(String containerId, String code) {
        CodeSandbox.ExecResult r = sandbox.exec(containerId, code, Duration.ofSeconds(cfg.getExecTimeoutSeconds()));
        String logs = r.logs();
        if (logs.length() > cfg.getMaxOutputChars()) {
            logs = logs.substring(0, cfg.getMaxOutputChars()) + "\n[output truncated at " + cfg.getMaxOutputChars() + " characters]";
        }
        List<String> images = r.pngImages().size() > cfg.getMaxImages() ? r.pngImages().subList(0, cfg.getMaxImages()) : r.pngImages();
        return new CodeSandbox.ExecResult(logs, images, r.error(), r.timedOut());
    }

    public void destroy(String containerId) {
        sandbox.destroy(containerId);
    }
}
