package com.llmate.codeinterpreter;

import java.time.Duration;
import java.util.List;

/**
 * Where the {@code code_interpreter} tool runs code: an isolated container outside the LLMate process (security design
 * of LLMate_work-3lh.5: user-space kernel isolation, non-root, read-only root fs, no egress, no LLMate secret inside).
 * A container keeps its state (variables, files in {@code /mnt/data}) between executions until it is destroyed.
 */
public interface CodeSandbox {

    /** Backend name matched against {@code llmate.code-interpreter.backend}. */
    String name();

    /** Starts a container with a memory limit ({@code 1g}, {@code 4g}, {@code 16g} or {@code 64g}); returns its id. */
    String create(String memoryLimit);

    /** Runs Python code in the container, stopping it after {@code timeout}. */
    ExecResult exec(String containerId, String code, Duration timeout);

    /** Stops the container and drops its data. Unknown ids are ignored. */
    void destroy(String containerId);

    /**
     * The outcome of one execution: the combined stdout/stderr, the images the code displayed (PNG, base64), the error
     * (exception text) when it failed, and whether it was stopped by the timeout.
     */
    record ExecResult(String logs, List<String> pngImages, String error, boolean timedOut) {
        public ExecResult {
            logs = logs == null ? "" : logs;
            pngImages = pngImages == null ? List.of() : List.copyOf(pngImages);
        }
    }
}
