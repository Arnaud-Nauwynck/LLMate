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
     * The containers the backend runs, also those another LLMate instance created (orphans are deleted by the expiry);
     * null when the backend cannot list them.
     */
    default List<Listed> list() {
        return null;
    }

    /** A container the backend runs and when it was created. */
    record Listed(String id, java.time.Instant created) { }

    /** The files under {@code /mnt/data} of a container. */
    default List<FileInfo> listFiles(String containerId) {
        throw new UnsupportedOperationException("the " + name() + " sandbox has no file access");
    }

    /** Writes a file ({@code path} under {@code /mnt/data}), creating its folders; replaces an existing one. */
    default void writeFile(String containerId, String path, byte[] data) {
        throw new UnsupportedOperationException("the " + name() + " sandbox has no file access");
    }

    /** The bytes of a file under {@code /mnt/data}, or null when there is none. */
    default byte[] readFile(String containerId, String path) {
        throw new UnsupportedOperationException("the " + name() + " sandbox has no file access");
    }

    /** Deletes a file under {@code /mnt/data}; a missing one is ignored. */
    default void deleteFile(String containerId, String path) {
        throw new UnsupportedOperationException("the " + name() + " sandbox has no file access");
    }

    /** A file of a container: its absolute path and size. */
    record FileInfo(String path, long bytes) { }

    /**
     * The outcome of one execution: the combined stdout/stderr, the images the code displayed (PNG, base64), the error
     * (exception text) when it failed, whether it was stopped by the timeout, and the files under {@code /mnt/data} it
     * created or changed.
     */
    record ExecResult(String logs, List<String> pngImages, String error, boolean timedOut, List<FileInfo> files) {
        public ExecResult {
            logs = logs == null ? "" : logs;
            pngImages = pngImages == null ? List.of() : List.copyOf(pngImages);
            files = files == null ? List.of() : List.copyOf(files);
        }

        public ExecResult(String logs, List<String> pngImages, String error, boolean timedOut) {
            this(logs, pngImages, error, timedOut, List.of());
        }
    }
}
