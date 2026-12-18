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

    /**
     * Runs shell commands one after the other, each as its own {@code /bin/sh -c} in {@code /mnt/data} (no state between
     * them but the files), each stopped after {@code timeout} with its output cut at {@code maxOutput} characters per stream.
     */
    default ShellResult shell(String containerId, List<String> commands, Duration timeout, int maxOutput) {
        throw new UnsupportedOperationException("the " + name() + " sandbox has no shell");
    }

    /** The commands' outcomes, and the files under {@code /mnt/data} they created or changed. */
    record ShellResult(List<CommandResult> commands, List<FileInfo> files) {
        public ShellResult {
            commands = commands == null ? List.of() : List.copyOf(commands);
            files = files == null ? List.of() : List.copyOf(files);
        }
    }

    /** The outcome of one shell command: its output streams, its exit code (null when it timed out) and the timeout flag. */
    record CommandResult(String stdout, String stderr, Integer exitCode, boolean timedOut) {
        public CommandResult {
            stdout = stdout == null ? "" : stdout;
            stderr = stderr == null ? "" : stderr;
        }
    }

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
     * (exception text) when it failed, whether it was stopped by the timeout, the files under {@code /mnt/data} it
     * created or changed, and whether the container itself ended (OOM kill ...): it is then gone, with its state.
     */
    record ExecResult(String logs, List<String> pngImages, String error, boolean timedOut, List<FileInfo> files, boolean ended) {
        public ExecResult {
            logs = logs == null ? "" : logs;
            pngImages = pngImages == null ? List.of() : List.copyOf(pngImages);
            files = files == null ? List.of() : List.copyOf(files);
        }

        public ExecResult(String logs, List<String> pngImages, String error, boolean timedOut, List<FileInfo> files) {
            this(logs, pngImages, error, timedOut, files, false);
        }

        public ExecResult(String logs, List<String> pngImages, String error, boolean timedOut) {
            this(logs, pngImages, error, timedOut, List.of(), false);
        }

        /** The container ended while running the code: {@code why} says how. */
        public static ExecResult ended(String why) {
            return new ExecResult("", List.of(), why, false, List.of(), true);
        }
    }

    /** A shell call found its container ended (OOM kill ...): the container is gone, with its state. */
    final class ContainerEndedException extends IllegalStateException {
        public ContainerEndedException(String message, Throwable cause) {
            super(message, cause);
        }
    }
}
