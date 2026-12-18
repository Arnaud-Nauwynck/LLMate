package com.llmate.programs;

import java.util.List;

/**
 * Runs the JavaScript of {@code programmatic_tool_calling} (LLMate_work-3lh.19): the code is the body of an async function
 * that calls the request's tools as {@code await tools.<name>(args)} and returns its result. The server keeps no program
 * state: a run starts from the beginning each time and replays the {@linkplain Call calls already answered} (in the order
 * the program made them) until the first call without an answer, where the program stops and the pending calls are returned.
 */
public interface ProgramRunner {

    /** Runs the program, answering its first {@code answered.size()} tool calls from {@code answered}. */
    default Outcome run(String code, List<Call> answered, Limits limits) {
        return run(code, answered, limits, null);
    }

    /**
     * As above; {@code inline} answers calls the server runs itself (hosted tools): given the tool name and its JSON arguments
     * it returns the result, or null when the tool is not one of them. Those calls are not in the replay log.
     */
    Outcome run(String code, List<Call> answered, Limits limits, java.util.function.BiFunction<String, String, String> inline);

    /** A tool call of the program: the tool, its arguments as JSON, and its result (JSON or plain text). */
    record Call(String name, String arguments, String result) { }

    /** A tool call the program made that has no answer yet. */
    record Pending(int index, String name, String arguments) { }

    /**
     * Bounds of one run. {@code clockMillis} is the fixed value of {@code Date.now()}, so that a replay sees what the first
     * run saw; {@code Math.random()} is seeded from the code.
     */
    record Limits(long maxRunMillis, long maxStatements, int maxToolCalls, int maxLogChars, int maxResultChars, long clockMillis) {
        public static Limits defaults(long clockMillis) {
            return new Limits(5_000, 10_000_000L, 50, 16_000, 1_000_000, clockMillis);
        }
    }

    enum FailureKind { ERROR, TIMEOUT, LIMIT, REPLAY_MISMATCH }

    sealed interface Outcome permits Finished, Suspended, Failed { }

    /** The program returned: its result as text (strings as they are, other values as JSON) and what it logged. */
    record Finished(String result, String logs) implements Outcome { }

    /** The program waits for the {@code pending} calls (all those made before it blocked, e.g. by {@code Promise.all}). */
    record Suspended(List<Pending> pending, String logs) implements Outcome {
        public Suspended {
            pending = List.copyOf(pending);
        }
    }

    /** The program threw, ran too long, used too many statements or tool calls, or does not match the answered calls. */
    record Failed(FailureKind kind, String message, String logs) implements Outcome { }
}
