package com.llmate.openai;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.programs.ProgramRunner;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Pure helpers of the {@code programmatic_tool_calling} bridge on {@code /v1/responses} (LLMate_work-3lh.19): the chat
 * function standing for the tool, the tools a program may call, and the reading of {@code program} items the client sends back.
 */
final class ProgramBridge {

    static final String TOOL = "programmatic_tool_calling";
    /** The chat function a model calls to write a program. */
    static final String FN = "run_program";
    /** {@code Date.now()} of every program run: fixed, so a replay sees what the first run saw. */
    static final long CLOCK = 1_735_689_600_000L;

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private ProgramBridge() { }

    static boolean hasTool(Map<String, Object> body) {
        return body.get("tools") instanceof List<?> l && l.stream().anyMatch(t -> t instanceof Map<?, ?> m && TOOL.equals(m.get("type")));
    }

    /** {@code allowed_callers} of a tool lists {@code caller}; an absent list means {@code direct} only. */
    static boolean allowsCaller(Map<?, ?> tool, String caller) {
        return tool.get("allowed_callers") instanceof List<?> l ? l.contains(caller) : "direct".equals(caller);
    }

    /** The function tools a program may call (their {@code allowed_callers} has {@code programmatic}), by name. */
    @SuppressWarnings("unchecked")
    static Map<String, Map<String, Object>> programTools(Map<String, Object> body) {
        Map<String, Map<String, Object>> out = new LinkedHashMap<>();
        if (body.get("tools") instanceof List<?> tools) {
            for (Object o : tools) {
                if (o instanceof Map<?, ?> t && "function".equals(t.get("type")) && t.get("name") instanceof String n
                        && allowsCaller(t, "programmatic")) {
                    out.put(n, (Map<String, Object>) t);
                }
            }
        }
        return out;
    }

    /** The chat function {@code run_program(code)}; its description tells the model the tools the program can call. */
    static Map<String, Object> function(Map<String, Object> body) {
        StringBuilder d = new StringBuilder("Write a JavaScript program that calls tools and combines their results. The code is the body"
                + " of an async function: call the tools as `await tools.<name>(args)` (args an object, the result the tool's output),"
                + " use Promise.all to call several at once, and `return` the final value (it is the result you get back)."
                + " console.log is captured. The program has no other input or output: no network, files, timers or imports.");
        boolean image = OpenAiResponsesController.hasImageGeneration(body);
        boolean code = OpenAiResponsesController.hasCodeInterpreter(body);
        boolean shell = OpenAiResponsesController.hasHostedShell(body);
        boolean search = OpenAiResponsesController.hasServerToolSearch(body);
        Map<String, Map<String, Object>> tools = programTools(body);
        if (tools.isEmpty() && !image && !code && !shell && !search && !OpenAiResponsesController.hasWebSearch(body)) {
            d.append(" No tool is available to programs in this request.");
        } else {
            d.append(" Tools:");
            if (OpenAiResponsesController.hasWebSearch(body)) {
                d.append("\n- tools.web_search({query: string}): search the web; the result is text with the sources found.");
            }
            if (image) {
                d.append("\n- tools.image_generation({prompt: string}): draw an image; it is shown to the user, the result only says it was drawn.");
            }
            if (code) {
                d.append("\n- tools.code_interpreter({code: string}): run Python in a sandbox (no network); files in /mnt/data persist"
                        + " between calls; the result is the printed output or the error.");
            }
            if (shell) {
                d.append("\n- tools.shell({commands: string[]}): run shell commands in the sandbox (shared with code_interpreter);"
                        + " the result is each command's output and exit code.");
            }
            if (search) {
                d.append("\n- tools.tool_search({query: string}): find tools among the deferred ones; the result lists them.");
            }
            for (Map<String, Object> t : tools.values()) {
                d.append("\n- tools.").append(t.get("name")).append("(args)");
                if (t.get("description") instanceof String s && !s.isBlank()) {
                    d.append(": ").append(s);
                }
                if (t.get("parameters") != null) {
                    try {
                        d.append(" Parameters (JSON schema): ").append(MAPPER.writeValueAsString(t.get("parameters")));
                    } catch (Exception e) {
                        // the description goes without the schema
                    }
                }
            }
        }
        Map<String, Object> fn = new LinkedHashMap<>();
        fn.put("name", FN);
        fn.put("description", d.toString());
        fn.put("parameters", Map.of("type", "object", "properties",
                Map.of("code", Map.of("type", "string", "description", "The JavaScript program.")), "required", List.of("code")));
        return Map.of("type", "function", "function", fn);
    }

    /** The hosted image tool a program calls as {@code tools.image_generation({prompt})}. */
    static final String IMAGE_TOOL = "image_generation";

    /** The hosted code tool a program calls as {@code tools.code_interpreter({code})}. */
    static final String CODE_TOOL = "code_interpreter";

    static final String SHELL_TOOL = "shell";
    static final String SEARCH_TOOL = "tool_search";

    /** The tool a hosted call item of a program stands for, or null when the item is not one. */
    static String hostedName(Map<?, ?> item) {
        return switch (String.valueOf(item.get("type"))) {
            case "image_generation_call" -> IMAGE_TOOL;
            case "code_interpreter_call" -> CODE_TOOL;
            case "shell_call" -> SHELL_TOOL;
            case "tool_search_call" -> SEARCH_TOOL;
            default -> null;
        };
    }

    /**
     * What the program reads of a hosted call it made: a line about the picture (never its base64), or the output text of
     * the code; the error of a failed call.
     */
    static String hostedResult(Map<?, ?> item) {
        if ("failed".equals(item.get("status"))) {
            return item.get("error") == null ? "Error: the call failed." : String.valueOf(item.get("error"));
        }
        if (!IMAGE_TOOL.equals(hostedName(item))) {
            return item.get("output_text") == null ? "(no output)" : String.valueOf(item.get("output_text"));
        }
        return "Image generated (" + item.get("size") + ", " + item.get("output_format") + ") and shown to the user.";
    }

    static boolean isInnerCall(Map<?, ?> item) {
        return item.get("caller") instanceof Map<?, ?> c && "program".equals(c.get("type"));
    }

    static String callerId(Map<?, ?> item) {
        return item.get("caller") instanceof Map<?, ?> c && c.get("caller_id") != null ? String.valueOf(c.get("caller_id")) : null;
    }

    static Map<String, Object> caller(String programCallId) {
        return Map.of("type", "program", "caller_id", programCallId);
    }

    /** The {@code code} argument of a model's {@code run_program} call (null when the arguments hold none). */
    static String codeOf(String arguments) {
        try {
            Object c = MAPPER.readValue(arguments == null || arguments.isBlank() ? "{}" : arguments, Map.class).get("code");
            return c instanceof String s ? s : null;
        } catch (Exception e) {
            return null;
        }
    }

    static String argumentsOf(String code) {
        try {
            return MAPPER.writeValueAsString(Map.of("code", code));
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    /**
     * Items as a chat model reads them: a {@code program} is the model's {@code run_program} call and its
     * {@code program_output} the result; the calls the program made and their outputs are the program's own business.
     */
    static List<Map<String, Object>> forChat(List<Map<String, Object>> items) {
        return forChat(items, items);
    }

    /** As above for {@code items} that are part of {@code turn}: the calls a program made are known from the whole turn. */
    static List<Map<String, Object>> forChat(List<Map<String, Object>> items, List<Map<String, Object>> turn) {
        Set<String> inner = new LinkedHashSet<>();
        for (Map<String, Object> it : turn) {
            if (isInnerCall(it) && it.get("call_id") != null) {
                inner.add(String.valueOf(it.get("call_id")));
            }
        }
        List<Map<String, Object>> out = new ArrayList<>();
        for (Map<String, Object> it : items) {
            String type = String.valueOf(it.get("type"));
            if (isInnerCall(it)) {
                continue;
            }
            if (("function_call_output".equals(type) || "custom_tool_call_output".equals(type)) && inner.contains(String.valueOf(it.get("call_id")))) {
                continue;
            }
            if ("program".equals(type)) {
                Map<String, Object> call = new LinkedHashMap<>();
                call.put("type", "function_call");
                call.put("call_id", it.get("call_id"));
                call.put("name", FN);
                call.put("arguments", argumentsOf(String.valueOf(it.get("code"))));
                out.add(call);
            } else if ("program_output".equals(type)) {
                Map<String, Object> res = new LinkedHashMap<>();
                res.put("type", "function_call_output");
                res.put("call_id", it.get("call_id"));
                res.put("output", it.get("result") == null ? "" : String.valueOf(it.get("result")));
                out.add(res);
            } else {
                out.add(it);
            }
        }
        return out;
    }

    /** A program the turn started and has not ended: its item and the calls it made, in order, with the outputs the client gave. */
    record OpenProgram(Map<String, Object> program, List<Map<String, Object>> calls, List<ProgramRunner.Call> answered) { }

    /** The programs of {@code items} (oldest first) that have no {@code program_output}. */
    static List<OpenProgram> openPrograms(List<Map<String, Object>> items) {
        Map<String, Map<String, Object>> programs = new LinkedHashMap<>();
        Set<String> ended = new LinkedHashSet<>();
        Map<String, Map<String, Object>> outputs = new LinkedHashMap<>();
        for (Map<String, Object> it : items) {
            String type = String.valueOf(it.get("type"));
            if ("program".equals(type) && it.get("call_id") != null) {
                programs.put(String.valueOf(it.get("call_id")), it);
            } else if ("program_output".equals(type)) {
                ended.add(String.valueOf(it.get("call_id")));
            } else if ("function_call_output".equals(type) || "custom_tool_call_output".equals(type)) {
                outputs.put(String.valueOf(it.get("call_id")), it);
            }
        }
        List<OpenProgram> open = new ArrayList<>();
        for (Map.Entry<String, Map<String, Object>> p : programs.entrySet()) {
            if (ended.contains(p.getKey())) {
                continue;
            }
            List<Map<String, Object>> calls = new ArrayList<>();
            for (Map<String, Object> it : items) {
                if (("function_call".equals(it.get("type")) || hostedName(it) != null) && isInnerCall(it) && p.getKey().equals(callerId(it))) {
                    calls.add(it);
                }
            }
            List<ProgramRunner.Call> answered = new ArrayList<>();
            for (Map<String, Object> c : calls) {
                if (hostedName(c) != null) {
                    // a hosted call carries its own result
                    answered.add(new ProgramRunner.Call(hostedName(c), c.get("arguments") == null ? "null" : String.valueOf(c.get("arguments")),
                            hostedResult(c)));
                    continue;
                }
                Map<String, Object> out = outputs.get(String.valueOf(c.get("call_id")));
                if (out == null) {
                    break;
                }
                answered.add(new ProgramRunner.Call(String.valueOf(c.get("name")),
                        c.get("arguments") == null ? "null" : String.valueOf(c.get("arguments")), outputText(out.get("output"))));
            }
            open.add(new OpenProgram(p.getValue(), calls, answered));
        }
        return open;
    }

    private static String outputText(Object output) {
        if (output instanceof List<?> parts) {
            StringBuilder sb = new StringBuilder();
            for (Object p : parts) {
                if (p instanceof Map<?, ?> m && m.get("text") != null) {
                    sb.append(m.get("text"));
                }
            }
            return sb.toString();
        }
        return output == null ? "" : String.valueOf(output);
    }
}
