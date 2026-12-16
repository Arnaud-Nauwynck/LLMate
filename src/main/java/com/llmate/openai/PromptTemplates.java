package com.llmate.openai;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Stored prompt templates of the Responses API ({@code prompt: {id, version, variables}}): a registry of texts with
 * {@code {{name}}} placeholders, by id and version. {@link #expand} replaces the {@code prompt} of a request that names a
 * registered template by a system message; an id the registry does not know is left to a wire deployment.
 */
final class PromptTemplates {

    private static final Pattern VAR = Pattern.compile("\\{\\{\\s*([A-Za-z0-9_.-]+)\\s*}}");

    private final Map<String, Map<String, String>> templates;

    PromptTemplates(Map<String, Map<String, String>> templates) {
        this.templates = templates == null ? Map.of() : templates;
    }

    @SuppressWarnings("unchecked")
    Map<String, Object> expand(Map<String, Object> body) {
        if (!(body.get("prompt") instanceof Map<?, ?> p) || !(p.get("id") instanceof String id) || !templates.containsKey(id)) {
            return body;
        }
        Map<String, String> versions = templates.get(id);
        String version = p.get("version") instanceof String v && !v.isBlank() ? v : null;
        String text = version != null ? versions.get(version) : versions.containsKey("latest") ? versions.get("latest")
                : versions.isEmpty() ? null : new TreeMap<>(versions).lastEntry().getValue();
        if (text == null) {
            throw new OpenAiController.OpenAiBadRequest("prompt '" + id + "' has no version '" + version + "'", "prompt",
                    "invalid_value");
        }
        Map<String, Object> vars = p.get("variables") instanceof Map<?, ?> m ? (Map<String, Object>) m : Map.of();
        List<Map<String, Object>> extraParts = new ArrayList<>();
        Matcher m = VAR.matcher(text);
        StringBuilder out = new StringBuilder();
        while (m.find()) {
            String name = m.group(1);
            if (!vars.containsKey(name)) {
                throw new OpenAiController.OpenAiBadRequest("prompt '" + id + "' needs the variable '" + name + "'", "prompt",
                        "missing_required_parameter");
            }
            Object value = vars.get(name);
            String replacement;
            if (value instanceof Map<?, ?> part && "input_text".equals(part.get("type"))) {
                replacement = String.valueOf(part.get("text"));
            } else if (value instanceof Map<?, ?> part
                    && ("input_image".equals(part.get("type")) || "input_file".equals(part.get("type")))) {
                extraParts.add((Map<String, Object>) part); // a picture or file rides in a user message after the text
                replacement = "[" + name + "]";
            } else {
                replacement = String.valueOf(value);
            }
            m.appendReplacement(out, Matcher.quoteReplacement(replacement));
        }
        m.appendTail(out);

        List<Object> input = new ArrayList<>();
        input.add(Map.of("role", "system", "content", out.toString()));
        if (!extraParts.isEmpty()) {
            input.add(Map.of("role", "user", "content", new ArrayList<Object>(extraParts)));
        }
        Object original = body.get("input");
        if (original instanceof String s) {
            input.add(Map.of("role", "user", "content", s));
        } else if (original instanceof List<?> l) {
            input.addAll(l);
        }
        Map<String, Object> expanded = new LinkedHashMap<>(body);
        expanded.remove("prompt");
        expanded.put("input", input);
        return expanded;
    }
}
