package com.llmate.openai;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Test helper: the official request and response examples of an OpenAI operation, read from the
 * {@code x-oaiMeta.examples} of the OpenAPI specs in {@code src/test/resources/openai-spec/{api}/openapi.json}
 * (copies of openai-openapi master, MIT). Endpoint tests replay these examples to check the wire shape.
 *
 * <p>When the specs are not copied, {@link #available()} is false; tests should skip themselves then.
 */
public final class OpenApiExamples {

    /**
     * One field of a multipart ({@code -F}) request example. {@code file} is true for an {@code @path} upload; its
     * {@code value} is then the file's path, which the caller replaces by its own bytes.
     */
    public record FormField(String name, String value, boolean file) { }

    /**
     * One documented example: the request body from the example's curl command, the response JSON, and for a multipart
     * request (no {@code -d} body) its {@code -F} fields; {@code request} is empty then.
     */
    public record Example(String title, Map<String, Object> request, String responseText, List<FormField> formFields) {
        /** The documented response, parsed (throws if the example is not a JSON body, e.g. an SSE stream). */
        public Map<String, Object> response() {
            return parse(responseText);
        }
    }

    /** The APIs whose specs are copied into the test resources. Add one here (and its folder) to use more. */
    private static final List<String> APIS = List.of("chat", "embeddings", "models", "moderations", "images", "completions",
            "audio", "responses", "conversations");

    private static final ObjectMapper JSON = new ObjectMapper();
    private static final Map<String, JsonNode> OPERATIONS = new LinkedHashMap<>();
    private static final Map<String, JsonNode> SCHEMAS = new LinkedHashMap<>();

    static {
        loadSpecs();
    }

    private OpenApiExamples() {}

    /** True when at least one spec was found on the classpath. */
    public static boolean available() {
        return !OPERATIONS.isEmpty();
    }

    /**
     * The documented 200 response schema of an operation, as alternatives: one schema, or the members of a
     * {@code oneOf}. {@code $ref}s to {@code components/schemas} are resolved (one level, the usual case).
     */
    public static List<JsonNode> responseSchemas(String operationId) {
        JsonNode schema = operation(operationId).path("responses").path("200")
                .path("content").path("application/json").path("schema");
        List<JsonNode> out = new ArrayList<>();
        if (schema.has("oneOf")) {
            schema.path("oneOf").forEach(alt -> out.add(resolve(alt)));
        } else {
            out.add(resolve(schema));
        }
        return Collections.unmodifiableList(out);
    }

    /** Follows a {@code $ref} into {@code components/schemas}; any other node is returned as is. */
    public static JsonNode resolve(JsonNode node) {
        String ref = node.path("$ref").asText("");
        if (ref.isEmpty()) {
            return node;
        }
        String name = ref.substring(ref.lastIndexOf('/') + 1);
        JsonNode target = SCHEMAS.get(name);
        if (target == null) {
            throw new IllegalArgumentException("schema not found in the copied specs: " + ref);
        }
        return target;
    }

    /** All documented examples of an operation (by operationId), in spec order. */
    public static List<Example> examples(String operationId) {
        JsonNode op = operation(operationId);
        JsonNode raw = op.path("x-oaiMeta").path("examples");
        List<Example> out = new ArrayList<>();
        if (raw.isArray()) {
            for (JsonNode ex : raw) {
                out.add(toExample(ex.path("title").asText(""), ex));
            }
        } else if (raw.isObject()) {
            out.add(toExample("", raw));
        }
        if (out.isEmpty()) {
            throw new IllegalArgumentException("no x-oaiMeta examples for operation " + operationId);
        }
        return Collections.unmodifiableList(out);
    }

    /** The request body of the first documented example of an operation. */
    public static Map<String, Object> request(String operationId) {
        return examples(operationId).get(0).request();
    }

    /** The response body of the first documented example of an operation. */
    public static Map<String, Object> response(String operationId) {
        return examples(operationId).get(0).response();
    }

    private static Example toExample(String title, JsonNode ex) {
        String curl = ex.path("request").path("curl").asText();
        boolean multipart = !curl.contains("-d '") && curl.contains("-F ");
        return new Example(title, multipart ? Map.of() : parse(requestBodyOfCurl(curl)), ex.path("response").asText(),
                multipart ? formFieldsOfCurl(curl) : List.of());
    }

    /** The {@code -F name=value} fields of a multipart curl command, in order; quotes around a token are removed. */
    static List<FormField> formFieldsOfCurl(String curl) {
        List<FormField> out = new ArrayList<>();
        Matcher m = Pattern.compile("-F\\s+('[^']*'|\\S+)").matcher(curl);
        while (m.find()) {
            String token = m.group(1);
            if (token.length() >= 2 && token.startsWith("'") && token.endsWith("'")) {
                token = token.substring(1, token.length() - 1);
            }
            int eq = token.indexOf('=');
            if (eq < 0) {
                throw new IllegalArgumentException("no name=value in -F field: " + token);
            }
            String value = token.substring(eq + 1);
            if (value.length() >= 2 && value.startsWith("\"") && value.endsWith("\"")) {
                value = value.substring(1, value.length() - 1);
            }
            boolean file = value.startsWith("@");
            out.add(new FormField(token.substring(0, eq), file ? value.substring(1) : value, file));
        }
        return out;
    }

    /** The multipart fields of the first documented example of an operation (empty for a JSON body). */
    public static List<FormField> formFields(String operationId) {
        return examples(operationId).get(0).formFields();
    }

    /** The JSON given to {@code -d '...'} in a curl command (the last single quote closes it). */
    static String requestBodyOfCurl(String curl) {
        int start = curl.indexOf("-d '");
        if (start < 0) {
            throw new IllegalArgumentException("no -d '...' body in example: " + curl);
        }
        start += "-d '".length();
        int end = curl.lastIndexOf('\'');
        if (end < start) {
            throw new IllegalArgumentException("unterminated -d body in example: " + curl);
        }
        return curl.substring(start, end);
    }

    private static Map<String, Object> parse(String json) {
        try {
            return JSON.readValue(json, new TypeReference<LinkedHashMap<String, Object>>() {});
        } catch (IOException e) {
            throw new IllegalArgumentException("example is not a JSON object: " + json, e);
        }
    }

    private static JsonNode operation(String operationId) {
        JsonNode op = OPERATIONS.get(operationId);
        if (op == null) {
            throw new IllegalArgumentException("operation not found in the copied specs: " + operationId
                    + " (APIs loaded: " + APIS + ")");
        }
        return op;
    }

    private static void loadSpecs() {
        for (String api : APIS) {
            try (InputStream in = OpenApiExamples.class.getResourceAsStream("/openai-spec/" + api + "/openapi.json")) {
                if (in == null) {
                    continue;
                }
                JsonNode spec = JSON.readTree(in);
                spec.path("paths").fields().forEachRemaining(path -> path.getValue().fields().forEachRemaining(m -> {
                    String opId = m.getValue().path("operationId").asText("");
                    if (!opId.isEmpty()) {
                        OPERATIONS.putIfAbsent(opId, m.getValue());
                    }
                }));
                spec.path("components").path("schemas").fields()
                        .forEachRemaining(s -> SCHEMAS.putIfAbsent(s.getKey(), s.getValue()));
            } catch (IOException e) {
                throw new IllegalStateException("cannot read the OpenAPI spec of " + api, e);
            }
        }
    }
}
