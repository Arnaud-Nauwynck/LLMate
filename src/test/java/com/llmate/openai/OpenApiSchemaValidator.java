package com.llmate.openai;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.networknt.schema.JsonSchema;
import com.networknt.schema.JsonSchemaFactory;
import com.networknt.schema.SchemaValidatorsConfig;
import com.networknt.schema.SpecVersion;
import java.io.IOException;
import java.io.InputStream;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Test helper: full JSON-schema validation of an instance against a named {@code components/schemas} entry of the copied
 * OpenAI specs ({@code src/test/resources/openai-spec/{api}/openapi.json}). The spec's components are embedded in the
 * root schema so that every {@code $ref} resolves locally. Specs are OpenAPI 3.1, so plain JSON Schema 2020-12.
 */
public final class OpenApiSchemaValidator {

    private static final ObjectMapper JSON = new ObjectMapper();
    private static final Map<String, JsonSchema> CACHE = new HashMap<>();

    private OpenApiSchemaValidator() {}

    /** The violations of {@code instance} against schema {@code name} of the {@code api} spec; empty when it conforms. */
    public static List<String> validate(String api, String name, JsonNode instance) {
        JsonSchema schema;
        synchronized (CACHE) {
            schema = CACHE.computeIfAbsent(api + "#" + name, k -> compile(api, name));
        }
        return schema.validate(instance).stream().map(m -> m.getMessage()).sorted().toList();
    }

    /**
     * Validates an instance of a discriminated union ({@code anyOf}/{@code oneOf} of {@code $ref}s whose {@code type}
     * property is a {@code const}) against the member declaring the instance's own {@code type}. The raw union reports every
     * alternative's errors; this reports only the matching member's. An unknown {@code type} is itself a violation.
     */
    public static List<String> validateMember(String api, String union, JsonNode instance) {
        String type = instance.path("type").asText("");
        JsonNode u = spec(api).path("components").path("schemas").path(union);
        JsonNode members = u.has("anyOf") ? u.path("anyOf") : u.path("oneOf");
        for (JsonNode m : members) {
            String ref = m.path("$ref").asText("");
            String name = ref.substring(ref.lastIndexOf('/') + 1);
            JsonNode t = spec(api).path("components").path("schemas").path(name).path("properties").path("type");
            if (type.equals(t.path("const").asText(null))) {
                return validate(api, name, instance);
            }
        }
        return List.of("type '" + type + "' is not a member of " + union);
    }

    private static final Map<String, JsonNode> SPECS = new HashMap<>();

    private static JsonNode spec(String api) {
        synchronized (SPECS) {
            return SPECS.computeIfAbsent(api, a -> {
                try (InputStream in = OpenApiSchemaValidator.class.getResourceAsStream("/openai-spec/" + a + "/openapi.json")) {
                    return JSON.readTree(in);
                } catch (IOException e) {
                    throw new IllegalStateException(e);
                }
            });
        }
    }

    private static JsonSchema compile(String api, String name) {
        ObjectNode root = JSON.createObjectNode();
        root.put("$schema", "https://json-schema.org/draft/2020-12/schema");
        root.put("$ref", "#/components/schemas/" + name);
        root.set("components", spec(api).path("components"));
        SchemaValidatorsConfig cfg = SchemaValidatorsConfig.builder().build();
        return JsonSchemaFactory.getInstance(SpecVersion.VersionFlag.V202012).getSchema(root, cfg);
    }
}
