package com.llmate.openai;

import jakarta.servlet.http.HttpServletRequest;
import org.springframework.web.bind.annotation.*;

import java.util.*;

/**
 * OpenAI Conversations API ({@code /v1/conversations}): durable item lists that {@code POST /v1/responses} reads and
 * extends through its {@code conversation} parameter. Items are kept as typed Responses items. Types the Responses
 * bridge replays ({@code message}, {@code function_call}, {@code function_call_output}, ...) are interpreted when
 * history is built; every other type ({@code reasoning}, {@code mcp_call}, {@code file_search_call}, ...) is stored
 * opaquely with its id and returned as-is, never refused.
 */
@RestController
@RequestMapping("/v1/conversations")
public class OpenAiConversationsController {

    private final ConversationStore store;

    public OpenAiConversationsController(ConversationStore store) {
        this.store = store;
    }

    private ConversationStore.Conversation conv(String id) {
        return store.load(id).orElseThrow(() -> new OpenAiController.OpenAiNotFound("Conversation with id '" + id + "' not found.", "conversation_id"));
    }

    @PostMapping
    public Map<String, Object> create(@RequestBody(required = false) Map<String, Object> body) {
        Map<String, Object> b = body == null ? Map.of() : body;
        return ConversationStore.object(store.create(metadata(b.get("metadata")), withIds(b.get("items"))));
    }

    @GetMapping("/{id}")
    public Map<String, Object> get(@PathVariable String id) {
        return ConversationStore.object(conv(id));
    }

    @PostMapping("/{id}")
    public Map<String, Object> update(@PathVariable String id, @RequestBody Map<String, Object> body) {
        ConversationStore.Conversation c = conv(id);
        if (!(body.get("metadata") instanceof Map<?, ?>)) {
            throw new OpenAiController.OpenAiBadRequest("'metadata' is a required property", "metadata", "missing_required_parameter");
        }
        ConversationStore.Conversation n = new ConversationStore.Conversation(c.id(), c.createdAt(), metadata(body.get("metadata")), c.items());
        store.save(n);
        return ConversationStore.object(n);
    }

    @DeleteMapping("/{id}")
    public Map<String, Object> delete(@PathVariable String id) {
        conv(id);
        store.delete(id);
        return Map.of("id", id, "object", "conversation.deleted", "deleted", true);
    }

    @PostMapping("/{id}/items")
    public Map<String, Object> addItems(@PathVariable String id, @RequestBody Map<String, Object> body,
            HttpServletRequest http) {
        checkInclude(http);
        ConversationStore.Conversation c = conv(id);
        List<Map<String, Object>> added = withIds(body.get("items"));
        if (added.isEmpty()) {
            throw new OpenAiController.OpenAiBadRequest("'items' is a required property", "items", "missing_required_parameter");
        }
        c.items().addAll(added);
        store.save(c);
        return list(added, false);
    }

    @GetMapping("/{id}/items")
    public Map<String, Object> items(@PathVariable String id, @RequestParam(defaultValue = "20") int limit,
            @RequestParam(defaultValue = "desc") String order, @RequestParam(required = false) String after,
            @RequestParam(required = false) String before, HttpServletRequest http) {
        checkInclude(http);
        return OpenAiListPagination.page(conv(id).items(), limit, order, after, before);
    }

    @GetMapping("/{id}/items/{itemId}")
    public Map<String, Object> item(@PathVariable String id, @PathVariable String itemId, HttpServletRequest http) {
        checkInclude(http);
        List<Map<String, Object>> all = conv(id).items();
        int i = indexOf(all, itemId);
        if (i < 0) {
            throw new OpenAiController.OpenAiNotFound("Item with id '" + itemId + "' not found.", "item_id");
        }
        return all.get(i);
    }

    @DeleteMapping("/{id}/items/{itemId}")
    public Map<String, Object> deleteItem(@PathVariable String id, @PathVariable String itemId) {
        ConversationStore.Conversation c = conv(id);
        int i = indexOf(c.items(), itemId);
        if (i < 0) {
            throw new OpenAiController.OpenAiNotFound("Item with id '" + itemId + "' not found.", "item_id");
        }
        c.items().remove(i);
        store.save(c);
        return ConversationStore.object(c);
    }

    /**
     * {@code include} values of the item endpoints and of responses retrieve (the spec's {@code IncludeEnum}). Stored
     * items and responses are returned in full, so a value adds only what was stored at creation; nothing is generated
     * on read. An unknown value is a 400 in the OpenAI shape. Sent as {@code include} or {@code include[]}.
     */
    static final Set<String> INCLUDE_VALUES = Set.of("file_search_call.results", "web_search_call.results",
            "web_search_call.action.sources", "message.input_image.image_url", "computer_call_output.output.image_url",
            "code_interpreter_call.outputs", "reasoning.encrypted_content", "message.output_text.logprobs");

    static void checkInclude(HttpServletRequest http) {
        for (String name : List.of("include", "include[]")) {
            String[] values = http.getParameterValues(name);
            for (String v : values == null ? new String[0] : values) {
                if (!INCLUDE_VALUES.contains(v)) {
                    throw new OpenAiController.OpenAiBadRequest("Invalid value: '" + v + "'. Supported values are: "
                            + String.join(", ", new TreeSet<>(INCLUDE_VALUES)) + ".", "include", "invalid_value");
                }
            }
        }
    }

    private static int indexOf(List<Map<String, Object>> items, String id) {
        return OpenAiListPagination.indexOf(items, id);
    }

    private static Map<String, Object> list(List<Map<String, Object>> page, boolean more) {
        return OpenAiListPagination.envelope(page, more);
    }

    /** OpenAI limits: at most 16 metadata pairs, keys up to 64 characters, string values up to 512. */
    static final int MAX_METADATA_PAIRS = 16;
    static final int MAX_METADATA_KEY_LENGTH = 64;
    static final int MAX_METADATA_VALUE_LENGTH = 512;
    /** OpenAI limit on items in one create or add-items request. */
    static final int MAX_ITEMS_PER_REQUEST = 20;

    @SuppressWarnings("unchecked")
    private static Map<String, Object> metadata(Object o) {
        if (!(o instanceof Map<?, ?> m)) {
            return Map.of();
        }
        if (m.size() > MAX_METADATA_PAIRS) {
            throw new OpenAiController.OpenAiBadRequest("Too many metadata pairs: at most " + MAX_METADATA_PAIRS
                    + " are allowed, got " + m.size() + ".", "metadata", "invalid_value");
        }
        for (Map.Entry<?, ?> e : m.entrySet()) {
            String key = String.valueOf(e.getKey());
            if (key.length() > MAX_METADATA_KEY_LENGTH) {
                throw new OpenAiController.OpenAiBadRequest("Metadata keys must be at most " + MAX_METADATA_KEY_LENGTH
                        + " characters.", "metadata", "invalid_value");
            }
            if (e.getValue() instanceof String s && s.length() > MAX_METADATA_VALUE_LENGTH) {
                throw new OpenAiController.OpenAiBadRequest("Metadata values must be at most " + MAX_METADATA_VALUE_LENGTH
                        + " characters (key '" + key + "').", "metadata", "invalid_value");
            }
        }
        return new LinkedHashMap<>((Map<String, Object>) m);
    }

    /** Id prefix of OpenAI's Responses items; {@code item_} for types without a known one. */
    private static String idPrefix(String type) {
        return switch (type) {
            case "message" -> "msg_";
            case "function_call" -> "fc_";
            case "function_call_output" -> "fco_";
            case "custom_tool_call" -> "ctc_";
            case "reasoning" -> "rs_";
            case "file_search_call" -> "fs_";
            case "web_search_call" -> "ws_";
            case "image_generation_call" -> "ig_";
            case "mcp_call", "mcp_list_tools", "mcp_approval_request" -> "mcp_";
            default -> "item_";
        };
    }

    /** Items as accepted on input, normalised (typed, with an id and a content-part array). */
    @SuppressWarnings("unchecked")
    static List<Map<String, Object>> withIds(Object items) {
        List<Map<String, Object>> out = new ArrayList<>();
        if (!(items instanceof List<?> l)) {
            return out;
        }
        if (l.size() > MAX_ITEMS_PER_REQUEST) {
            throw new OpenAiController.OpenAiBadRequest("Too many items: at most " + MAX_ITEMS_PER_REQUEST
                    + " can be added per request, got " + l.size() + ".", "items", "invalid_value");
        }
        for (Object o : l) {
            if (!(o instanceof Map<?, ?> raw)) {
                throw new OpenAiController.OpenAiBadRequest("'items' must be objects", "items", null);
            }
            Map<String, Object> m = new LinkedHashMap<>((Map<String, Object>) raw);
            String type = m.get("type") instanceof String t ? t : "message";
            m.put("type", type);
            if (!(m.get("id") instanceof String)) {
                m.put("id", idPrefix(type) + UUID.randomUUID().toString().replace("-", ""));
            }
            if ("message".equals(type) && m.get("content") instanceof String text) {
                m.put("content", List.of(Map.of("type", "assistant".equals(m.get("role")) ? "output_text" : "input_text", "text", text)));
            }
            out.add(m);
        }
        return out;
    }
}
