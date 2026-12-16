package com.llmate.openai;

import jakarta.servlet.http.HttpServletRequest;
import org.springframework.web.bind.annotation.*;

import java.util.*;

/**
 * Stored chat completions of the OpenAI API: list, retrieve, update metadata, delete and list messages of the
 * completions created with {@code store=true} (see {@link ChatCompletionStore}). Without this controller the GETs fall
 * to {@link OpenAiPassthroughController}, which needs a model to pick a deployment.
 */
@RestController
@RequestMapping("/v1/chat/completions")
public class OpenAiStoredCompletionsController {

    private final ChatCompletionStore store;

    public OpenAiStoredCompletionsController(ChatCompletionStore store) {
        this.store = store;
    }

    private ChatCompletionStore.Entry entry(String id) {
        return store.load(id).orElseThrow(() -> new OpenAiController.OpenAiNotFound(
                "No stored chat completion found with id '" + id + "'.", "completion_id"));
    }

    @GetMapping
    public Map<String, Object> list(@RequestParam(defaultValue = "20") int limit, @RequestParam(defaultValue = "asc") String order,
            @RequestParam(required = false) String after, @RequestParam(required = false) String model,
            HttpServletRequest http) {
        Map<String, String> metadata = new LinkedHashMap<>();
        http.getParameterMap().forEach((k, v) -> {
            if (k.startsWith("metadata[") && k.endsWith("]") && v.length > 0) {
                metadata.put(k.substring("metadata[".length(), k.length() - 1), v[0]);
            }
        });
        List<Map<String, Object>> matches = new ArrayList<>();
        for (String id : store.ids()) {
            Optional<ChatCompletionStore.Entry> e = store.load(id);
            if (e.isEmpty()) {
                continue;
            }
            Map<String, Object> c = e.get().completion();
            if (model != null && !model.equals(c.get("model"))) {
                continue;
            }
            if (!metadata.isEmpty()) {
                Object m = c.get("metadata");
                if (!(m instanceof Map<?, ?> mm) || !metadata.entrySet().stream().allMatch(en -> en.getValue().equals(mm.get(en.getKey())))) {
                    continue;
                }
            }
            matches.add(c);
        }
        return OpenAiListPagination.page(matches, limit, order, after, null);
    }

    @GetMapping("/{id}")
    public Map<String, Object> get(@PathVariable String id) {
        return entry(id).completion();
    }

    @PostMapping("/{id}")
    public Map<String, Object> update(@PathVariable String id, @RequestBody Map<String, Object> body) {
        ChatCompletionStore.Entry e = entry(id);
        if (!(body.get("metadata") instanceof Map<?, ?> md)) {
            throw new OpenAiController.OpenAiBadRequest("'metadata' is a required property", "metadata", "missing_required_parameter");
        }
        Map<String, Object> c = new LinkedHashMap<>(e.completion());
        Map<String, Object> m = new LinkedHashMap<>();
        md.forEach((k, v) -> m.put(String.valueOf(k), v));
        c.put("metadata", m);
        store.update(id, new ChatCompletionStore.Entry(c, e.messages()));
        return c;
    }

    @DeleteMapping("/{id}")
    public Map<String, Object> delete(@PathVariable String id) {
        entry(id);
        store.delete(id);
        return Map.of("object", "chat.completion.deleted", "id", id, "deleted", true);
    }

    @GetMapping("/{id}/messages")
    public Map<String, Object> messages(@PathVariable String id, @RequestParam(defaultValue = "20") int limit,
            @RequestParam(defaultValue = "asc") String order, @RequestParam(required = false) String after) {
        return OpenAiListPagination.page(entry(id).messages(), limit, order, after, null);
    }
}
