package com.llmate.openai;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Cursor pagination shared by the OpenAI list endpoints (conversation items, response input items): {@code order},
 * {@code after}, {@code before}, {@code limit} and the {@code {object:list, data, first_id, last_id, has_more}} envelope.
 */
final class OpenAiListPagination {

    static final int DEFAULT_LIMIT = 20;
    static final int MAX_LIMIT = 100;

    private OpenAiListPagination() {
    }

    /**
     * One page of {@code items}, given in storage (chronological) order.
     *
     * @param order {@code desc} (the default) lists the newest first; anything else keeps the storage order
     * @param after the id of an item: only the items after it in the listed order are kept
     * @param before the id of an item: only the items before it in the listed order are kept
     * @throws OpenAiController.OpenAiBadRequest when a cursor is not an item of the list
     */
    static Map<String, Object> page(List<Map<String, Object>> items, int limit, String order, String after, String before) {
        List<Map<String, Object>> ordered = new ArrayList<>(items);
        if ("desc".equalsIgnoreCase(order)) {
            Collections.reverse(ordered);
        }
        if (after != null) {
            int i = indexOf(ordered, after);
            if (i < 0) {
                throw new OpenAiController.OpenAiBadRequest("Item with id '" + after + "' not found.", "after", null);
            }
            ordered = new ArrayList<>(ordered.subList(i + 1, ordered.size()));
        }
        if (before != null) {
            int i = indexOf(ordered, before);
            if (i < 0) {
                throw new OpenAiController.OpenAiBadRequest("Item with id '" + before + "' not found.", "before", null);
            }
            ordered = new ArrayList<>(ordered.subList(0, i));
        }
        int n = Math.max(1, Math.min(limit, MAX_LIMIT));
        return envelope(ordered.subList(0, Math.min(n, ordered.size())), ordered.size() > n);
    }

    /** The list envelope around {@code data}; {@code has_more} tells whether items remain past it. */
    static Map<String, Object> envelope(List<Map<String, Object>> data, boolean hasMore) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("object", "list");
        out.put("data", new ArrayList<>(data));
        out.put("first_id", data.isEmpty() ? null : data.get(0).get("id"));
        out.put("last_id", data.isEmpty() ? null : data.get(data.size() - 1).get("id"));
        out.put("has_more", hasMore);
        return out;
    }

    static int indexOf(List<Map<String, Object>> items, String id) {
        for (int i = 0; i < items.size(); i++) {
            if (id.equals(items.get(i).get("id"))) {
                return i;
            }
        }
        return -1;
    }
}
