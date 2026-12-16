package com.llmate.openai;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.store.GuardedStore;
import com.llmate.store.InMemorySharedStore;
import com.llmate.store.SharedStore;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Stored chat completions ({@code store=true} on {@code POST /v1/chat/completions}): the completion object and the
 * request messages, kept in the {@link SharedStore} for 30 days. Key {@code openai:chatcmpl:{id}}; the id list that
 * backs {@code GET /v1/chat/completions} is one key, {@code openai:chatcmpl-index}, updated by compare-and-set so it
 * works on every backend (no SCAN needed).
 */
@Component
public class ChatCompletionStore {

    /** What is kept per completion: the {@code chat.completion} object and the request messages, each with an id. */
    public record Entry(Map<String, Object> completion, List<Map<String, Object>> messages) {
    }

    static final Duration TTL = Duration.ofDays(30);
    /** Oldest ids beyond this are dropped from the list (their entries expire on their own). */
    static final int MAX_INDEX = 10_000;
    private static final String INDEX = "openai:chatcmpl-index";
    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final SharedStore store;

    @Autowired
    public ChatCompletionStore(ObjectProvider<GuardedStore> store) {
        this(store.getIfAvailable() != null ? (SharedStore) store.getIfAvailable() : new InMemorySharedStore());
    }

    public ChatCompletionStore(SharedStore store) {
        this.store = store;
    }

    public ChatCompletionStore() {
        this(new InMemorySharedStore());
    }

    private static String key(String id) {
        return "openai:chatcmpl:" + id;
    }

    public void save(String id, Entry e) {
        write(id, e);
        for (int attempt = 0; attempt < 20; attempt++) {
            String cur = store.get(INDEX).orElse(null);
            List<String> ids = cur == null ? new ArrayList<>() : readIds(cur);
            if (ids.contains(id)) {
                return;
            }
            ids.add(id);
            if (ids.size() > MAX_INDEX) {
                ids = new ArrayList<>(ids.subList(ids.size() - MAX_INDEX, ids.size()));
            }
            if (store.compareAndSet(INDEX, cur, json(ids), TTL)) {
                return;
            }
        }
        throw new IllegalStateException("could not index stored chat completion " + id);
    }

    /** Rewrites an existing entry (metadata update) without touching the id list. */
    public void update(String id, Entry e) {
        write(id, e);
    }

    private void write(String id, Entry e) {
        store.set(key(id), json(e), TTL);
    }

    public Optional<Entry> load(String id) {
        return store.get(key(id)).map(s -> {
            try {
                return MAPPER.readValue(s, new TypeReference<Entry>() { });
            } catch (JsonProcessingException ex) {
                throw new IllegalStateException(ex);
            }
        });
    }

    /** The ids of the stored completions, oldest first; ids whose entry expired may still appear (see {@link #load}). */
    public List<String> ids() {
        return store.get(INDEX).map(ChatCompletionStore::readIds).orElseGet(ArrayList::new);
    }

    public boolean delete(String id) {
        boolean existed = store.delete(key(id));
        for (int attempt = 0; attempt < 20; attempt++) {
            String cur = store.get(INDEX).orElse(null);
            if (cur == null) {
                break;
            }
            List<String> ids = readIds(cur);
            if (!ids.remove(id) || store.compareAndSet(INDEX, cur, json(ids), TTL)) {
                break;
            }
        }
        return existed;
    }

    private static List<String> readIds(String s) {
        try {
            return MAPPER.readValue(s, new TypeReference<ArrayList<String>>() { });
        } catch (JsonProcessingException ex) {
            throw new IllegalStateException(ex);
        }
    }

    private static String json(Object o) {
        try {
            return MAPPER.writeValueAsString(o);
        } catch (JsonProcessingException ex) {
            throw new IllegalStateException(ex);
        }
    }
}
