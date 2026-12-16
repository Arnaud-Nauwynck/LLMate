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
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Stored Responses ({@code store=true}, the OpenAI default): the response object, its input items, and the chat
 * history needed by {@code previous_response_id}, kept in the {@link SharedStore} (so fleet-wide with Redis / JDBC)
 * for 30 days, like OpenAI. Key {@code openai:response:{id}}.
 */
@Component
public class ResponseStore {

    /** What is kept per response; {@code history} is the chat transcript after the answer (without {@code instructions}). */
    public record Entry(Map<String, Object> response, List<Map<String, Object>> inputItems, List<Map<String, Object>> history) {
    }

    /** One stored stream event: its SSE {@code event} name and the JSON {@code data} (carries {@code sequence_number}). */
    public record Event(String event, String data) {
    }

    static final Duration TTL = Duration.ofDays(30);
    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final SharedStore store;

    @Autowired
    public ResponseStore(ObjectProvider<GuardedStore> store) {
        this(store.getIfAvailable() != null ? (SharedStore) store.getIfAvailable() : new InMemorySharedStore());
    }

    public ResponseStore(SharedStore store) {
        this.store = store;
    }

    public ResponseStore() {
        this(new InMemorySharedStore());
    }

    private static String key(String id) {
        return "openai:response:" + id;
    }

    private static String eventsKey(String id) {
        return "openai:response:" + id + ":events";
    }

    /** Stores the events of a stored response in emission order, for the same TTL as the response. */
    public void saveEvents(String id, List<Event> events) {
        try {
            store.set(eventsKey(id), MAPPER.writeValueAsString(events), TTL);
        } catch (JsonProcessingException ex) {
            throw new IllegalStateException(ex);
        }
    }

    /**
     * Adds one event to the stored events of {@code id}, so a reader polling the store sees a background run's events while
     * it is still going. One writer per response (the run), so the read-modify-write needs no lock.
     */
    public void appendEvent(String id, Event event) {
        List<Event> all = new java.util.ArrayList<>(events(id));
        all.add(event);
        saveEvents(id, all);
    }

    /** The stored events of {@code id} in order; empty when none were recorded (or they expired). */
    public List<Event> events(String id) {
        return store.get(eventsKey(id)).map(s -> {
            try {
                return MAPPER.readValue(s, new TypeReference<List<Event>>() { });
            } catch (JsonProcessingException ex) {
                throw new IllegalStateException(ex);
            }
        }).orElse(List.of());
    }

    public void save(String id, Entry e) {
        try {
            store.set(key(id), MAPPER.writeValueAsString(e), TTL);
        } catch (JsonProcessingException ex) {
            throw new IllegalStateException(ex);
        }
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

    public boolean delete(String id) {
        store.delete(eventsKey(id));
        return store.delete(key(id));
    }
}
