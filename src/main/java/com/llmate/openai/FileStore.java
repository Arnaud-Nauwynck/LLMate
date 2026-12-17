package com.llmate.openai;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.config.LlmateProperties;
import com.llmate.store.GuardedStore;
import com.llmate.store.InMemorySharedStore;
import com.llmate.store.SharedStore;
import java.security.SecureRandom;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.LongSupplier;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

/**
 * LLMate's own files ({@code /v1/files}) in the {@link SharedStore}, so every replica sees them: metadata at
 * {@code openai:file:{id}}, the bytes base64 at {@code openai:file:{id}:content}, and the ids of an owner (API key) at
 * {@code openai:files:{owner}}. A file is visible to its owner only; it expires at {@code expires_at}.
 */
@Component
public class FileStore {

    /** A stored file's metadata. {@code expiresAt} is in seconds since the epoch. */
    public record StoredFile(String id, String owner, String filename, String purpose, long bytes, long createdAt,
            long expiresAt) {
    }

    /** Too many files for one owner. */
    public static final class QuotaExceeded extends RuntimeException {
        QuotaExceeded(String m) {
            super(m);
        }
    }

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final SecureRandom RANDOM = new SecureRandom();
    private static final String ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

    private final SharedStore store;
    private final LlmateProperties.FilesConfig config;
    private final LongSupplier clockMs;

    @Autowired
    public FileStore(ObjectProvider<GuardedStore> store, LlmateProperties props) {
        this(store.getIfAvailable() != null ? store.getIfAvailable() : new InMemorySharedStore(), props.getFiles(),
                System::currentTimeMillis);
    }

    public FileStore(SharedStore store, LlmateProperties.FilesConfig config, LongSupplier clockMs) {
        this.store = store;
        this.config = config;
        this.clockMs = clockMs;
    }

    public LlmateProperties.FilesConfig config() {
        return config;
    }

    private static String metaKey(String id) {
        return "openai:file:" + id;
    }

    private static String contentKey(String id) {
        return "openai:file:" + id + ":content";
    }

    private static String ownerKey(String owner) {
        return "openai:files:" + owner;
    }

    /** Stores a file of {@code owner}; {@code ttlSeconds} null means the configured default. */
    public StoredFile put(String owner, String filename, String purpose, byte[] data, Long ttlSeconds) {
        long now = clockMs.getAsLong() / 1000;
        long ttl = ttlSeconds != null ? ttlSeconds : config.getDefaultTtlSeconds();
        StringBuilder id = new StringBuilder("file-");
        for (int i = 0; i < 24; i++) {
            id.append(ALPHABET.charAt(RANDOM.nextInt(ALPHABET.length())));
        }
        StoredFile f = new StoredFile(id.toString(), owner, filename, purpose, data.length, now, now + ttl);
        // claim a slot in the owner's index first: past the quota nothing is written
        for (int attempt = 0; ; attempt++) {
            String current = store.get(ownerKey(owner)).orElse(null);
            List<String> ids = new ArrayList<>(live(read(current)));
            if (ids.size() >= config.getMaxFilesPerOwner()) {
                throw new QuotaExceeded("At most " + config.getMaxFilesPerOwner() + " files per API key on this gateway;"
                        + " delete some first.");
            }
            ids.add(f.id());
            if (store.compareAndSet(ownerKey(owner), current, write(ids), null)) {
                break;
            }
            if (attempt > 50) {
                throw new IllegalStateException("could not update the file index of " + owner);
            }
        }
        Duration d = Duration.ofSeconds(Math.max(1, ttl));
        store.set(contentKey(f.id()), Base64.getEncoder().encodeToString(data), d);
        store.set(metaKey(f.id()), json(f), d);
        return f;
    }

    /** The file {@code id} when it is a live one of {@code owner}. */
    public Optional<StoredFile> get(String owner, String id) {
        if (id == null || !id.matches("file-[A-Za-z0-9]{1,64}")) {
            return Optional.empty();
        }
        return store.get(metaKey(id)).map(FileStore::parse)
                .filter(f -> f.owner().equals(owner) && f.expiresAt() > clockMs.getAsLong() / 1000);
    }

    /** The bytes of a live file of {@code owner}. */
    public Optional<byte[]> content(String owner, String id) {
        return get(owner, id).flatMap(f -> store.get(contentKey(id))).map(s -> Base64.getDecoder().decode(s));
    }

    /** The live files of {@code owner}, oldest first. */
    public List<StoredFile> list(String owner) {
        List<String> ids = read(store.get(ownerKey(owner)).orElse(null));
        List<String> keys = ids.stream().map(FileStore::metaKey).toList();
        Map<String, String> metas = keys.isEmpty() ? Map.of() : store.getMany(keys);
        long now = clockMs.getAsLong() / 1000;
        List<StoredFile> out = new ArrayList<>();
        for (String id : ids) {
            String m = metas.get(metaKey(id));
            if (m != null) {
                StoredFile f = parse(m);
                if (f.owner().equals(owner) && f.expiresAt() > now) {
                    out.add(f);
                }
            }
        }
        out.sort(java.util.Comparator.comparingLong(StoredFile::createdAt));
        return out;
    }

    /** Deletes a file of {@code owner}; false when it is not one. */
    public boolean delete(String owner, String id) {
        if (get(owner, id).isEmpty()) {
            return false;
        }
        store.delete(metaKey(id));
        store.delete(contentKey(id));
        for (int attempt = 0; attempt < 50; attempt++) {
            String current = store.get(ownerKey(owner)).orElse(null);
            List<String> ids = new ArrayList<>(read(current));
            if (!ids.remove(id) || store.compareAndSet(ownerKey(owner), current, write(ids), null)) {
                break;
            }
        }
        return true;
    }

    /** Ids whose metadata still exists (expired files drop out of the index on the next write). */
    private List<String> live(List<String> ids) {
        if (ids.isEmpty()) {
            return ids;
        }
        Map<String, String> metas = store.getMany(ids.stream().map(FileStore::metaKey).toList());
        return ids.stream().filter(i -> metas.containsKey(metaKey(i))).toList();
    }

    /** The file as the API object. */
    public static Map<String, Object> object(StoredFile f) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", f.id());
        m.put("object", "file");
        m.put("bytes", f.bytes());
        m.put("created_at", f.createdAt());
        m.put("expires_at", f.expiresAt());
        m.put("filename", f.filename());
        m.put("purpose", f.purpose());
        m.put("status", "processed");
        return m;
    }

    private static List<String> read(String s) {
        if (s == null) {
            return List.of();
        }
        try {
            return MAPPER.readValue(s, new TypeReference<List<String>>() { });
        } catch (JsonProcessingException e) {
            throw new IllegalStateException(e);
        }
    }

    private static String write(List<String> ids) {
        return json(ids);
    }

    private static StoredFile parse(String s) {
        try {
            return MAPPER.readValue(s, StoredFile.class);
        } catch (JsonProcessingException e) {
            throw new IllegalStateException(e);
        }
    }

    private static String json(Object o) {
        try {
            return MAPPER.writeValueAsString(o);
        } catch (JsonProcessingException e) {
            throw new IllegalStateException(e);
        }
    }
}
