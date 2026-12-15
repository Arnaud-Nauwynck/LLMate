package com.llmate.openai;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import org.springframework.http.codec.ServerSentEvent;

/**
 * The random {@code obfuscation} padding of streamed events, as OpenAI sends it: on by default, off when the request sets
 * {@code stream_options.include_obfuscation} to false. A chat chunk (one with {@code choices}) and a Responses delta event
 * (its event name ends in {@code .delta}) get the field; any other event passes unchanged.
 */
final class StreamObfuscation {

    private static final ObjectMapper JSON = new ObjectMapper();
    private static final TypeReference<LinkedHashMap<String, Object>> MAP = new TypeReference<>() { };

    private StreamObfuscation() {
    }

    /** True unless the request sets {@code stream_options.include_obfuscation} to false. */
    static boolean enabled(Map<String, Object> body) {
        return !(body.get("stream_options") instanceof Map<?, ?> so && Boolean.FALSE.equals(so.get("include_obfuscation")));
    }

    /** The event with an {@code obfuscation} string added when it is a chat chunk or a delta, and has none already. */
    static ServerSentEvent<String> apply(ServerSentEvent<String> e) {
        if (e.data() == null) {
            return e;
        }
        boolean delta = e.event() != null && e.event().endsWith(".delta");
        if (!delta && !e.data().startsWith("{")) {
            return e;
        }
        Map<String, Object> m;
        try {
            m = JSON.readValue(e.data(), MAP);
        } catch (JsonProcessingException ex) {
            return e; // not a JSON object (e.g. a terminator): unchanged
        }
        if (!delta && !m.containsKey("choices") || m.containsKey("obfuscation")) {
            return e;
        }
        m.put("obfuscation", UUID.randomUUID().toString().replace("-", "").substring(0, 12));
        try {
            var b = ServerSentEvent.<String>builder(JSON.writeValueAsString(m));
            return e.event() == null ? b.build() : b.event(e.event()).build();
        } catch (JsonProcessingException ex) {
            throw new IllegalStateException(ex);
        }
    }
}
