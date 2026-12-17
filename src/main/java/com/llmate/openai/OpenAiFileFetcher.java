package com.llmate.openai;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.config.LlmateProperties;
import com.llmate.gateway.LlmGateway;
import com.llmate.model.LlmPassthroughRequest;
import com.llmate.model.LlmPassthroughResponse;
import java.io.IOException;
import java.util.Set;
import org.springframework.stereotype.Component;

/**
 * Reads an uploaded file ({@code file-...}, from {@code /v1/files}) for the emulated {@code code_interpreter}: from
 * LLMate's own {@link FileStore} when the caller's key uploaded it there, else from {@code /v1/files} of an
 * {@code openai-passthrough} deployment: the one that created it (when known), else
 * {@code llmate.openai-passthrough.default-model}.
 */
@Component
public class OpenAiFileFetcher {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    /** A file's name and bytes. */
    public record Fetched(String filename, byte[] data) { }

    private final LlmGateway gateway;
    private final LlmateProperties props;
    private final WireIdAffinity affinity;

    private FileStore store;

    public OpenAiFileFetcher(LlmGateway gateway, LlmateProperties props, WireIdAffinity affinity) {
        this.gateway = gateway;
        this.props = props;
        this.affinity = affinity;
    }

    @org.springframework.beans.factory.annotation.Autowired(required = false)
    public void setFileStore(FileStore store) {
        this.store = store;
    }

    /** As {@link #fetch(String, long, String)}, looking first among the files {@code owner} uploaded to LLMate. */
    public Fetched fetch(String owner, String fileId, long maxBytes, String param) {
        if (store != null) {
            var f = store.get(owner, fileId);
            if (f.isPresent()) {
                if (f.get().bytes() > maxBytes) {
                    throw new OpenAiController.OpenAiBadRequest("File '" + fileId + "' is larger than " + maxBytes
                            + " bytes, the most a code_interpreter container takes.", param, "invalid_value");
                }
                var data = store.content(owner, fileId);
                if (data.isPresent()) {
                    return new Fetched(f.get().filename(), data.get());
                }
            }
            String model = props.getOpenaiPassthrough().getDefaultModel();
            if ("native".equalsIgnoreCase(props.getFiles().getMode()) || affinity.lookup("/files/" + fileId).isEmpty()
                    && (model == null || model.isBlank())) {
                throw new OpenAiController.OpenAiNotFound("No file found with id '" + fileId + "'.", param);
            }
        }
        return fetch(fileId, maxBytes, param);
    }

    /**
     * The file {@code fileId}, at most {@code maxBytes}; {@code param} names the request field in errors (404 for an
     * unknown file, 400 when it is too large or no deployment can serve it).
     */
    public Fetched fetch(String fileId, long maxBytes, String param) {
        if (fileId == null || !fileId.matches("[A-Za-z0-9_-]{1,128}")) {
            throw new OpenAiController.OpenAiBadRequest("Invalid file id '" + fileId + "'.", param, "invalid_value");
        }
        LlmPassthroughResponse meta = get("/files/" + fileId, param);
        String filename = fileId;
        try {
            JsonNode m = MAPPER.readTree(meta.body());
            filename = m.path("filename").asText(fileId);
            if (m.path("bytes").asLong(0) > maxBytes) {
                throw new OpenAiController.OpenAiBadRequest("File '" + fileId + "' is larger than " + maxBytes
                        + " bytes, the most a code_interpreter container takes.", param, "invalid_value");
            }
        } catch (IOException e) {
            // no metadata: the id is the name
        }
        LlmPassthroughResponse content = get("/files/" + fileId + "/content", param);
        if (content.body().length > maxBytes) {
            throw new OpenAiController.OpenAiBadRequest("File '" + fileId + "' is larger than " + maxBytes + " bytes.", param,
                    "invalid_value");
        }
        return new Fetched(filename, content.body());
    }

    private LlmPassthroughResponse get(String path, String param) {
        String pinned = affinity.lookup(path).orElse(null);
        String model = props.getOpenaiPassthrough().getDefaultModel();
        if (pinned == null && (model == null || model.isBlank())) {
            throw new OpenAiController.OpenAiBadRequest("file_ids are read from /v1/files of an openai-passthrough deployment;"
                    + " set llmate.openai-passthrough.default-model, or upload the file to the container"
                    + " (POST /v1/containers/{id}/files)", param, "unsupported_parameter");
        }
        LlmPassthroughResponse r = gateway.passthroughWithMeta(model, new LlmPassthroughRequest("GET", path, null, null,
                new byte[0], null), Set.of(), pinned).value();
        if (r.status() == 404) {
            throw new OpenAiController.OpenAiNotFound("No file found with id '" + path.split("/")[2] + "'.", param);
        }
        if (r.status() / 100 != 2) {
            throw new OpenAiController.OpenAiBadRequest("Could not read file '" + path.split("/")[2] + "' (HTTP " + r.status()
                    + ").", param, "invalid_value");
        }
        return r;
    }
}
