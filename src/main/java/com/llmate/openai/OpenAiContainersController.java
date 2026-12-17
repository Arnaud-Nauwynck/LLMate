package com.llmate.openai;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.codeinterpreter.CodeInterpreterService;
import com.llmate.codeinterpreter.CodeInterpreterService.ContainerFile;
import com.llmate.codeinterpreter.CodeInterpreterService.ContainerInfo;
import com.llmate.config.LlmateProperties;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import jakarta.servlet.http.Part;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * The OpenAI containers API ({@code /v1/containers}, its files and their content) on the emulated {@code code_interpreter}'s
 * sandbox: the containers a key created here or through {@code /v1/responses}, owned by its API key (others get a 404).
 * Exists with {@code llmate.code-interpreter.enabled=true}; otherwise {@code /v1/containers} is forwarded as before.
 *
 * <p>An id LLMate does not know is forwarded to the {@code openai-passthrough} deployment that created it, or the one an
 * {@code x-llmate-model} header or {@code llmate.openai-passthrough.default-model} names (containers of OpenAI models).
 */
@RestController
@RequestMapping("/v1/containers")
@ConditionalOnProperty(name = "llmate.code-interpreter.enabled", havingValue = "true")
public class OpenAiContainersController {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final CodeInterpreterService service;
    private final OpenAiFileFetcher files;
    private final ObjectProvider<OpenAiPassthroughController> passthrough;
    private final LlmateProperties props;
    private final WireIdAffinity affinity;

    public OpenAiContainersController(CodeInterpreterService service, OpenAiFileFetcher files,
            ObjectProvider<OpenAiPassthroughController> passthrough, LlmateProperties props, WireIdAffinity affinity) {
        this.service = service;
        this.files = files;
        this.passthrough = passthrough;
        this.props = props;
        this.affinity = affinity;
    }

    @PostMapping(consumes = MediaType.APPLICATION_JSON_VALUE)
    public ResponseEntity<Object> create(HttpServletRequest req) throws IOException {
        Map<?, ?> body;
        try {
            body = MAPPER.readValue(req.getInputStream(), Map.class);
        } catch (IOException e) {
            throw new OpenAiController.OpenAiBadRequest("We could not parse the JSON body of your request.", null, "invalid_json");
        }
        if (!(body.get("name") instanceof String name) || name.isBlank()) {
            throw new OpenAiController.OpenAiBadRequest("Missing required parameter: 'name'.", "name", "missing_required_parameter");
        }
        String memory = body.get("memory_limit") instanceof String m ? m : null;
        if (!service.allowsMemory(memory)) {
            throw new OpenAiController.OpenAiBadRequest("memory_limit must be one of " + CodeInterpreterService.MEMORY_LIMITS
                    + ", at most " + service.config().getMaxMemory() + " on this gateway", "memory_limit", "invalid_value");
        }
        if (body.get("network_policy") instanceof Map<?, ?> np && !"disabled".equals(np.get("type"))) {
            throw new OpenAiController.OpenAiBadRequest("LLMate containers have no network access; only network_policy"
                    + " 'disabled' is supported", "network_policy", "unsupported_parameter");
        }
        if (body.get("skills") instanceof List<?> sk && !sk.isEmpty()) {
            throw new OpenAiController.OpenAiBadRequest("LLMate containers do not support skills", "skills", "unsupported_parameter");
        }
        int idle = 0;
        if (body.get("expires_after") instanceof Map<?, ?> ea) {
            if (ea.get("anchor") != null && !"last_active_at".equals(ea.get("anchor"))) {
                throw new OpenAiController.OpenAiBadRequest("expires_after.anchor must be 'last_active_at'", "expires_after.anchor",
                        "invalid_value");
            }
            if (!(ea.get("minutes") instanceof Number n) || n.intValue() < 1
                    || n.intValue() * 60L > service.config().getMaxLifetimeSeconds()) {
                throw new OpenAiController.OpenAiBadRequest("expires_after.minutes must be between 1 and "
                        + service.config().getMaxLifetimeSeconds() / 60 + " on this gateway", "expires_after.minutes", "invalid_value");
            }
            idle = n.intValue() * 60;
        }
        List<String> fileIds = new ArrayList<>();
        if (body.get("file_ids") instanceof List<?> ids) {
            ids.forEach(i -> fileIds.add(String.valueOf(i)));
        }
        // read the files first: a bad id fails the request before a container exists
        String owner = owner(req);
        List<OpenAiFileFetcher.Fetched> fetched = new ArrayList<>();
        for (String id : fileIds) {
            fetched.add(files.fetch(owner, id, service.config().getMaxFileBytes(), "file_ids"));
        }
        String id = service.create(owner, memory, name, idle);
        try {
            for (OpenAiFileFetcher.Fetched f : fetched) {
                service.addFile(owner, id, f.filename(), f.data());
            }
        } catch (RuntimeException e) {
            service.destroy(id);
            throw e;
        }
        return json(container(service.info(owner, id)));
    }

    @GetMapping
    public ResponseEntity<Object> list(HttpServletRequest req, @RequestParam(defaultValue = "20") int limit,
            @RequestParam(defaultValue = "desc") String order, @RequestParam(required = false) String after) {
        List<Map<String, Object>> items = service.list(owner(req)).stream().map(OpenAiContainersController::container).toList();
        return json(OpenAiListPagination.page(items, limit, order, after, null));
    }

    @GetMapping("/{id}")
    public ResponseEntity<Object> get(@PathVariable String id, HttpServletRequest req, HttpServletResponse http) throws IOException {
        if (!known(req, id)) {
            return forwardOrNotFound(req, http, id);
        }
        return json(container(service.info(owner(req), id)));
    }

    @DeleteMapping("/{id}")
    public ResponseEntity<Object> delete(@PathVariable String id, HttpServletRequest req, HttpServletResponse http) throws IOException {
        if (!known(req, id)) {
            return forwardOrNotFound(req, http, id);
        }
        service.destroyOwned(owner(req), id);
        return json(deleted(id, "container.deleted"));
    }

    /** A file: multipart {@code file}, or JSON {@code {"file_id": "file-..."}} (read from {@code /v1/files}). */
    @PostMapping("/{id}/files")
    public ResponseEntity<Object> addFile(@PathVariable String id, HttpServletRequest req, HttpServletResponse http)
            throws IOException {
        if (!known(req, id)) {
            return forwardOrNotFound(req, http, id);
        }
        String owner = owner(req);
        String type = req.getContentType() == null ? "" : req.getContentType().toLowerCase();
        String filename;
        byte[] data;
        long max = service.config().getMaxFileBytes();
        if (req instanceof org.springframework.web.multipart.MultipartHttpServletRequest mp && mp.getFile("file") != null) {
            var f = mp.getFile("file");
            if (f.getSize() > max) {
                throw new OpenAiController.OpenAiBadRequest("the file is larger than " + max + " bytes", "file", "invalid_value");
            }
            filename = f.getOriginalFilename();
            data = f.getBytes();
        } else if (type.startsWith("multipart/")) {
            Part part;
            try {
                part = req.getPart("file");
            } catch (jakarta.servlet.ServletException | IllegalStateException e) {
                throw new OpenAiController.OpenAiBadRequest("invalid multipart body: " + e.getMessage(), "file", "invalid_request");
            }
            if (part == null || part.getSubmittedFileName() == null) {
                throw new OpenAiController.OpenAiBadRequest("Missing required parameter: 'file'.", "file", "missing_required_parameter");
            }
            if (part.getSize() > max) {
                throw new OpenAiController.OpenAiBadRequest("the file is larger than " + max + " bytes", "file", "invalid_value");
            }
            filename = part.getSubmittedFileName();
            try (var in = part.getInputStream()) {
                data = in.readAllBytes();
            }
        } else {
            Map<?, ?> body;
            try {
                body = MAPPER.readValue(req.getInputStream(), Map.class);
            } catch (IOException e) {
                throw new OpenAiController.OpenAiBadRequest("Expected a multipart 'file' or a JSON 'file_id'.", "file_id", "invalid_request");
            }
            if (!(body.get("file_id") instanceof String fileId)) {
                throw new OpenAiController.OpenAiBadRequest("Missing required parameter: 'file_id' (or a multipart 'file').",
                        "file_id", "missing_required_parameter");
            }
            OpenAiFileFetcher.Fetched f = files.fetch(owner, fileId, max, "file_id");
            filename = f.filename();
            data = f.data();
        }
        return json(file(service.addFile(owner, id, filename, data)));
    }

    @GetMapping("/{id}/files")
    public ResponseEntity<Object> listFiles(@PathVariable String id, HttpServletRequest req, HttpServletResponse http,
            @RequestParam(defaultValue = "20") int limit, @RequestParam(defaultValue = "desc") String order,
            @RequestParam(required = false) String after) throws IOException {
        if (!known(req, id)) {
            return forwardOrNotFound(req, http, id);
        }
        List<Map<String, Object>> items = service.files(owner(req), id).stream().map(OpenAiContainersController::file).toList();
        return json(OpenAiListPagination.page(items, limit, order, after, null));
    }

    @GetMapping("/{id}/files/{fileId}")
    public ResponseEntity<Object> getFile(@PathVariable String id, @PathVariable String fileId, HttpServletRequest req,
            HttpServletResponse http) throws IOException {
        if (!known(req, id)) {
            return forwardOrNotFound(req, http, id);
        }
        return json(file(fileOrNotFound(req, id, fileId)));
    }

    @GetMapping("/{id}/files/{fileId}/content")
    public ResponseEntity<Object> content(@PathVariable String id, @PathVariable String fileId, HttpServletRequest req,
            HttpServletResponse http) throws IOException {
        if (!known(req, id)) {
            return forwardOrNotFound(req, http, id);
        }
        ContainerFile f = fileOrNotFound(req, id, fileId);
        byte[] data;
        try {
            data = service.fileContent(owner(req), id, fileId);
        } catch (CodeInterpreterService.ContainerFileNotFoundException e) {
            throw new OpenAiController.OpenAiNotFound(e.getMessage(), "file_id");
        }
        return ResponseEntity.ok().contentType(MediaType.APPLICATION_OCTET_STREAM)
                .header("Content-Disposition", org.springframework.http.ContentDisposition.attachment()
                        .filename(f.filename(), java.nio.charset.StandardCharsets.UTF_8).build().toString())
                .body(data);
    }

    @DeleteMapping("/{id}/files/{fileId}")
    public ResponseEntity<Object> deleteFile(@PathVariable String id, @PathVariable String fileId, HttpServletRequest req,
            HttpServletResponse http) throws IOException {
        if (!known(req, id)) {
            return forwardOrNotFound(req, http, id);
        }
        fileOrNotFound(req, id, fileId);
        service.deleteFile(owner(req), id, fileId);
        return json(deleted(fileId, "container.file.deleted"));
    }

    private ContainerFile fileOrNotFound(HttpServletRequest req, String id, String fileId) {
        try {
            return service.file(owner(req), id, fileId);
        } catch (CodeInterpreterService.ContainerFileNotFoundException e) {
            throw new OpenAiController.OpenAiNotFound(e.getMessage(), "file_id");
        }
    }

    /** True when the container is a live one of the caller. */
    private boolean known(HttpServletRequest req, String id) {
        try {
            service.info(owner(req), id);
            return true;
        } catch (CodeInterpreterService.ContainerNotFoundException e) {
            return false;
        }
    }

    /** An unknown id: forwarded when an openai-passthrough deployment can be named (see the class comment), else a 404. */
    private ResponseEntity<Object> forwardOrNotFound(HttpServletRequest req, HttpServletResponse http, String id) throws IOException {
        String path = req.getRequestURI().substring(req.getRequestURI().indexOf("/v1/") + 3);
        String defaultModel = props.getOpenaiPassthrough().getDefaultModel();
        OpenAiPassthroughController p = passthrough.getIfAvailable();
        boolean routable = affinity.lookup(path).isPresent() || req.getHeader("x-llmate-model") != null
                || defaultModel != null && !defaultModel.isBlank();
        if (p == null || !routable) {
            throw new OpenAiController.OpenAiNotFound("No container found with id '" + id + "'.", null);
        }
        ResponseEntity<byte[]> r = p.forward(req, http);
        return r == null ? null : ResponseEntity.status(r.getStatusCode()).headers(r.getHeaders()).body(r.getBody());
    }

    private static String owner(HttpServletRequest req) {
        String auth = req.getHeader("Authorization");
        return CodeInterpreterService.ownerOf(auth == null ? Map.of() : Map.of("Authorization", auth));
    }

    static Map<String, Object> container(ContainerInfo c) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", c.id());
        m.put("object", "container");
        m.put("created_at", c.createdMs() / 1000);
        m.put("status", "running");
        m.put("expires_after", Map.of("anchor", "last_active_at", "minutes", c.idleSeconds() / 60));
        m.put("last_active_at", c.lastUsedMs() / 1000);
        m.put("memory_limit", c.memory());
        m.put("name", c.name());
        m.put("network_policy", Map.of("type", "disabled"));
        return m;
    }

    static Map<String, Object> file(ContainerFile f) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", f.id());
        m.put("object", "container.file");
        m.put("created_at", f.createdMs() / 1000);
        m.put("bytes", f.bytes());
        m.put("container_id", f.containerId());
        m.put("path", f.path());
        m.put("source", f.source());
        return m;
    }

    private static Map<String, Object> deleted(String id, String object) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id);
        m.put("object", object);
        m.put("deleted", true);
        return m;
    }

    private static ResponseEntity<Object> json(Object body) {
        return ResponseEntity.ok().contentType(MediaType.APPLICATION_JSON).body(body);
    }
}
