package com.llmate.openai;

import com.llmate.codeinterpreter.CodeInterpreterService;
import com.llmate.config.LlmateProperties;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import jakarta.servlet.http.Part;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.http.ContentDisposition;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartHttpServletRequest;

/**
 * The OpenAI Files API ({@code /v1/files}) on LLMate's own {@link FileStore} when no {@code openai-passthrough}
 * deployment is named for the request ({@code llmate.files.mode=auto}, the default): neither an {@code x-llmate-model}
 * header, a multipart {@code model} part, nor {@code llmate.openai-passthrough.default-model}. Then files are owned by
 * the API key (others get a 404) and the emulated {@code code_interpreter} reads its {@code file_ids} from here.
 * Otherwise the request is forwarded as before, and an id LLMate does not hold goes to the deployment that created it.
 * {@code mode=native} always uses the store, {@code mode=passthrough} never does.
 */
@RestController
@RequestMapping("/v1/files")
public class OpenAiFilesController {

    static final Set<String> PURPOSES = Set.of("assistants", "batch", "fine-tune", "vision", "user_data", "evals");
    private static final int MAX_LIST = 10_000;

    private final FileStore store;
    private final ObjectProvider<OpenAiPassthroughController> passthrough;
    private final LlmateProperties props;
    private final WireIdAffinity affinity;

    public OpenAiFilesController(FileStore store, ObjectProvider<OpenAiPassthroughController> passthrough,
            LlmateProperties props, WireIdAffinity affinity) {
        this.store = store;
        this.passthrough = passthrough;
        this.props = props;
        this.affinity = affinity;
    }

    @PostMapping
    public ResponseEntity<Object> upload(HttpServletRequest req, HttpServletResponse http) throws IOException {
        String modelPart = textPart(req, "model");
        if (forwards(req, modelPart != null && !modelPart.isBlank())) {
            return forward(req, http);
        }
        String purpose = textPart(req, "purpose");
        if (purpose == null || purpose.isBlank()) {
            throw new OpenAiController.OpenAiBadRequest("Missing required parameter: 'purpose'.", "purpose",
                    "missing_required_parameter");
        }
        if (!PURPOSES.contains(purpose)) {
            throw new OpenAiController.OpenAiBadRequest("'" + purpose + "' is not one of " + new java.util.TreeSet<>(PURPOSES)
                    + " - 'purpose'", "purpose", "invalid_value");
        }
        Long ttl = expiresAfter(req);
        long max = store.config().getMaxBytes();
        String filename;
        byte[] data;
        if (req instanceof MultipartHttpServletRequest mp && mp.getFile("file") != null) {
            var f = mp.getFile("file");
            if (f.getSize() > max) {
                throw tooLarge(max);
            }
            filename = f.getOriginalFilename();
            data = f.getBytes();
        } else {
            Part part = part(req, "file");
            if (part == null || part.getSubmittedFileName() == null) {
                throw new OpenAiController.OpenAiBadRequest("Missing required parameter: 'file'.", "file",
                        "missing_required_parameter");
            }
            if (part.getSize() > max) {
                throw tooLarge(max);
            }
            filename = part.getSubmittedFileName();
            try (var in = part.getInputStream()) {
                data = in.readAllBytes();
            }
        }
        if (filename == null || filename.isBlank()) {
            filename = "file";
        }
        // the name only, as OpenAI keeps it: no directories
        filename = filename.substring(Math.max(filename.lastIndexOf('/'), filename.lastIndexOf('\\')) + 1);
        try {
            return json(FileStore.object(store.put(owner(req), filename, purpose, data, ttl)));
        } catch (FileStore.QuotaExceeded e) {
            throw new OpenAiController.OpenAiBadRequest(e.getMessage(), "file", "quota_exceeded");
        }
    }

    @GetMapping
    public ResponseEntity<Object> list(HttpServletRequest req, HttpServletResponse http,
            @RequestParam(required = false) String purpose, @RequestParam(defaultValue = "10000") int limit,
            @RequestParam(defaultValue = "desc") String order, @RequestParam(required = false) String after) throws IOException {
        if (forwards(req, false)) {
            return forward(req, http);
        }
        List<Map<String, Object>> items = new ArrayList<>(store.list(owner(req)).stream()
                .filter(f -> purpose == null || purpose.equals(f.purpose())).map(FileStore::object).toList());
        if ("desc".equalsIgnoreCase(order)) {
            Collections.reverse(items);
        }
        if (after != null) {
            int i = OpenAiListPagination.indexOf(items, after);
            if (i < 0) {
                throw new OpenAiController.OpenAiBadRequest("File with id '" + after + "' not found.", "after", null);
            }
            items = items.subList(i + 1, items.size());
        }
        int n = Math.max(1, Math.min(limit, MAX_LIST));
        return json(OpenAiListPagination.envelope(items.subList(0, Math.min(n, items.size())), items.size() > n));
    }

    @GetMapping("/{id}")
    public ResponseEntity<Object> get(@PathVariable String id, HttpServletRequest req, HttpServletResponse http) throws IOException {
        var f = store.get(owner(req), id);
        if (f.isEmpty()) {
            return forwardOrNotFound(req, http, id);
        }
        return json(FileStore.object(f.get()));
    }

    @GetMapping("/{id}/content")
    public ResponseEntity<Object> content(@PathVariable String id, HttpServletRequest req, HttpServletResponse http)
            throws IOException {
        String owner = owner(req);
        var f = store.get(owner, id);
        var data = f.isEmpty() ? java.util.Optional.<byte[]>empty() : store.content(owner, id);
        if (data.isEmpty()) {
            return forwardOrNotFound(req, http, id);
        }
        return ResponseEntity.ok().contentType(MediaType.APPLICATION_OCTET_STREAM)
                .header("Content-Disposition", ContentDisposition.attachment()
                        .filename(f.get().filename(), StandardCharsets.UTF_8).build().toString())
                .body(data.get());
    }

    @DeleteMapping("/{id}")
    public ResponseEntity<Object> delete(@PathVariable String id, HttpServletRequest req, HttpServletResponse http)
            throws IOException {
        if (!store.delete(owner(req), id)) {
            return forwardOrNotFound(req, http, id);
        }
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", id);
        m.put("object", "file");
        m.put("deleted", true);
        return json(m);
    }

    /** True when the request goes to an openai-passthrough deployment rather than the store. */
    private boolean forwards(HttpServletRequest req, boolean modelInBody) {
        String mode = props.getFiles().getMode();
        if ("native".equalsIgnoreCase(mode)) {
            return false;
        }
        if ("passthrough".equalsIgnoreCase(mode)) {
            return true;
        }
        String defaultModel = props.getOpenaiPassthrough().getDefaultModel();
        return modelInBody || req.getHeader("x-llmate-model") != null || defaultModel != null && !defaultModel.isBlank();
    }

    /** An id the store does not hold: forwarded when a deployment can be named (or created it), else a 404. */
    private ResponseEntity<Object> forwardOrNotFound(HttpServletRequest req, HttpServletResponse http, String id)
            throws IOException {
        String path = req.getRequestURI().substring(req.getRequestURI().indexOf("/v1/") + 3);
        boolean routable = !"native".equalsIgnoreCase(props.getFiles().getMode())
                && (affinity.lookup(path).isPresent() || forwards(req, false));
        if (!routable || passthrough.getIfAvailable() == null) {
            throw new OpenAiController.OpenAiNotFound("No such File object: " + id, "id");
        }
        return forward(req, http);
    }

    private ResponseEntity<Object> forward(HttpServletRequest req, HttpServletResponse http) throws IOException {
        OpenAiPassthroughController p = passthrough.getIfAvailable();
        if (p == null) {
            throw new OpenAiController.OpenAiBadRequest("no openai-passthrough route for /v1/files", null, "unsupported_parameter");
        }
        ResponseEntity<byte[]> r = p.forward(req, http);
        return r == null ? null : ResponseEntity.status(r.getStatusCode()).headers(r.getHeaders()).body(r.getBody());
    }

    /** {@code expires_after[anchor]=created_at} and {@code expires_after[seconds]} (1 hour to 30 days); null when absent. */
    private Long expiresAfter(HttpServletRequest req) throws IOException {
        String anchor = textPart(req, "expires_after[anchor]");
        String seconds = textPart(req, "expires_after[seconds]");
        if (anchor == null && seconds == null) {
            return null;
        }
        if (anchor != null && !"created_at".equals(anchor)) {
            throw new OpenAiController.OpenAiBadRequest("expires_after.anchor must be 'created_at'", "expires_after.anchor",
                    "invalid_value");
        }
        long s;
        try {
            s = Long.parseLong(seconds == null ? "" : seconds.trim());
        } catch (NumberFormatException e) {
            s = -1;
        }
        if (s < 3600 || s > 2_592_000) {
            throw new OpenAiController.OpenAiBadRequest("expires_after.seconds must be between 3600 and 2592000",
                    "expires_after.seconds", "invalid_value");
        }
        return s;
    }

    /** A form field of a multipart body, or null. */
    private static String textPart(HttpServletRequest req, String name) throws IOException {
        String v = req.getParameter(name);
        if (v != null) {
            return v;
        }
        Part p = part(req, name);
        if (p == null || p.getSubmittedFileName() != null) {
            return null;
        }
        try (var in = p.getInputStream()) {
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }

    private static Part part(HttpServletRequest req, String name) throws IOException {
        String type = req.getContentType();
        if (type == null || !type.toLowerCase().startsWith("multipart/")) {
            return null;
        }
        try {
            return req.getPart(name);
        } catch (jakarta.servlet.ServletException | IllegalStateException e) {
            throw new OpenAiController.OpenAiBadRequest("invalid multipart body: " + e.getMessage(), name, "invalid_request");
        }
    }

    private static OpenAiController.OpenAiBadRequest tooLarge(long max) {
        return new OpenAiController.OpenAiBadRequest("The file is larger than " + max + " bytes, the most this gateway stores.",
                "file", "invalid_value");
    }

    static String owner(HttpServletRequest req) {
        String auth = req.getHeader("Authorization");
        return CodeInterpreterService.ownerOf(auth == null ? Map.of() : Map.of("Authorization", auth));
    }

    private static ResponseEntity<Object> json(Object body) {
        return ResponseEntity.ok().contentType(MediaType.APPLICATION_JSON).body(body);
    }
}
