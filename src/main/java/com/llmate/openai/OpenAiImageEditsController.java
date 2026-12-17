package com.llmate.openai;

import com.llmate.config.LlmateProperties;
import com.llmate.exception.LlmNoDeploymentException;
import com.llmate.exception.LlmNoProviderFoundException;
import com.llmate.gateway.LlmGateway;
import com.llmate.model.LlmImageEditRequest;
import com.llmate.model.LlmImageEditRequest.ImageUpload;
import com.llmate.model.LlmImageResponse;
import com.llmate.model.LlmPassthroughRequest;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import jakarta.servlet.http.Part;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * OpenAI {@code /v1/images/edits} (multipart: {@code image} / {@code image[]}, {@code mask}, {@code prompt}, ...), routed
 * through {@link LlmGateway#editImageWithMeta} to the adapter's {@code editImage}. An {@code openai-passthrough} deployment
 * gets the caller's multipart as is (model part replaced). A body that is not multipart is left to the passthrough
 * catch-all. A streamed edit ({@code stream=true}) is relayed by the catch-all when an openai-passthrough deployment
 * serves the model; otherwise the adapter edits as usual and the images are sent as {@code image_edit.completed} SSE
 * events (no {@code image_edit.partial_image}: the providers give no partial frames, {@code partial_images} is a maximum).
 */
@RestController
@RequestMapping("/v1")
public class OpenAiImageEditsController {

    private static final Set<String> OPTIONS = Set.of("output_compression", "moderation", "user");

    private final LlmGateway gateway;
    private final LlmateProperties props;
    private final OpenAiPassthroughController passthrough;

    public OpenAiImageEditsController(LlmGateway gateway, LlmateProperties props, OpenAiPassthroughController passthrough) {
        this.gateway = gateway;
        this.props = props;
        this.passthrough = passthrough;
    }

    @PostMapping("/images/edits")
    public ResponseEntity<?> imageEdits(HttpServletRequest http, HttpServletResponse httpResponse) throws IOException {
        return imageRequest(http, httpResponse, false);
    }

    /** {@code /v1/images/variations}: the one source image (multipart), no prompt; routed as the edits are. */
    @PostMapping("/images/variations")
    public ResponseEntity<?> imageVariations(HttpServletRequest http, HttpServletResponse httpResponse) throws IOException {
        return imageRequest(http, httpResponse, true);
    }

    private ResponseEntity<?> imageRequest(HttpServletRequest http, HttpServletResponse httpResponse, boolean variation)
            throws IOException {
        String contentType = http.getContentType();
        if (contentType == null || !contentType.toLowerCase().startsWith("multipart/")) {
            return passthrough.forward(http, httpResponse);
        }
        Map<String, String> fields = new LinkedHashMap<>();
        List<ImageUpload> images = new ArrayList<>();
        ImageUpload mask = null;
        try {
            for (Part part : http.getParts()) {
                byte[] bytes;
                try (var in = part.getInputStream()) {
                    bytes = in.readAllBytes();
                }
                String name = part.getName();
                if ("image".equals(name) || "image[]".equals(name)) {
                    images.add(new ImageUpload(part.getSubmittedFileName(), part.getContentType(), bytes));
                } else if ("mask".equals(name)) {
                    mask = new ImageUpload(part.getSubmittedFileName(), part.getContentType(), bytes);
                } else if (part.getSubmittedFileName() == null) {
                    fields.put(name, new String(bytes, StandardCharsets.UTF_8).trim());
                }
            }
        } catch (jakarta.servlet.ServletException e) {
            throw new OpenAiController.OpenAiBadRequest("invalid multipart body: " + e.getMessage(), null, "invalid_request");
        }
        boolean stream = "true".equalsIgnoreCase(fields.get("stream"));
        if (stream) {
            try {
                return passthrough.forward(http, httpResponse);
            } catch (LlmNoProviderFoundException | LlmNoDeploymentException | UnsupportedOperationException e) {
                if (variation) {
                    throw new OpenAiController.OpenAiBadRequest("'stream' on image variations needs an openai-passthrough deployment",
                            "stream", "unsupported_parameter");
                }
                // no openai-passthrough deployment: edited below, the answer sent as SSE events
            }
        }
        String model = firstNonBlank(http.getHeader("x-llmate-model"), fields.get("model"),
                props.getOpenaiPassthrough().getDefaultModel());
        if (model == null) {
            throw new OpenAiController.OpenAiBadRequest("'model' is a required property", "model", "missing_required_parameter");
        }
        if (images.isEmpty()) {
            throw new OpenAiController.OpenAiBadRequest("'image' is a required property", "image", "missing_required_parameter");
        }
        String prompt = fields.get("prompt");
        if (!variation && (prompt == null || prompt.isBlank())) {
            throw new OpenAiController.OpenAiBadRequest("'prompt' is a required property", "prompt", "missing_required_parameter");
        }
        Map<String, Object> options = new LinkedHashMap<>();
        for (String k : OPTIONS) {
            if (fields.get(k) != null) {
                options.put(k, fields.get(k));
            }
        }
        // the caller's multipart as it arrived, for an openai-passthrough deployment; its model part replaced per deployment
        var mp = MultipartBody.of(http);
        var wire = new LlmPassthroughRequest("POST", variation ? "/images/variations" : "/images/edits", null, mp.contentType(), mp.build().apply(null),
                fields.containsKey("model") ? mp.build() : null, false);
        LlmImageEditRequest req = LlmImageEditRequest.builder()
                .model(model)
                .prompt(prompt)
                .images(images)
                .mask(mask)
                .n(fields.get("n") == null ? null : Integer.valueOf(fields.get("n")))
                .size(fields.get("size"))
                .quality(fields.get("quality"))
                .background(fields.get("background"))
                .outputFormat(fields.get("output_format"))
                .inputFidelity(fields.get("input_fidelity"))
                .responseFormat(fields.get("response_format"))
                .options(options)
                .wire(wire)
                .build();
        var refusal = new OpenAiController.OpenAiBadRequest((variation ? "image variations" : "image edits")
                + " need an openai-passthrough deployment of the model (or an adapter that "
                + (variation ? "varies" : "edits") + " images)", "model", "unsupported_parameter");
        com.llmate.gateway.NonChatCallLoop.OpResult<LlmImageResponse> meta;
        try {
            meta = variation ? gateway.varyImageWithMeta(req, null, null, Set.of())
                    : gateway.editImageWithMeta(req, null, null, Set.of());
        } catch (LlmNoProviderFoundException | LlmNoDeploymentException | UnsupportedOperationException e) {
            throw refusal;
        }
        LlmImageResponse r = meta.value();
        gateway.recordSpendOfServed(meta.servedBy(),
                gateway.imageCostOfServed(meta.servedBy(), r.getImages().size(), req.getSize(), req.getQuality()));
        var ok = OpenAiController.withRateLimit(ResponseEntity.ok(), gateway, meta.servedBy())
                .contentType(MediaType.APPLICATION_JSON);
        if (stream) {
            return streamCompleted(r, req, fields, ok, httpResponse);
        }
        if (r.getWireBody() != null) {
            return ok.body(r.getWireBody());
        }
        List<Map<String, Object>> data = new ArrayList<>();
        for (var img : r.getImages()) {
            Map<String, Object> d = new LinkedHashMap<>();
            if (img.getB64Json() != null) {
                d.put("b64_json", img.getB64Json());
            }
            if (img.getUrl() != null) {
                d.put("url", img.getUrl());
            }
            if (img.getRevisedPrompt() != null) {
                d.put("revised_prompt", img.getRevisedPrompt());
            }
            data.add(d);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("created", r.getCreatedAt() != null ? r.getCreatedAt().getEpochSecond() : System.currentTimeMillis() / 1000);
        out.put("data", data);
        return ok.body(out);
    }

    /** The edited images as {@code image_edit.completed} events, written straight to the servlet response. */
    private ResponseEntity<?> streamCompleted(LlmImageResponse r, LlmImageEditRequest req, Map<String, String> fields,
            ResponseEntity.BodyBuilder ok, HttpServletResponse http) throws IOException {
        ok.build().getHeaders().forEach((k, v) -> v.forEach(x -> http.addHeader(k, x)));
        http.setStatus(200);
        http.setContentType("text/event-stream");
        http.setCharacterEncoding("UTF-8");
        long created = r.getCreatedAt() != null ? r.getCreatedAt().getEpochSecond() : System.currentTimeMillis() / 1000;
        var mapper = new com.fasterxml.jackson.databind.ObjectMapper();
        try (var os = http.getOutputStream()) {
            for (var img : r.getImages()) {
                Map<String, Object> ev = new LinkedHashMap<>();
                ev.put("type", "image_edit.completed");
                ev.put("b64_json", img.getB64Json());
                ev.put("created_at", created);
                ev.put("size", req.getSize() != null ? req.getSize() : "auto");
                ev.put("quality", req.getQuality() != null ? req.getQuality() : "auto");
                ev.put("background", req.getBackground() != null ? req.getBackground() : "auto");
                ev.put("output_format", req.getOutputFormat() != null ? req.getOutputFormat() : "png");
                ev.put("model", r.getModel() != null ? r.getModel() : req.getModel());
                if (fields.get("user") != null) {
                    ev.put("safety_identifier", fields.get("user"));
                }
                // the providers bill per image, not by token
                ev.put("usage", Map.of("total_tokens", 0, "input_tokens", 0, "output_tokens", 0,
                        "input_tokens_details", Map.of("text_tokens", 0, "image_tokens", 0)));
                os.write(("event: image_edit.completed\ndata: " + mapper.writeValueAsString(ev) + "\n\n")
                        .getBytes(StandardCharsets.UTF_8));
                os.flush();
            }
        }
        return null;
    }

    private static String firstNonBlank(String... vs) {
        for (String v : vs) {
            if (v != null && !v.isBlank()) {
                return v.trim();
            }
        }
        return null;
    }
}
