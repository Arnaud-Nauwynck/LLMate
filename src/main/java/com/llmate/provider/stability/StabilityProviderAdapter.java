package com.llmate.provider.stability;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.exception.LlmErrorCode;
import com.llmate.exception.LlmException;
import com.llmate.model.LlmCapability;
import com.llmate.model.LlmImageRequest;
import com.llmate.model.LlmImageResponse;
import com.llmate.provider.LlmProviderAdapter;
import com.llmate.provider.ProviderErrorClassifier;
import com.llmate.routing.Deployment;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import org.springframework.stereotype.Component;

/**
 * Stability AI image generation on {@code POST {base-url}/v2beta/stable-image/generate/{core|ultra|sd3}} (multipart form,
 * JSON answer with a base64 {@code image}), (and image edits, see {@link #editImage}) only as a {@code llmate.model-list} deployment of {@code provider: stability}.
 * Model {@code core} / {@code ultra} pick that endpoint, any {@code sd3*} name goes to the {@code sd3} endpoint as its
 * {@code model} field. The API makes one image per call, so {@code n} calls are made. The OpenAI {@code size} becomes an
 * {@code aspect_ratio}; {@code quality} and {@code style} have no counterpart and are ignored. Response format is b64 only.
 */
public class StabilityProviderAdapter implements LlmProviderAdapter {

    static final String DEFAULT_BASE_URL = "https://api.stability.ai";
    static final String DEFAULT_MODEL = "core";
    private static final List<String> RATIOS = List.of("1:1", "16:9", "21:9", "2:3", "3:2", "4:5", "5:4", "9:16", "9:21");

    private static final ObjectMapper JSON = new ObjectMapper();

    private final String id;
    private final String baseUrl;
    private final String apiKey;
    private final String deploymentModel;
    private final Duration timeout;
    private final HttpClient http;

    public StabilityProviderAdapter(Deployment d, Duration httpTimeout) {
        this.id = d.id();
        String b = d.baseUrl() == null || d.baseUrl().isBlank() ? DEFAULT_BASE_URL : d.baseUrl();
        this.baseUrl = b.endsWith("/") ? b.substring(0, b.length() - 1) : b;
        this.apiKey = d.apiKey();
        this.deploymentModel = d.model();
        this.timeout = httpTimeout;
        this.http = HttpClient.newBuilder().connectTimeout(httpTimeout != null ? httpTimeout : Duration.ofSeconds(10)).build();
    }

    @Override
    public String providerId() {
        return id;
    }

    @Override
    public String displayName() {
        return "Stability AI";
    }

    @Override
    public Set<LlmCapability> capabilities() {
        return Set.of(LlmCapability.IMAGE_GENERATION);
    }

    @Override
    public com.llmate.model.LlmChatResponse chat(com.llmate.model.LlmChatRequest request) {
        throw new UnsupportedOperationException("Stability AI serves image generation only");
    }

    @Override
    public LlmImageResponse generateImage(LlmImageRequest request) {
        String model = request.getModel() != null ? request.getModel() : deploymentModel != null ? deploymentModel : DEFAULT_MODEL;
        int n = request.getN() != null ? Math.max(1, request.getN()) : 1;
        try {
            List<LlmImageResponse.GeneratedImage> images = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                JsonNode root = JSON.readTree(post(model, request));
                if (!root.path("image").isTextual()) {
                    throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST,
                            "Stability returned no image (finish_reason: " + root.path("finish_reason").asText("unknown") + ")");
                }
                images.add(new LlmImageResponse.GeneratedImage(null, root.path("image").asText(), null));
            }
            return new LlmImageResponse(providerId(), model, images, Instant.now());
        } catch (LlmException ex) {
            throw ex;
        } catch (Exception ex) {
            throw ProviderErrorClassifier.classify(providerId(), ex);
        }
    }

    /** Endpoint of a model name: {@code core}, {@code ultra}, or {@code sd3*} on the sd3 endpoint. */
    static String endpoint(String model) {
        String m = model.toLowerCase();
        return m.startsWith("sd3") ? "sd3" : m.startsWith("ultra") ? "ultra" : "core";
    }

    /** {@code aspect_ratio} closest to an OpenAI {@code WxH} size; null when the size is absent or unparseable. */
    static String aspectRatio(String size) {
        if (size == null || !size.matches("\\d+x\\d+")) {
            return null;
        }
        String[] wh = size.split("x");
        double target = Double.parseDouble(wh[0]) / Double.parseDouble(wh[1]);
        String best = null;
        double bestDiff = Double.MAX_VALUE;
        for (String r : RATIOS) {
            String[] p = r.split(":");
            double diff = Math.abs(Double.parseDouble(p[0]) / Double.parseDouble(p[1]) - target);
            if (diff < bestDiff) {
                bestDiff = diff;
                best = r;
            }
        }
        return best;
    }

    private String post(String model, LlmImageRequest request) throws Exception {
        String endpoint = endpoint(model);
        Map<String, String> form = new LinkedHashMap<>();
        form.put("prompt", request.getPrompt());
        form.put("output_format", "png");
        String ratio = aspectRatio(request.getSize());
        if (ratio != null) {
            form.put("aspect_ratio", ratio);
        }
        if ("sd3".equals(endpoint)) {
            form.put("model", model);
        }
        return postForm("/v2beta/stable-image/generate/" + endpoint, form, Map.of());
    }

    /**
     * Image edits: with a mask, the {@code edit/inpaint} endpoint (the OpenAI mask marks the area to repaint with transparent
     * pixels, Stability wants it white); without one, an sd3 {@code image-to-image} generation from the first source image.
     * One call per requested image. Variations, see {@link #varyImage}.
     */
    @Override
    public LlmImageResponse editImage(com.llmate.model.LlmImageEditRequest request) {
        if (request.getImages() == null || request.getImages().isEmpty()) {
            throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST, "an image edit needs a source image");
        }
        String model = request.getModel() != null ? request.getModel() : deploymentModel != null ? deploymentModel : DEFAULT_MODEL;
        int n = request.getN() != null ? Math.max(1, request.getN()) : 1;
        try {
            Map<String, String> form = new LinkedHashMap<>();
            Map<String, com.llmate.model.LlmImageEditRequest.ImageUpload> files = new LinkedHashMap<>();
            form.put("prompt", request.getPrompt());
            form.put("output_format", "png");
            files.put("image", request.getImages().get(0));
            String path;
            if (request.getMask() != null) {
                path = "/v2beta/stable-image/edit/inpaint";
                var m = request.getMask();
                files.put("mask", new com.llmate.model.LlmImageEditRequest.ImageUpload(m.filename(), m.contentType(),
                        whiteWhereTransparent(m.bytes())));
            } else {
                path = "/v2beta/stable-image/generate/sd3";
                form.put("mode", "image-to-image");
                form.put("strength", "0.7");
                form.put("model", model.toLowerCase().startsWith("sd3") ? model : "sd3.5-large");
            }
            List<LlmImageResponse.GeneratedImage> images = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                JsonNode root = JSON.readTree(postForm(path, form, files));
                if (!root.path("image").isTextual()) {
                    throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST,
                            "Stability returned no image (finish_reason: " + root.path("finish_reason").asText("unknown") + ")");
                }
                images.add(new LlmImageResponse.GeneratedImage(null, root.path("image").asText(), null));
            }
            return new LlmImageResponse(providerId(), model, images, Instant.now());
        } catch (LlmException ex) {
            throw ex;
        } catch (Exception ex) {
            throw ProviderErrorClassifier.classify(providerId(), ex);
        }
    }

    /** Strength of an image-to-image variation: how far the result may move away from the source (0 = same, 1 = new). */
    static final String VARIATION_STRENGTH = "0.6";
    static final String VARIATION_PROMPT = "A variation of this image: the same subject, composition and style, with new details.";

    /**
     * Image variations: Stability has no variation endpoint, so an sd3 {@code image-to-image} generation from the source
     * image with a generic prompt and a strength of {@value #VARIATION_STRENGTH}. The seed is left random, so the
     * {@code n} calls give different images. The output keeps the source's aspect ratio ({@code size} is ignored).
     */
    @Override
    public LlmImageResponse varyImage(com.llmate.model.LlmImageEditRequest request) {
        if (request.getImages() == null || request.getImages().isEmpty()) {
            throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST, "an image variation needs a source image");
        }
        if ("url".equals(request.getResponseFormat())) {
            throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST,
                    "response_format 'url' is not supported by Stability image variations; use 'b64_json'");
        }
        String model = request.getModel() != null ? request.getModel() : deploymentModel != null ? deploymentModel : DEFAULT_MODEL;
        String sd3 = model.toLowerCase().startsWith("sd3") ? model : "sd3.5-large";
        int n = request.getN() != null ? Math.max(1, request.getN()) : 1;
        try {
            Map<String, String> form = new LinkedHashMap<>();
            form.put("prompt", VARIATION_PROMPT);
            form.put("output_format", "png");
            form.put("mode", "image-to-image");
            form.put("strength", VARIATION_STRENGTH);
            form.put("model", sd3);
            Map<String, com.llmate.model.LlmImageEditRequest.ImageUpload> files = Map.of("image", request.getImages().get(0));
            List<LlmImageResponse.GeneratedImage> images = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                JsonNode root = JSON.readTree(postForm("/v2beta/stable-image/generate/sd3", form, files));
                if (!root.path("image").isTextual()) {
                    throw new LlmException(LlmErrorCode.LLM_BAD_REQUEST,
                            "Stability returned no image (finish_reason: " + root.path("finish_reason").asText("unknown") + ")");
                }
                images.add(new LlmImageResponse.GeneratedImage(null, root.path("image").asText(), null));
            }
            return new LlmImageResponse(providerId(), sd3, images, Instant.now());
        } catch (LlmException ex) {
            throw ex;
        } catch (Exception ex) {
            throw ProviderErrorClassifier.classify(providerId(), ex);
        }
    }

    /** An OpenAI edit mask (transparent = repaint) as a Stability mask (white = repaint); the bytes as they are if undecodable. */
    public static byte[] whiteWhereTransparent(byte[] png) {
        try {
            java.awt.image.BufferedImage in = javax.imageio.ImageIO.read(new java.io.ByteArrayInputStream(png));
            if (in == null || !in.getColorModel().hasAlpha()) {
                return png;
            }
            java.awt.image.BufferedImage out = new java.awt.image.BufferedImage(in.getWidth(), in.getHeight(),
                    java.awt.image.BufferedImage.TYPE_BYTE_GRAY);
            for (int y = 0; y < in.getHeight(); y++) {
                for (int x = 0; x < in.getWidth(); x++) {
                    int alpha = in.getRGB(x, y) >>> 24;
                    out.setRGB(x, y, alpha < 128 ? 0xFFFFFF : 0x000000);
                }
            }
            var bos = new java.io.ByteArrayOutputStream();
            javax.imageio.ImageIO.write(out, "png", bos);
            return bos.toByteArray();
        } catch (java.io.IOException | RuntimeException e) {
            return png;
        }
    }

    private String postForm(String path, Map<String, String> form, Map<String, com.llmate.model.LlmImageEditRequest.ImageUpload> files)
            throws Exception {
        String boundary = "llmate" + UUID.randomUUID().toString().replace("-", "");
        var bos = new java.io.ByteArrayOutputStream();
        for (var f : form.entrySet()) {
            bos.write(("--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + f.getKey() + "\"\r\n\r\n" + f.getValue()
                    + "\r\n").getBytes(StandardCharsets.UTF_8));
        }
        for (var f : files.entrySet()) {
            var u = f.getValue();
            bos.write(("--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + f.getKey() + "\"; filename=\""
                    + (u.filename() != null ? u.filename() : f.getKey() + ".png") + "\"\r\nContent-Type: "
                    + (u.contentType() != null ? u.contentType() : "image/png") + "\r\n\r\n").getBytes(StandardCharsets.UTF_8));
            bos.write(u.bytes());
            bos.write("\r\n".getBytes(StandardCharsets.UTF_8));
        }
        bos.write(("--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8));
        HttpRequest.Builder rb = HttpRequest.newBuilder(URI.create(baseUrl + path))
                .header("Content-Type", "multipart/form-data; boundary=" + boundary).header("Accept", "application/json")
                .header("Authorization", "Bearer " + apiKey)
                .POST(HttpRequest.BodyPublishers.ofByteArray(bos.toByteArray()));
        if (timeout != null) {
            rb.timeout(timeout);
        }
        HttpResponse<String> resp = http.send(rb.build(), HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() >= 400) {
            throw new org.springframework.web.client.HttpClientErrorException(
                    org.springframework.http.HttpStatusCode.valueOf(resp.statusCode()), resp.body());
        }
        return resp.body();
    }

    /** Factory for provider type {@code stability}. */
    @Component
    public static class Factory implements com.llmate.provider.ProviderClientFactory {
        @Override
        public String providerType() {
            return "stability";
        }

        @Override
        public LlmProviderAdapter create(Deployment deployment) {
            return new StabilityProviderAdapter(deployment, null);
        }

        @Override
        public LlmProviderAdapter create(Deployment deployment, Duration httpTimeout) {
            return new StabilityProviderAdapter(deployment, httpTimeout);
        }
    }
}
