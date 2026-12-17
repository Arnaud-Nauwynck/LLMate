package com.llmate.provider.googlegenai;

import com.llmate.model.LlmCapability;
import com.llmate.provider.openaicompat.OpenAiCompatibleProviderAdapter;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import java.util.Set;

/**
 * LLMate provider adapter for Google GenAI (Gemini API) — OpenAI-compatible
 * mode.
 *
 * <p>
 * Models: gemini-2.0-flash, gemini-1.5-pro, gemini-1.5-flash
 *
 * <p>
 * Uses the Google AI Studio API with OpenAI-compatible endpoint.
 */
@Component
@ConditionalOnProperty(name = "llmate.providers.googlegenai.enabled", havingValue = "true")
public class GoogleGenAiProviderAdapter extends OpenAiCompatibleProviderAdapter {

  private final String apiKey;
  /** The native API root ({@code .../v1beta}): the OpenAI-compatible base without its {@code /openai} suffix. */
  private final String nativeBase;

  public GoogleGenAiProviderAdapter(
      @Value("${llmate.providers.googlegenai.api-key:}") String apiKey,
      @Value("${llmate.providers.googlegenai.base-url:https://generativelanguage.googleapis.com/v1beta/openai}") String baseUrl) {
    super(apiKey, baseUrl);
    this.apiKey = apiKey;
    String b = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
    this.nativeBase = b.endsWith("/openai") ? b.substring(0, b.length() - "/openai".length()) : b;
  }

  private static final com.fasterxml.jackson.databind.ObjectMapper JSON = new com.fasterxml.jackson.databind.ObjectMapper();
  private static final String DEFAULT_IMAGE_MODEL = "imagen-4.0-generate-001";
  private static final String DEFAULT_EDIT_MODEL = "gemini-2.5-flash-image";
  /** Aspect ratios of Imagen, with their width / height. */
  private static final java.util.Map<String, Double> RATIOS = java.util.Map.of("1:1", 1.0, "3:4", 0.75, "4:3", 4.0 / 3,
      "9:16", 9.0 / 16, "16:9", 16.0 / 9);

  /** The Imagen aspect ratio closest to an OpenAI {@code size} such as {@code 1792x1024}; null for no size or {@code auto}. */
  static String aspectRatio(String size) {
    if (size == null || !size.matches("\\d+x\\d+")) {
      return null;
    }
    String[] wh = size.split("x");
    double r = Double.parseDouble(wh[0]) / Double.parseDouble(wh[1]);
    return RATIOS.entrySet().stream().min(java.util.Comparator.comparingDouble(e -> Math.abs(Math.log(e.getValue() / r))))
        .orElseThrow().getKey();
  }

  /**
   * Image generation on the native API: Imagen models ({@code :predict}, {@code sampleCount} = n, {@code aspectRatio}
   * from {@code size}) and Gemini image models ({@code :generateContent} with the IMAGE modality, one call per image).
   * Images come back as base64 ({@code b64_json}); Google serves no URLs.
   */
  @Override
  public com.llmate.model.LlmImageResponse generateImage(com.llmate.model.LlmImageRequest request) {
    String model = request.getModel() != null ? request.getModel() : DEFAULT_IMAGE_MODEL;
    int n = request.getN() != null ? request.getN() : 1;
    if ("url".equals(request.getOptions() == null ? null : request.getOptions().get("response_format"))) {
      // Google returns the image bytes only; no hosted URL exists to hand back
      throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST,
          "response_format 'url' is not supported by Google image generation; use 'b64_json'");
    }
    try {
      java.util.List<com.llmate.model.LlmImageResponse.GeneratedImage> images = new java.util.ArrayList<>();
      if (model.startsWith("gemini")) {
        for (int i = 0; i < n; i++) {
          var body = java.util.Map.of("contents", java.util.List.of(java.util.Map.of("parts",
              java.util.List.of(java.util.Map.of("text", request.getPrompt())))),
              "generationConfig", java.util.Map.of("responseModalities", java.util.List.of("TEXT", "IMAGE")));
          var root = JSON.readTree(post(":generateContent", model, body));
          for (var part : root.path("candidates").path(0).path("content").path("parts")) {
            if (part.path("inlineData").has("data")) {
              images.add(new com.llmate.model.LlmImageResponse.GeneratedImage(null, part.path("inlineData").path("data").asText(), null));
            }
          }
        }
      } else {
        java.util.Map<String, Object> params = new java.util.LinkedHashMap<>();
        params.put("sampleCount", n);
        String ratio = aspectRatio(request.getSize());
        if (ratio != null) {
          params.put("aspectRatio", ratio);
        }
        var body = java.util.Map.of("instances", java.util.List.of(java.util.Map.of("prompt", request.getPrompt())),
            "parameters", params);
        var root = JSON.readTree(post(":predict", model, body));
        for (var p : root.path("predictions")) {
          if (p.has("bytesBase64Encoded")) {
            images.add(new com.llmate.model.LlmImageResponse.GeneratedImage(null, p.path("bytesBase64Encoded").asText(), null));
          }
        }
      }
      if (images.isEmpty()) {
        throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST,
            "Google returned no image (the prompt may have been blocked by its safety filters)");
      }
      return new com.llmate.model.LlmImageResponse(providerId(), model, images, java.time.Instant.now());
    } catch (com.llmate.exception.LlmException ex) {
      throw ex;
    } catch (Exception ex) {
      throw mapException(ex);
    }
  }

  /**
   * Image edits on Gemini image models ({@code :generateContent}: the prompt, then each source image as {@code inlineData}).
   * The Gemini API has no mask parameter, so a mask is sent as one more image with an instruction to repaint only its
   * transparent area. Imagen's masked edit exists on Vertex only, so Imagen models are refused. One call per image.
   */
  @Override
  public com.llmate.model.LlmImageResponse editImage(com.llmate.model.LlmImageEditRequest request) {
    if (request.getImages() == null || request.getImages().isEmpty()) {
      throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST,
          "an image edit needs a source image");
    }
    String model = request.getModel() != null ? request.getModel() : DEFAULT_EDIT_MODEL;
    if (!model.startsWith("gemini")) {
      throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST,
          "Image edits on Google need a Gemini image model (e.g. " + DEFAULT_EDIT_MODEL + "); Imagen edits exist on Vertex AI only");
    }
    if ("url".equals(request.getResponseFormat())) {
      throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST,
          "response_format 'url' is not supported by Google image edits; use 'b64_json'");
    }
    int n = request.getN() != null ? Math.max(1, request.getN()) : 1;
    try {
      java.util.List<Object> parts = new java.util.ArrayList<>();
      String prompt = request.getPrompt();
      if (request.getMask() != null) {
        prompt += "\n\nThe last image is a mask: change only the area where the mask is transparent and keep the rest unchanged.";
      }
      parts.add(java.util.Map.of("text", prompt));
      for (var img : request.getImages()) {
        parts.add(inlineImage(img));
      }
      if (request.getMask() != null) {
        parts.add(inlineImage(request.getMask()));
      }
      var body = java.util.Map.of("contents", java.util.List.of(java.util.Map.of("parts", parts)),
          "generationConfig", java.util.Map.of("responseModalities", java.util.List.of("TEXT", "IMAGE")));
      java.util.List<com.llmate.model.LlmImageResponse.GeneratedImage> images = new java.util.ArrayList<>();
      for (int i = 0; i < n; i++) {
        var root = JSON.readTree(post(":generateContent", model, body));
        for (var part : root.path("candidates").path(0).path("content").path("parts")) {
          if (part.path("inlineData").has("data")) {
            images.add(new com.llmate.model.LlmImageResponse.GeneratedImage(null, part.path("inlineData").path("data").asText(), null));
          }
        }
      }
      if (images.isEmpty()) {
        throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST,
            "Google returned no image (the prompt may have been blocked by its safety filters)");
      }
      return new com.llmate.model.LlmImageResponse(providerId(), model, images, java.time.Instant.now());
    } catch (com.llmate.exception.LlmException ex) {
      throw ex;
    } catch (Exception ex) {
      throw mapException(ex);
    }
  }

  private static java.util.Map<String, Object> inlineImage(com.llmate.model.LlmImageEditRequest.ImageUpload u) {
    return java.util.Map.of("inlineData", java.util.Map.of(
        "mimeType", u.contentType() != null ? u.contentType() : "image/png",
        "data", java.util.Base64.getEncoder().encodeToString(u.bytes())));
  }

  private String post(String method, String model, Object body) throws java.io.IOException, InterruptedException {
    var http = java.net.http.HttpRequest.newBuilder(java.net.URI.create(nativeBase + "/models/" + model + method))
        .header("Content-Type", "application/json").header("x-goog-api-key", apiKey)
        .POST(java.net.http.HttpRequest.BodyPublishers.ofString(JSON.writeValueAsString(body))).build();
    var resp = java.net.http.HttpClient.newHttpClient().send(http, java.net.http.HttpResponse.BodyHandlers.ofString());
    if (resp.statusCode() >= 400) {
      throw new org.springframework.web.client.HttpClientErrorException(
          org.springframework.http.HttpStatusCode.valueOf(resp.statusCode()), resp.body());
    }
    return resp.body();
  }

  @Override
  public String providerId() {
    return "googlegenai";
  }

  @Override
  public String displayName() {
    return "Google GenAI";
  }

  @Override
  public Set<LlmCapability> capabilities() {
    return Set.of(LlmCapability.CHAT, LlmCapability.STREAMING, LlmCapability.TOOL_CALLING, LlmCapability.VISION, LlmCapability.JSON_MODE, LlmCapability.EMBEDDINGS,
        LlmCapability.IMAGE_GENERATION);
  }
}
