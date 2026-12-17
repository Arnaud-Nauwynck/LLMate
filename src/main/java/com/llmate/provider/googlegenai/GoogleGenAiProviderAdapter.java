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

  static final String DEFAULT_AUDIO_MODEL = "gemini-2.5-flash";
  /** Gemini caps an inline request at 20 MB; base64 grows the audio by a third. */
  static final int MAX_INLINE_AUDIO_BYTES = 14 * 1024 * 1024;
  private static final java.util.Map<String, String> AUDIO_TYPES = java.util.Map.of("wav", "audio/wav", "mp3", "audio/mp3",
      "mpeg", "audio/mp3", "mpga", "audio/mp3", "aiff", "audio/aiff", "aac", "audio/aac", "ogg", "audio/ogg",
      "flac", "audio/flac", "m4a", "audio/mp4", "webm", "audio/webm");

  /**
   * Transcription on a Gemini model ({@code :generateContent} with the audio inline and an instruction). {@code json}
   * and {@code text} ask for the plain transcript; {@code verbose_json}, {@code srt}, {@code vtt} and
   * {@code diarized_json} ask for JSON segments (start/end in seconds, and the speaker for {@code diarized_json})
   * through a response schema. Gemini's timestamps are approximate and it gives no word timestamps. The OpenAI
   * {@code prompt} is passed as context, {@code temperature} as is. Audio over ~14 MB does not fit inline: it is
   * uploaded through the Files API (resumable upload), referenced as {@code fileData}, and deleted after the call.
   */
  @Override
  public com.llmate.model.LlmTranscriptionResponse transcribe(com.llmate.model.LlmTranscriptionRequest request) {
    String lang = request.getLanguage();
    String task = "Transcribe this audio verbatim, in the language that is spoken"
        + (lang != null && !lang.isBlank() ? " (" + lang + ")" : "") + ".";
    return audioCall(request, task, false);
  }

  /** Translation of the audio into English text, as {@link #transcribe} but with an instruction to translate. */
  @Override
  public com.llmate.model.LlmTranscriptionResponse translate(com.llmate.model.LlmTranscriptionRequest request) {
    return audioCall(request, "Translate the speech in this audio into English and write the English text.", true);
  }

  private com.llmate.model.LlmTranscriptionResponse audioCall(com.llmate.model.LlmTranscriptionRequest request,
      String task, boolean english) {
    String m = request.getModel();
    String model = m == null || m.isBlank() || m.startsWith("whisper") || m.startsWith("gpt-") ? DEFAULT_AUDIO_MODEL : m;
    String fmt = request.getResponseFormat() == null ? "json" : request.getResponseFormat();
    boolean segmented = java.util.Set.of("verbose_json", "srt", "vtt", "diarized_json").contains(fmt);
    boolean diarize = "diarized_json".equals(fmt);
    try {
      byte[] audio = request.getAudioResource().getContentAsByteArray();
      String mimeType = audioType(request.getAudioResource().getFilename());
      UploadedFile uploaded = audio.length > MAX_INLINE_AUDIO_BYTES ? uploadFile(audio, mimeType) : null;
      try {
        StringBuilder instr = new StringBuilder(task);
        if (segmented) {
          instr.append(" Split it into segments of one or a few sentences, with the start and end time of each in seconds")
              .append(diarize ? ", and label each speaker A, B, C... in order of first appearance." : ".")
              .append(" Also give the ISO-639-1 code of the spoken language.");
        } else {
          instr.append(" Answer with the text only, without any comment, heading or timestamp.");
        }
        if (request.getPrompt() != null && !request.getPrompt().isBlank()) {
          instr.append("\n\nContext (spelling of names and terms, preceding text): ").append(request.getPrompt());
        }
        java.util.Map<String, Object> gen = new java.util.LinkedHashMap<>();
        if (request.getTemperature() != null) {
          gen.put("temperature", request.getTemperature());
        }
        if (segmented) {
          java.util.Map<String, Object> segProps = new java.util.LinkedHashMap<>();
          segProps.put("start", java.util.Map.of("type", "NUMBER"));
          segProps.put("end", java.util.Map.of("type", "NUMBER"));
          segProps.put("text", java.util.Map.of("type", "STRING"));
          java.util.List<String> req = new java.util.ArrayList<>(java.util.List.of("start", "end", "text"));
          if (diarize) {
            segProps.put("speaker", java.util.Map.of("type", "STRING"));
            req.add("speaker");
          }
          gen.put("responseMimeType", "application/json");
          gen.put("responseSchema", java.util.Map.of("type", "OBJECT",
              "properties", java.util.Map.of("language", java.util.Map.of("type", "STRING"),
                  "segments", java.util.Map.of("type", "ARRAY", "items",
                      java.util.Map.of("type", "OBJECT", "properties", segProps, "required", req))),
              "required", java.util.List.of("segments")));
        }
        java.util.Map<String, Object> body = new java.util.LinkedHashMap<>();
        body.put("contents", java.util.List.of(java.util.Map.of("parts", java.util.List.of(
            java.util.Map.of("text", instr.toString()),
            uploaded != null
                ? java.util.Map.of("fileData", java.util.Map.of("mimeType", mimeType, "fileUri", uploaded.uri()))
                : java.util.Map.of("inlineData", java.util.Map.of("mimeType", mimeType,
                    "data", java.util.Base64.getEncoder().encodeToString(audio)))))));
        if (!gen.isEmpty()) {
          body.put("generationConfig", gen);
        }
        var root = JSON.readTree(post(":generateContent", model, body));
        return parseAudio(root, model, segmented, diarize, english ? "en" : request.getLanguage());
      } finally {
        if (uploaded != null) {
          deleteFile(uploaded.name());
        }
      }
    } catch (com.llmate.exception.LlmException ex) {
      throw ex;
    } catch (Exception ex) {
      throw mapException(ex);
    }
  }

  /** A file of the Files API: its resource name ({@code files/abc}) and its URI for {@code fileData}. */
  record UploadedFile(String name, String uri) { }

  /** Longest wait for an uploaded file to leave the PROCESSING state. */
  static final java.time.Duration FILE_PROCESSING_WAIT = java.time.Duration.ofMinutes(5);

  /**
   * Resumable upload on {@code POST {root}/upload/v1beta/files}: a start request with the size and type gives the
   * session URL in {@code x-goog-upload-url}, the bytes are sent there with {@code upload, finalize}; the file is then
   * polled until it is ACTIVE.
   */
  UploadedFile uploadFile(byte[] data, String mimeType) throws Exception {
    java.net.URI base = java.net.URI.create(nativeBase);
    String root = base.getScheme() + "://" + base.getRawAuthority();
    var client = java.net.http.HttpClient.newHttpClient();
    var start = java.net.http.HttpRequest.newBuilder(java.net.URI.create(root + "/upload" + base.getRawPath() + "/files"))
        .header("x-goog-api-key", apiKey).header("Content-Type", "application/json")
        .header("X-Goog-Upload-Protocol", "resumable").header("X-Goog-Upload-Command", "start")
        .header("X-Goog-Upload-Header-Content-Length", String.valueOf(data.length))
        .header("X-Goog-Upload-Header-Content-Type", mimeType)
        .POST(java.net.http.HttpRequest.BodyPublishers.ofString("{\"file\":{\"display_name\":\"llmate-audio\"}}")).build();
    var started = client.send(start, java.net.http.HttpResponse.BodyHandlers.ofString());
    check(started);
    String session = started.headers().firstValue("x-goog-upload-url").orElseThrow(() -> new com.llmate.exception.LlmException(
        com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST, "Google Files API returned no upload URL"));
    var put = java.net.http.HttpRequest.newBuilder(java.net.URI.create(session)).header("x-goog-api-key", apiKey)
        .header("X-Goog-Upload-Offset", "0").header("X-Goog-Upload-Command", "upload, finalize")
        .POST(java.net.http.HttpRequest.BodyPublishers.ofByteArray(data)).build();
    var done = client.send(put, java.net.http.HttpResponse.BodyHandlers.ofString());
    check(done);
    var file = JSON.readTree(done.body()).path("file");
    String name = file.path("name").asText(null);
    String uri = file.path("uri").asText(null);
    if (name == null || uri == null) {
      throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST,
          "Google Files API returned no file name or URI");
    }
    long deadline = System.nanoTime() + FILE_PROCESSING_WAIT.toNanos();
    String state = file.path("state").asText("ACTIVE");
    while ("PROCESSING".equals(state)) {
      if (System.nanoTime() > deadline) {
        deleteFile(name);
        throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_TIMEOUT,
            "Google file " + name + " still PROCESSING after " + FILE_PROCESSING_WAIT.toMinutes() + " minutes");
      }
      Thread.sleep(1000);
      var get = java.net.http.HttpRequest.newBuilder(java.net.URI.create(nativeBase + "/" + name))
          .header("x-goog-api-key", apiKey).GET().build();
      var r = client.send(get, java.net.http.HttpResponse.BodyHandlers.ofString());
      check(r);
      state = JSON.readTree(r.body()).path("state").asText("ACTIVE");
    }
    if ("FAILED".equals(state)) {
      deleteFile(name);
      throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST,
          "Google could not process the uploaded audio (file state FAILED)");
    }
    return new UploadedFile(name, uri);
  }

  /** Best-effort delete of an uploaded file; Google expires files after 48 hours anyway. */
  private void deleteFile(String name) {
    try {
      var del = java.net.http.HttpRequest.newBuilder(java.net.URI.create(nativeBase + "/" + name))
          .header("x-goog-api-key", apiKey).DELETE().build();
      java.net.http.HttpClient.newHttpClient().send(del, java.net.http.HttpResponse.BodyHandlers.discarding());
    } catch (InterruptedException ex) {
      Thread.currentThread().interrupt();
    } catch (Exception ex) {
      // left to expire
    }
  }

  private static void check(java.net.http.HttpResponse<String> resp) {
    if (resp.statusCode() >= 400) {
      throw new org.springframework.web.client.HttpClientErrorException(
          org.springframework.http.HttpStatusCode.valueOf(resp.statusCode()), resp.body());
    }
  }

  com.llmate.model.LlmTranscriptionResponse parseAudio(com.fasterxml.jackson.databind.JsonNode root, String model,
      boolean segmented, boolean diarize, String language) throws java.io.IOException {
    StringBuilder out = new StringBuilder();
    for (var part : root.path("candidates").path(0).path("content").path("parts")) {
      if (part.has("text") && !part.path("thought").asBoolean(false)) {
        out.append(part.path("text").asText());
      }
    }
    if (out.isEmpty()) {
      throw new com.llmate.exception.LlmException(com.llmate.exception.LlmErrorCode.LLM_BAD_REQUEST,
          "Google returned no transcript (finishReason " + root.path("candidates").path(0).path("finishReason").asText("none") + ")");
    }
    com.llmate.model.LlmTranscriptionResponse.TokenUsage usage = null;
    var um = root.path("usageMetadata");
    if (um.has("promptTokenCount")) {
      long audioTokens = 0;
      for (var d : um.path("promptTokensDetails")) {
        if ("AUDIO".equals(d.path("modality").asText())) {
          audioTokens += d.path("tokenCount").asLong();
        }
      }
      usage = new com.llmate.model.LlmTranscriptionResponse.TokenUsage(audioTokens,
          um.path("promptTokenCount").asLong() - audioTokens,
          um.path("candidatesTokenCount").asLong() + um.path("thoughtsTokenCount").asLong());
    }
    if (!segmented) {
      return new com.llmate.model.LlmTranscriptionResponse(providerId(), model, out.toString().strip(), language, null,
          java.util.List.of(), usage, null);
    }
    var json = JSON.readTree(out.toString());
    java.util.List<com.llmate.model.LlmTranscriptionResponse.Segment> segments = new java.util.ArrayList<>();
    StringBuilder text = new StringBuilder();
    int i = 0;
    for (var s : json.path("segments")) {
      String t = s.path("text").asText().strip();
      segments.add(new com.llmate.model.LlmTranscriptionResponse.Segment(i++, s.path("start").asDouble(),
          s.path("end").asDouble(), t, diarize && s.hasNonNull("speaker") ? s.path("speaker").asText() : null));
      if (!t.isEmpty()) {
        text.append(text.isEmpty() ? "" : " ").append(t);
      }
    }
    String lang = language != null && !language.isBlank() ? language : json.path("language").asText(null);
    Double duration = segments.isEmpty() ? null : segments.get(segments.size() - 1).getEnd();
    return new com.llmate.model.LlmTranscriptionResponse(providerId(), model, text.toString(), lang, duration,
        segments, usage, null);
  }

  static String audioType(String filename) {
    if (filename != null && filename.lastIndexOf('.') >= 0) {
      String t = AUDIO_TYPES.get(filename.substring(filename.lastIndexOf('.') + 1).toLowerCase(java.util.Locale.ROOT));
      if (t != null) {
        return t;
      }
    }
    return "audio/wav";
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
        LlmCapability.IMAGE_GENERATION, LlmCapability.AUDIO_TRANSCRIPTION);
  }
}
