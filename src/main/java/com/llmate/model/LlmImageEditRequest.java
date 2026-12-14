package com.llmate.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.List;
import java.util.Map;

/**
 * An image edit of {@code /v1/images/edits}: the source images, an optional mask and the instruction, with the options of
 * the OpenAI multipart body. {@link #wire} is the caller's multipart body forwarded as is to an {@code openai-passthrough}
 * deployment (model part replaced); null when the edit is not raw.
 */
@Data
@Builder(toBuilder = true)
@NoArgsConstructor
@AllArgsConstructor
public class LlmImageEditRequest {
  private String provider;
  private String model;
  private String prompt;
  /** The {@code image} / {@code image[]} parts, in order. */
  @Builder.Default
  private List<ImageUpload> images = List.of();
  /** The {@code mask} part, or null. */
  private ImageUpload mask;
  private Integer n;
  private String size;
  private String quality;
  private String background;
  private String outputFormat;
  private String inputFidelity;
  private String responseFormat;
  @Builder.Default
  private Map<String, Object> options = Map.of();
  private LlmPassthroughRequest wire;

  /** One uploaded file part: its name, content type and bytes. */
  public record ImageUpload(String filename, String contentType, byte[] bytes) {
  }
}
