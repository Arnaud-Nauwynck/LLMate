package com.llmate.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;
import java.util.List;
import org.springframework.core.io.Resource;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class LlmTranscriptionRequest {
  private String provider;
  private String model;
  private Resource audioResource;
  private String language;
  private String prompt;
  private String responseFormat;
  private Float temperature;
  /** {@code word} / {@code segment} (OpenAI {@code timestamp_granularities[]}); null when not asked for. */
  private List<String> timestampGranularities;

  /** The request without timestamp granularities. */
  public LlmTranscriptionRequest(String provider, String model, Resource audioResource, String language, String prompt,
      String responseFormat, Float temperature) {
    this(provider, model, audioResource, language, prompt, responseFormat, temperature, null);
  }

  public static LlmTranscriptionRequest of(String provider, Resource audio) {
    return new LlmTranscriptionRequest(provider, "whisper-1", audio, null, null, "json", null);
  }
}
