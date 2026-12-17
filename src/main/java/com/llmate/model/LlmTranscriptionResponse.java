package com.llmate.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.List;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class LlmTranscriptionResponse {
  private String provider;
  private String model;
  private String text;
  private String language;
  private Double duration;
  private List<Segment> segments;
  /** Token usage when the provider bills by token (gpt-4o-transcribe); null for per-second models (whisper). */
  private TokenUsage tokenUsage;
  /** Word timestamps when asked for (verbose_json with timestamp_granularities[]=word); null otherwise. */
  private List<Word> words;

  public LlmTranscriptionResponse(String provider, String model, String text, String language, Double duration,
      List<Segment> segments) {
    this(provider, model, text, language, duration, segments, null, null);
  }

  public LlmTranscriptionResponse(String provider, String model, String text, String language, Double duration,
      List<Segment> segments, TokenUsage tokenUsage) {
    this(provider, model, text, language, duration, segments, tokenUsage, null);
  }

  /** Input tokens split into audio and text, and the output tokens. */
  public record TokenUsage(long audioTokens, long textTokens, long outputTokens) { }

  @Data
  @Builder
  @NoArgsConstructor
  @AllArgsConstructor
  public static class Word {
    private String word;
    private double start;
    private double end;
  }

  @Data
  @Builder
  @NoArgsConstructor
  @AllArgsConstructor
  public static class Segment {
    private int id;
    private double start;
    private double end;
    private String text;
    /** Speaker label of a diarized transcription ({@code diarized_json}); null otherwise. */
    @com.fasterxml.jackson.annotation.JsonInclude(com.fasterxml.jackson.annotation.JsonInclude.Include.NON_NULL)
    private String speaker;

    public Segment(int id, double start, double end, String text) {
      this(id, start, end, text, null);
    }
  }
}
