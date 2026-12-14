package com.llmate.model;

import java.util.Map;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class LlmChoice {
  private int index;
  private LlmMessage message;
  private String finishReason;
  /** The choice's {@code logprobs} object as the upstream returned it ({@code content}, {@code refusal}); null when absent. */
  private Map<String, Object> logprobs;

  public LlmChoice(int index, LlmMessage message, String finishReason) {
    this(index, message, finishReason, null);
  }
}
