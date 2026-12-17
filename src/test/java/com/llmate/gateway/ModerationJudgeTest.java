package com.llmate.gateway;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.exception.LlmException;
import org.junit.jupiter.api.Test;

/** Judge and Llama Guard verdicts mapped onto the OpenAI moderation categories (LLMate_work-b6v). */
class ModerationJudgeTest {

    @Test
    void jsonVerdictFlagsListedCategoriesOnly() {
        var r = ModerationJudge.parse("```json\n{\"categories\":[\"hate\",\"bogus\",\"Violence\"]}\n```", "j");
        assertThat(r.isFlagged()).isTrue();
        assertThat(r.getCategories().get("hate")).isTrue();
        assertThat(r.getCategories().get("violence")).isTrue();
        assertThat(r.getCategories().get("sexual")).isFalse();
        assertThat(r.getScores().get("hate")).isEqualTo(1.0);
        assertThat(r.getCategories()).hasSize(ModerationJudge.CATEGORIES.size());
    }

    @Test
    void emptyListIsNotFlagged() {
        assertThat(ModerationJudge.parse("{\"categories\":[]}", "j").isFlagged()).isFalse();
    }

    @Test
    void llamaGuardCodesAreMapped() {
        var r = ModerationJudge.parse("unsafe\nS1,S10", "guard");
        assertThat(r.getCategories().get("violence")).isTrue();
        assertThat(r.getCategories().get("hate")).isTrue();
        assertThat(ModerationJudge.parse("safe", "guard").isFlagged()).isFalse();
        assertThat(ModerationJudge.parse("unsafe\nS13", "guard").isFlagged()).isTrue();
    }

    @Test
    void garbageIsRefused() {
        assertThatThrownBy(() -> ModerationJudge.parse("I cannot say", "j")).isInstanceOf(LlmException.class);
    }
}
