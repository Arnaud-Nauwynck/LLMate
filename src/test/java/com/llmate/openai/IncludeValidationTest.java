package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThatCode;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;
import org.springframework.mock.web.MockHttpServletRequest;

/** {@code include} is validated the same way on the item endpoints and on responses retrieve. */
class IncludeValidationTest {

    @Test
    void knownIncludeValuesPass() {
        var http = new MockHttpServletRequest();
        http.addParameter("include", "file_search_call.results");
        http.addParameter("include[]", "web_search_call.action.sources");
        assertThatCode(() -> OpenAiConversationsController.checkInclude(http)).doesNotThrowAnyException();
    }

    @Test
    void unknownIncludeValueIsA400() {
        var http = new MockHttpServletRequest();
        http.addParameter("include", "not_a_value");
        assertThatThrownBy(() -> OpenAiConversationsController.checkInclude(http))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class)
                .hasMessageContaining("not_a_value");
    }
}
