package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class OpenAiListPaginationTest {

    private static List<Map<String, Object>> items(int n) {
        List<Map<String, Object>> l = new ArrayList<>();
        for (int i = 1; i <= n; i++) {
            l.add(Map.of("id", "i" + i));
        }
        return l;
    }

    private static List<Object> ids(Map<String, Object> page) {
        return ((List<Map<String, Object>>) page.get("data")).stream().map(m -> (Object) m.get("id")).toList();
    }

    @Test
    void defaultOrderIsNewestFirstWithTheEnvelope() {
        var page = OpenAiListPagination.page(items(3), 2, "desc", null, null);
        assertThat(page).containsEntry("object", "list").containsEntry("first_id", "i3").containsEntry("last_id", "i2")
                .containsEntry("has_more", true);
        assertThat(ids(page)).containsExactly("i3", "i2");
    }

    @Test
    void ascendingKeepsStorageOrderAndAfterAndBeforeCut() {
        assertThat(ids(OpenAiListPagination.page(items(5), 10, "asc", null, null)))
                .containsExactly("i1", "i2", "i3", "i4", "i5");
        assertThat(ids(OpenAiListPagination.page(items(5), 10, "asc", "i2", null))).containsExactly("i3", "i4", "i5");
        assertThat(ids(OpenAiListPagination.page(items(5), 10, "asc", null, "i4"))).containsExactly("i1", "i2", "i3");
        // cursors are read in the listed order: with desc, 'after i4' keeps the items older than i4
        assertThat(ids(OpenAiListPagination.page(items(5), 10, "desc", "i4", null))).containsExactly("i3", "i2", "i1");
    }

    @Test
    void hasMoreIsFalseOnTheLastPageAndLimitIsClamped() {
        assertThat(OpenAiListPagination.page(items(2), 2, "asc", null, null)).containsEntry("has_more", false);
        assertThat(ids(OpenAiListPagination.page(items(250), 0, "asc", null, null))).hasSize(1);
        assertThat(ids(OpenAiListPagination.page(items(250), 1000, "asc", null, null))).hasSize(100);
        assertThat(OpenAiListPagination.page(List.of(), 20, null, null, null)).containsEntry("first_id", null)
                .containsEntry("last_id", null).containsEntry("has_more", false);
    }

    @Test
    void unknownCursorIsA400() {
        assertThatThrownBy(() -> OpenAiListPagination.page(items(3), 2, "asc", "nope", null))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class);
        assertThatThrownBy(() -> OpenAiListPagination.page(items(3), 2, "asc", null, "nope"))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class);
    }
}
