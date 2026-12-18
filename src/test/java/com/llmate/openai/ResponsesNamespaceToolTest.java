package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** {@code namespace} tools are bridged: their functions are chat functions {@code <namespace>__<name>} (LLMate_work-3lh.15). */
class ResponsesNamespaceToolTest {

    private static Map<String, Object> crm() {
        return Map.of("type", "namespace", "name", "crm", "description", "CRM records.", "tools", List.of(
                Map.of("type", "function", "name", "lookup", "description", "Find a contact.",
                        "parameters", Map.of("type", "object", "properties", Map.of("email", Map.of("type", "string"))),
                        "strict", false),
                Map.of("name", "notes")));
    }

    private static Map<String, Object> body(List<Map<String, Object>> tools, Object toolChoice) {
        Map<String, Object> b = new java.util.HashMap<>(Map.of("model", "m", "input", "hi", "tools", tools));
        if (toolChoice != null) {
            b.put("tool_choice", toolChoice);
        }
        return b;
    }

    @SuppressWarnings("unchecked")
    private static List<Map<String, Object>> chatTools(Map<String, Object> chat) {
        return (List<Map<String, Object>>) chat.get("tools");
    }

    @Test
    void namespaceIsBridgedNotHosted() {
        assertThat(ResponsesForwarder.hostedTool(body(List.of(crm()), null))).isEmpty();
    }

    @Test
    void functionsBecomeNamespacedChatFunctionsWithTheNamespaceDescription() {
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(body(List.of(crm()), null), List.of());
        List<Map<String, Object>> tools = chatTools(chat);
        assertThat(tools).hasSize(2);
        Map<String, Object> lookup = (Map<String, Object>) tools.get(0).get("function");
        assertThat(lookup.get("name")).isEqualTo("crm__lookup");
        assertThat(lookup.get("description")).isEqualTo("CRM records.\n\nFind a contact.");
        assertThat(lookup.get("strict")).isEqualTo(false);
        assertThat(((Map<String, Object>) lookup.get("parameters")).get("type")).isEqualTo("object");
        assertThat(((Map<String, Object>) tools.get(1).get("function")).get("name")).isEqualTo("crm__notes");
    }

    @Test
    void aCallOfANamespacedFunctionComesBackAsFunctionCallWithItsNamespace() {
        var calls = new ArrayList<com.llmate.model.LlmToolCall>();
        calls.add(new com.llmate.model.LlmToolCall("call_1", "crm__lookup", "{\"email\":\"a@b\"}"));
        Map<String, Object> item = OpenAiResponsesController.toolCallItem(calls.get(0), "completed",
                OpenAiResponsesController.customToolNames(body(List.of(crm()), null)));
        assertThat(item.get("type")).isEqualTo("function_call");
        assertThat(item.get("namespace")).isEqualTo("crm");
        assertThat(item.get("name")).isEqualTo("lookup");
        assertThat(item.get("call_id")).isEqualTo("call_1");
        assertThat(OpenAiResponsesController.chatNameOf(item)).isEqualTo("crm__lookup");
    }

    @Test
    void aFunctionCallItemWithANamespaceIsReplayedUnderTheChatName() {
        Map<String, Object> item = new java.util.LinkedHashMap<>(Map.of("type", "function_call", "call_id", "c1",
                "name", "lookup", "namespace", "crm", "arguments", "{}"));
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(Map.of("model", "m", "input", List.of(item)), List.of());
        @SuppressWarnings("unchecked")
        List<Map<String, Object>> messages = (List<Map<String, Object>>) chat.get("messages");
        @SuppressWarnings("unchecked")
        Map<String, Object> fn = (Map<String, Object>) ((List<Map<String, Object>>) messages.get(messages.size() - 1).get("tool_calls"))
                .get(0).get("function");
        assertThat(fn.get("name")).isEqualTo("crm__lookup");
    }

    @Test
    void toolChoiceNamingANamespacedFunctionUsesItsChatName() {
        Map<String, Object> chat = OpenAiResponsesController.toChatBody(
                body(List.of(crm()), Map.of("type", "function", "name", "lookup")), List.of());
        assertThat(chat.get("tool_choice")).isEqualTo(Map.of("type", "function", "function", Map.of("name", "crm__lookup")));
    }

    @Test
    void refusesWhatTheChatBridgeCannotNameOrRun() {
        assertThatThrownBy(() -> OpenAiResponsesController.toChatBody(body(List.of(Map.of("type", "namespace", "name", "a__b",
                "tools", List.of(Map.of("type", "function", "name", "x")))), null), List.of()))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class).hasMessageContaining("must be [a-zA-Z0-9_-]+ without '__'");
        assertThatThrownBy(() -> OpenAiResponsesController.toChatBody(body(List.of(Map.of("type", "namespace", "name", "crm",
                "tools", List.of(Map.of("type", "custom", "name", "x")))), null), List.of()))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class).hasMessageContaining("function tools only");
        assertThatThrownBy(() -> OpenAiResponsesController.toChatBody(body(List.of(Map.of("type", "namespace", "name", "crm",
                "tools", List.of(Map.of("type", "function", "name", "x".repeat(60))))), null), List.of()))
                .isInstanceOf(OpenAiController.OpenAiBadRequest.class).hasMessageContaining("at most 64");
    }
}
