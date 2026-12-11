package com.llmate.model;

/**
 * A tool call requested by the model.
 *
 * <p>{@code type} is the OpenAI wire type: {@code function} (the default; {@code arguments} is the JSON text the model
 * produced) or {@code custom} (free-form input; {@code arguments} holds the raw {@code input} string).
 */
public record LlmToolCall(String id, String name, String arguments, String type) {

    public static final String TYPE_FUNCTION = "function";
    public static final String TYPE_CUSTOM = "custom";

    /** A function tool call (the pre-existing shape). */
    public LlmToolCall(String id, String name, String arguments) {
        this(id, name, arguments, TYPE_FUNCTION);
    }

    public LlmToolCall {
        type = type == null || type.isBlank() ? TYPE_FUNCTION : type;
    }

    public boolean isCustom() {
        return TYPE_CUSTOM.equals(type);
    }
}
