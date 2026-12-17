package com.llmate.openai;

import com.llmate.exception.LlmErrorCode;
import com.llmate.exception.LlmException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

import java.util.Map;

/** OpenAI-shaped errors, scoped to the /v1 controllers (the native API keeps {@code ErrorDto}). Highest precedence: without it the unscoped
 * GlobalExceptionHandler can win the tie (LLMate_work-o8q). */
@org.springframework.core.annotation.Order(org.springframework.core.Ordered.HIGHEST_PRECEDENCE)
@RestControllerAdvice(assignableTypes = {OpenAiController.class, OpenAiModelInfoController.class, OpenAiPassthroughController.class, OpenAiResponsesController.class, OpenAiConversationsController.class, OpenAiCompletionsController.class, OpenAiImageEditsController.class, OpenAiStoredCompletionsController.class, OpenAiContainersController.class, OpenAiFilesController.class})
public class OpenAiExceptionHandler {

    private static final Logger log = LoggerFactory.getLogger(OpenAiExceptionHandler.class);

    @ExceptionHandler(OpenAiController.OpenAiBadRequest.class)
    public ResponseEntity<Map<String, Object>> badRequest(OpenAiController.OpenAiBadRequest ex) {
        return json(400, OpenAiErrors.body(ex.getMessage(), "invalid_request_error", ex.param(), ex.code()), null);
    }

    @ExceptionHandler(OpenAiController.OpenAiForbidden.class)
    public ResponseEntity<Map<String, Object>> forbidden(OpenAiController.OpenAiForbidden ex) {
        return json(403, OpenAiErrors.body(ex.getMessage(), "invalid_request_error", ex.param(), null), null);
    }

    @ExceptionHandler(OpenAiController.OpenAiNotFound.class)
    public ResponseEntity<Map<String, Object>> notFound(OpenAiController.OpenAiNotFound ex) {
        return json(404, OpenAiErrors.body(ex.getMessage(), "invalid_request_error", ex.param(), "not_found"), null);
    }

    @ExceptionHandler({IllegalArgumentException.class, UnsupportedOperationException.class,
            org.springframework.http.converter.HttpMessageNotReadableException.class})
    public ResponseEntity<Map<String, Object>> illegal(Exception ex) {
        return json(400, OpenAiErrors.body(ex.getMessage(), "invalid_request_error", null, null), null);
    }

    /** The async request ran past {@code spring.mvc.async.request-timeout}: a 504, unless a stream already began. */
    @ExceptionHandler(org.springframework.web.context.request.async.AsyncRequestTimeoutException.class)
    public ResponseEntity<Map<String, Object>> asyncTimeout(org.springframework.web.context.request.async.AsyncRequestTimeoutException ex,
            jakarta.servlet.http.HttpServletResponse response) {
        log.warn("Request timed out (spring.mvc.async.request-timeout)");
        if (response.isCommitted()) {
            return null;
        }
        return json(504, OpenAiErrors.body("The request timed out (spring.mvc.async.request-timeout).", "timeout", null,
                "timeout"), null);
    }

    @ExceptionHandler(LlmException.class)
    public ResponseEntity<?> llm(LlmException ex) {
        LlmErrorCode c = ex.getErrorCode();
        if (c.getStatus() >= 500) {
            log.error("LLM error [{}]: {}", c.getCode(), ex.getMessage(), ex);
        }
        String retry = null;
        if (ex.retryAfter() != null) {
            retry = String.valueOf(Math.max(1, (ex.retryAfter().toMillis() + 999) / 1000));
        }
        if (isOpenAiErrorBody(ex.upstreamBody()) && ex.upstreamStatus() >= 400) {
            var b = ResponseEntity.status(ex.upstreamStatus()).contentType(MediaType.APPLICATION_JSON);
            if (retry != null) {
                b.header("Retry-After", retry);
            }
            return b.body(ex.upstreamBody());
        }
        return json(c.getStatus(), OpenAiErrors.body(ex.getMessage(), OpenAiErrors.typeOf(c), null, OpenAiErrors.codeOf(c)), retry);
    }

    @ExceptionHandler(Exception.class)
    public ResponseEntity<Map<String, Object>> generic(Exception ex) {
        log.error("Unexpected error: {}", ex.getMessage(), ex);
        return json(500, OpenAiErrors.body(ex.getMessage() != null ? ex.getMessage() : "internal error", "server_error", null, null), null);
    }

    /** True when the upstream body is a JSON object with an {@code error} member (already OpenAI-shaped). */
    private static boolean isOpenAiErrorBody(String body) {
        if (body == null || body.isBlank()) {
            return false;
        }
        try {
            return new com.fasterxml.jackson.databind.ObjectMapper().readValue(body, Map.class).get("error") != null;
        } catch (Exception e) {
            return false;
        }
    }

    private static ResponseEntity<Map<String, Object>> json(int status, Map<String, Object> body, String retryAfter) {
        var b = ResponseEntity.status(status).contentType(MediaType.APPLICATION_JSON);
        if (retryAfter != null) {
            b.header("Retry-After", retryAfter);
        }
        return b.body(body);
    }
}
