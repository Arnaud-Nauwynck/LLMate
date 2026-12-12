#!/usr/bin/env python3
"""Minimal OpenAI-compatible fake upstream, for running tools/openai-sdk-smoke.py without a real key.

Point LLMate's openai deployment at it (see README "OpenAI SDK smoke test"):
    spring.ai.openai.base-url=http://localhost:9911

Serves, with or without a /v1 prefix (stdlib only, no key checked):
  POST /v1/chat/completions   blocking and SSE stream; answers "fake: <last user text>";
                              with tools and no tool result yet, returns a tool call to the first tool.
  POST /v1/embeddings         deterministic vectors (float, or base64 when requested).
  POST /v1/moderations        never flags.
  GET  /v1/models             one fake model.

Usage: openai-fake-upstream.py [port]   (default 9911)
"""
import base64
import json
import struct
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "fake-gpt"
MODERATION_CATEGORIES = [
    "harassment", "harassment/threatening", "hate", "hate/threatening", "illicit", "illicit/violent",
    "self-harm", "self-harm/intent", "self-harm/instructions", "sexual", "sexual/minors",
    "violence", "violence/graphic",
]
EMBED_DIM = 8


def text_of(content):
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def last_user_text(messages):
    for m in reversed(messages):
        if m.get("role") == "user":
            return text_of(m.get("content"))
    return ""


def fake_arguments(fn):
    """Arguments for a fake tool call: a placeholder value for each declared property, so that
    schema-validating clients (the Agents SDK fails a call with missing required arguments) accept it."""
    props = (fn.get("parameters") or {}).get("properties") or {}
    values = {}
    for name, schema in props.items():
        kind = (schema or {}).get("type")
        if kind == "integer" or kind == "number":
            values[name] = 1
        elif kind == "boolean":
            values[name] = True
        elif kind == "array":
            values[name] = []
        elif kind == "object":
            values[name] = {}
        else:
            values[name] = "fake-" + name
    return json.dumps(values)


def make_answer(req):
    messages = req.get("messages", [])
    tools = req.get("tools") or []
    tool_choice = req.get("tool_choice", "auto")
    has_tool_result = any(m.get("role") == "tool" for m in messages)
    if tools and tool_choice != "none" and not has_tool_result:
        fn = tools[0].get("function", {})
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_" + uuid.uuid4().hex[:8],
                "type": "function",
                "function": {"name": fn.get("name", "fn"), "arguments": fake_arguments(fn)},
            }],
        }
        return message, "tool_calls"
    return {"role": "assistant", "content": "fake: " + last_user_text(messages)}, "stop"


def embedding(text, index, fmt):
    seed = sum(text.encode()) + index
    vec = [((seed + i) % 17) / 17.0 for i in range(EMBED_DIM)]
    if fmt == "base64":
        return base64.b64encode(struct.pack("<%df" % EMBED_DIM, *vec)).decode()
    return vec


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _path(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        return path[3:] if path.startswith("/v1/") else path

    def log_message(self, fmt, *args):
        sys.stderr.write("upstream %s - %s\n" % (self.command, fmt % args))

    def _send_json(self, status, body):
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        if self._path() == "/models":
            self._send_json(200, {"object": "list", "data": [
                {"id": MODEL, "object": "model", "created": 0, "owned_by": "fake"}]})
        else:
            self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self):
        req = self._read_json()
        if self._path() == "/chat/completions":
            self._chat(req)
        elif self._path() == "/embeddings":
            inputs = req.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            fmt = req.get("encoding_format", "float")
            data = [{"object": "embedding", "index": i, "embedding": embedding(str(t), i, fmt)}
                    for i, t in enumerate(inputs)]
            self._send_json(200, {"object": "list", "data": data, "model": req.get("model", MODEL),
                                  "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)}})
        elif self._path() == "/moderations":
            inputs = req.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            cats = {k: False for k in MODERATION_CATEGORIES}
            results = [{"flagged": False, "categories": cats,
                        "category_scores": {k: 0.0 for k in cats}} for _ in inputs]
            self._send_json(200, {"id": "modr-" + uuid.uuid4().hex[:8], "model": req.get("model"),
                                  "results": results})
        else:
            self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def _chat(self, req):
        message, finish = make_answer(req)
        cid = "chatcmpl-" + uuid.uuid4().hex[:12]
        created = int(time.time())
        model = req.get("model", MODEL)
        usage = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        if not req.get("stream"):
            self._send_json(200, {"id": cid, "object": "chat.completion", "created": created,
                                  "model": model, "choices": [{"index": 0, "message": message,
                                                               "finish_reason": finish}],
                                  "usage": usage})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(delta, finish_reason=None, extra_usage=None):
            chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
            if extra_usage:
                chunk["usage"] = extra_usage
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")

        emit({"role": "assistant", "content": ""})
        if message.get("tool_calls"):
            tc = message["tool_calls"][0]
            emit({"tool_calls": [{"index": 0, "id": tc["id"], "type": "function",
                                  "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}]})
        else:
            for word in message["content"].split(" "):
                emit({"content": word + " "})
        emit({}, finish)
        if req.get("stream_options", {}).get("include_usage"):
            self.wfile.write(b"data: " + json.dumps({"id": cid, "object": "chat.completion.chunk",
                                                     "created": created, "model": model, "choices": [],
                                                     "usage": usage}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9911
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
