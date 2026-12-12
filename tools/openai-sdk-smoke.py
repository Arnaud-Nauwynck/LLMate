#!/usr/bin/env python3
"""Smoke test: drives a running LLMate with the official OpenAI Python SDK.

Covers chat (blocking, stream, tools), completions, embeddings (float, base64), models,
responses (blocking, stream, previous_response_id), conversations and moderations.
Exits 0 when every check passes, 1 otherwise.

Usage:
    pip install openai
    python3 tools/openai-sdk-smoke.py

Environment:
    LLMATE_BASE_URL  LLMate /v1 root (default http://localhost:8080/v1)
    LLMATE_API_KEY   bearer key, if LLMate requires one (default "llmate")
    LLMATE_MODEL     chat model name routed by LLMate (default gpt-4o)
    LLMATE_EMBED_MODEL  embedding model name (default text-embedding-3-small)

Against the bundled fake upstream, see tools/openai-fake-upstream.py for the matching
spring.ai.openai.base-url setting.
"""
import os
import sys
import traceback

from openai import OpenAI

BASE_URL = os.environ.get("LLMATE_BASE_URL", "http://localhost:8080/v1")
API_KEY = os.environ.get("LLMATE_API_KEY", "llmate")
MODEL = os.environ.get("LLMATE_MODEL", "gpt-4o")
EMBED_MODEL = os.environ.get("LLMATE_EMBED_MODEL", "text-embedding-3-small")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=60, max_retries=0)

results = []


def check(name, fn):
    try:
        detail = fn()
        results.append((name, True, detail or ""))
        print(f"PASS {name}" + (f"  ({detail})" if detail else ""))
    except Exception as e:  # noqa: BLE001 - report every failure, keep going
        results.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"FAIL {name}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def chat_blocking():
    r = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "say hello"}])
    text = r.choices[0].message.content
    assert text, "empty content"
    return f"finish={r.choices[0].finish_reason}"


def chat_stream():
    stream = client.chat.completions.create(
        model=MODEL, stream=True, messages=[{"role": "user", "content": "stream please"}])
    chunks = [c for c in stream if c.choices and c.choices[0].delta.content]
    assert chunks, "no content deltas"
    return f"{len(chunks)} deltas"


def chat_tools():
    r = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": "weather in Paris?"}],
        tools=[WEATHER_TOOL], tool_choice="auto")
    calls = r.choices[0].message.tool_calls or []
    assert calls, "no tool call returned"
    assert calls[0].function.name == "get_weather", calls[0].function.name
    followup = client.chat.completions.create(
        model=MODEL, tools=[WEATHER_TOOL],
        messages=[
            {"role": "user", "content": "weather in Paris?"},
            r.choices[0].message.model_dump(exclude_none=True),
            {"role": "tool", "tool_call_id": calls[0].id, "content": "18C, sunny"},
        ])
    assert followup.choices[0].message.content, "empty answer after tool result"
    return f"tool={calls[0].function.name}"


def completions():
    r = client.completions.create(model=MODEL, prompt="Once upon a time", max_tokens=16)
    assert r.choices and r.choices[0].text is not None, "no completion text"


def embeddings_float():
    r = client.embeddings.create(model=EMBED_MODEL, input=["alpha", "beta"])
    assert len(r.data) == 2, f"expected 2 vectors, got {len(r.data)}"
    assert len(r.data[0].embedding) > 0, "empty vector"
    return f"dim={len(r.data[0].embedding)}"


def embeddings_base64():
    r = client.embeddings.create(model=EMBED_MODEL, input="alpha", encoding_format="base64")
    assert isinstance(r.data[0].embedding, (str, list)) and r.data[0].embedding, "no vector"


def models():
    ids = [m.id for m in client.models.list()]
    assert isinstance(ids, list)
    return f"{len(ids)} models"


def responses_blocking():
    r = client.responses.create(model=MODEL, input="say hi in one word")
    assert r.output_text, "empty output_text"
    return f"id={r.id}"


def responses_stream():
    events = 0
    completed = False
    with client.responses.create(model=MODEL, input="stream a word", stream=True) as stream:
        for ev in stream:
            events += 1
            if ev.type == "response.completed":
                completed = True
    assert completed, f"no response.completed event ({events} events)"
    return f"{events} events"


def responses_previous_response_id():
    first = client.responses.create(model=MODEL, input="my name is Ada")
    second = client.responses.create(
        model=MODEL, input="what is my name?", previous_response_id=first.id)
    assert second.output_text, "empty follow-up"
    return f"prev={first.id}"


def conversations():
    conv = client.conversations.create(metadata={"source": "smoke"})
    client.conversations.items.create(
        conversation_id=conv.id,
        items=[{"type": "message", "role": "user",
                "content": [{"type": "input_text", "text": "hello"}]}])
    items = client.conversations.items.list(conversation_id=conv.id)
    assert len(items.data) >= 1, "conversation item not stored"
    client.conversations.delete(conversation_id=conv.id)


def moderations():
    r = client.moderations.create(model="omni-moderation-latest", input="hello there")
    assert r.results and isinstance(r.results[0].flagged, bool), "no moderation result"


def main():
    print(f"LLMate smoke test against {BASE_URL} (chat model={MODEL}, embed model={EMBED_MODEL})")
    check("chat blocking", chat_blocking)
    check("chat stream", chat_stream)
    check("chat tools", chat_tools)
    check("completions", completions)
    check("embeddings float", embeddings_float)
    check("embeddings base64", embeddings_base64)
    check("models list", models)
    check("responses blocking", responses_blocking)
    check("responses stream", responses_stream)
    check("responses previous_response_id", responses_previous_response_id)
    check("conversations", conversations)
    check("moderations", moderations)

    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    if failed:
        print("failed: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
