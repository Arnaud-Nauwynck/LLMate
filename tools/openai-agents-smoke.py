#!/usr/bin/env python3
"""Smoke test: runs an OpenAI Agents SDK (openai-agents) agent against a running LLMate /v1/responses.

Checks:
  - handoff: a triage agent hands a weather question to a specialist (blocking run);
  - function tool, blocking: an agent with one function tool calls it and completes with its result;
  - function tool, streamed: the same, through the Responses stream events (output_item.added/done);
  - sessions: SQLiteSession (replayed items) and OpenAIConversationsSession (LLMate /v1/conversations).

Note on the fake upstream: tools/openai-fake-upstream.py answers a tool call only on requests with
no tool message yet. The SDK's handoff output is a tool message, so the specialist's own request
gets a text reply from the fake. The function-tool checks therefore use a standalone agent.

Exits 0 when every check passes, 1 otherwise. A failing check should become a new bead with the
failing request/response.

Usage:
    pip install openai openai-agents
    python3 tools/openai-agents-smoke.py

Environment (same as tools/openai-sdk-smoke.py):
    LLMATE_BASE_URL  LLMate /v1 root (default http://localhost:8080/v1)
    LLMATE_API_KEY   bearer key, if LLMate requires one (default "llmate")
    LLMATE_MODEL     chat model name routed by LLMate (default gpt-4o)

Against the bundled fake upstream, see tools/openai-fake-upstream.py for the matching
spring.ai.openai.base-url setting.
"""
import asyncio
import os
import sys
import traceback

from agents import Agent, Runner, function_tool, handoff, set_tracing_disabled
from agents.models.openai_responses import OpenAIResponsesModel
from openai import AsyncOpenAI

BASE_URL = os.environ.get("LLMATE_BASE_URL", "http://localhost:8080/v1")
API_KEY = os.environ.get("LLMATE_API_KEY", "llmate")
MODEL = os.environ.get("LLMATE_MODEL", "gpt-4o")

set_tracing_disabled(True)  # no traces leave this machine

client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=60, max_retries=0)

results = []
calls = []  # function tool invocations, recorded by the tool itself


def check_result(name, ok, detail=""):
    results.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


@function_tool
def get_weather(city: str) -> str:
    """Current weather for a city."""
    calls.append(city)
    return f"Sunny in {city}, 21 C"


def build_agents():
    model = OpenAIResponsesModel(model=MODEL, openai_client=client)
    specialist = Agent(
        name="weather_specialist",
        instructions="Answer weather questions by calling get_weather.",
        model=model,
        tools=[get_weather],
    )
    triage = Agent(
        name="triage",
        instructions="Hand weather questions to the weather specialist.",
        model=model,
        handoffs=[handoff(specialist)],
    )
    return triage


def build_tool_agent():
    model = OpenAIResponsesModel(model=MODEL, openai_client=client)
    return Agent(
        name="weather_tool_agent",
        instructions="Answer weather questions by calling get_weather.",
        model=model,
        tools=[get_weather],
    )


async def check_handoff():
    triage = build_agents()
    result = await Runner.run(triage, "What is the weather in Paris?", max_turns=6)
    answer = str(result.final_output or "")
    check_result("handoff: final output returned", bool(answer.strip()), answer[:80])
    check_result("handoff: reached specialist",
                 result.last_agent is not None and result.last_agent.name == "weather_specialist",
                 f"last_agent={getattr(result.last_agent, 'name', None)}")


async def check_function_tool_blocking():
    calls.clear()
    result = await Runner.run(build_tool_agent(), "What is the weather in Nice?", max_turns=6)
    answer = str(result.final_output or "")
    check_result("function tool, blocking: tool called once", len(calls) == 1, f"calls={calls}")
    check_result("function tool, blocking: final output returned", bool(answer.strip()), answer[:80])


async def check_function_tool_streamed():
    calls.clear()
    streamed = Runner.run_streamed(build_tool_agent(), "What is the weather in Lyon?", max_turns=6)
    event_types = set()
    async for event in streamed.stream_events():
        if event.type == "raw_response_event":
            event_types.add(getattr(event.data, "type", "?"))
    answer = str(streamed.final_output or "")
    check_result("function tool, streamed: tool called once", len(calls) == 1, f"calls={calls}")
    check_result("function tool, streamed: final output returned", bool(answer.strip()), answer[:80])
    needed = {"response.output_item.added", "response.output_item.done"}
    missing = sorted(needed - event_types)
    check_result("function tool, streamed: output_item events seen", not missing,
                 f"missing={missing}" if missing else f"saw {len(event_types)} event types")


async def check_sessions():
    from agents import OpenAIConversationsSession, SQLiteSession
    agent = Agent(name="Chat", instructions="Answer briefly.", model=OpenAIResponsesModel(model=MODEL, openai_client=client))
    local = SQLiteSession("smoke-local")  # in-memory: the history is replayed as input items on each turn
    for text in ("first", "second"):
        r = await Runner.run(agent, text, session=local)
        check_result(f"SQLiteSession turn '{text}'", bool(str(r.final_output or "").strip()), str(r.final_output)[:60])
    remote = OpenAIConversationsSession(openai_client=client)  # history lives in LLMate's /v1/conversations
    for text in ("first", "second"):
        r = await Runner.run(agent, text, session=remote)
        check_result(f"OpenAIConversationsSession turn '{text}'", bool(str(r.final_output or "").strip()), str(r.final_output)[:60])
    stored = await remote.get_items()
    check_result("OpenAIConversationsSession: items stored in LLMate", len(stored) >= 4, f"{len(stored)} items")


async def main():
    for name, fn in [("handoff", check_handoff),
                     ("function tool, blocking", check_function_tool_blocking),
                     ("function tool, streamed", check_function_tool_streamed),
                     ("sessions", check_sessions)]:
        try:
            await fn()
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            check_result(f"{name}: run completed", False, f"{type(e).__name__}: {e}")
            traceback.print_exc(limit=3)

    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed or not results else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
