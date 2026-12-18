# programmatic_tool_calling on /v1/responses

For models no `openai-passthrough` deployment serves, LLMate runs the `programmatic_tool_calling` tool itself. Off by default.

```yaml
llmate:
  programmatic-tool-calling:
    enabled: true
    secret: change-me          # HMAC key of the fingerprints; random per instance when unset
    max-program-chars: 100000
    max-run-ms: 5000           # per run; every resume runs the program again from its start
    max-statements: 10000000
    max-tool-calls: 50         # tool calls of one program
    max-rounds: 6              # model rounds of one response
```

## How it works

- The chat model sees a function `run_program(code)`; its description lists the tools the program can call.
- Each call becomes a `program` item (`call_id`, `code`, `fingerprint`). The JavaScript runs in an embedded GraalJS isolate with
  no file, network, process or thread access, a statement limit and a wall-clock limit. The code is the body of an async
  function: `const r = await tools.get_weather({city: "Paris"}); return r;`. `console.log` is captured.
- A function tool is callable by programs when its `allowed_callers` has `programmatic`; without `direct` in the list the model
  itself does not see it.
- The calls to client tools come back as `function_call` items with `caller: {type: "program", caller_id: <program call_id>}`.
  The client answers with `function_call_output` (through `previous_response_id`, a `conversation`, or the whole turn).
  LLMate keeps no program state: it runs the program again from its start and replays the answered calls, then goes on.
- When the program ends, a `program_output` item (`result`, `status` completed or incomplete) follows and the model continues.
- The `fingerprint` is `HMAC-SHA256(secret, call_id + code)`: a program sent back with other code is a 400. Set `secret`
  to resume on another instance.

## Hosted tools inside programs

`web_search` (with `llmate.websearch.backend` configured) is called as `tools.web_search({query})` and runs inline. It runs
again on every resume of the program.

`image_generation` is called as `tools.image_generation({prompt})` and draws on the images gateway with the tool's settings. Each
call comes back as an `image_generation_call` item with `caller: {type: "program", ...}` and an `arguments` field; the client
sends it back with the rest of the turn, and a resume replays it from that item instead of drawing again. The program reads a line
("Image generated ... shown to the user"), never the base64; a failed draw is an item with `status: "failed"` and the program reads an
`Error: ...` line. Send the item back as received (the replay compares `arguments`).

`code_interpreter` (with `llmate.code-interpreter.enabled`) is called as `tools.code_interpreter({code})` and runs Python in the
sandbox. All calls of a program, and its resumes, use one container (the tool's `container` id, or one created on the first call);
each call is a `code_interpreter_call` item with the program as `caller` and its `arguments`, replayed on resume like the image
calls. The program reads the printed output or the error. Files written by program code are not cited as annotations of the answer.

Hosted `shell` is called as `tools.shell({commands: [...]})` in the same container as `code_interpreter`; the program reads each
command's output and exit code (the `shell_call` and `shell_call_output` items go to the client). A server `tool_search` is called as
`tools.tool_search({query})` and returns the matching deferred tools; the program can call those whose `allowed_callers` has
`programmatic`. Both are recorded and replayed like the other hosted calls.

`programmatic_tool_calling` cannot be combined with `mcp` or `file_search` (400).

## Limits

- `Date.now()` is fixed and `Math.random()` is seeded, so a replay makes the same calls. The program cannot read the date.
- Tool results are JSON-parsed when they parse as JSON.
- Replay compares the arguments of each call as a string: the client must send the `function_call` back as received.
