# Audio answers on `/v1/responses`

The Responses spec defines the stream events `response.audio.delta`, `response.audio.done`,
`response.audio.transcript.delta` and `response.audio.transcript.done`, but no request parameter that asks for audio
and no output item that holds it. LLMate fills the gap with an opt-in extension that uses the Chat Completions fields:

```json
{
  "model": "gpt-4o-audio-preview",
  "input": "Say hello",
  "stream": true,
  "modalities": ["text", "audio"],
  "audio": {"voice": "alloy", "format": "pcm16"}
}
```

- **Streamed only.** Audio chunks come as `response.audio.delta` (`delta`: base64 audio) and the transcript as
  `response.audio.transcript.delta`. Both `done` events follow before the message item closes. All four events carry
  `response_id`.
- **The transcript is also the message text**, as `output_text` deltas and content. The final response object stays
  spec-valid, and stored responses, `previous_response_id` and conversations keep the text. They do not keep the audio.
- **A non-streamed or `background` request that asks for audio is refused** with 400 `unsupported_parameter`: a
  response object has no place for audio, so LLMate does not answer without it.
- **Providers:** the fields reach the chat call as `modalities` / `audio`. OpenAI and OpenAI-compatible deployments
  then use the wire mapping, which carries `delta.audio`. A model without audio output answers with text only, and no
  audio events are sent.
- **openai-passthrough deployments** (requests forwarded raw, such as those with built-in tools) get the fields as
  sent. Any `response.audio.*` events from the upstream are relayed unchanged.
