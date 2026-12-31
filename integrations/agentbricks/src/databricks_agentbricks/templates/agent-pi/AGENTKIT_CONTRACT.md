# Pi invocation contract

Send `POST /api/invocations` with a new UUID and a stable session ID. Set `X-Routing-Key` to the
session ID for replica affinity.

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "session_id": "chat-1",
  "input": {"messages": [{"role": "user", "content": "Hello"}]},
  "stream": true
}
```

Supply one user text message (up to 16,384 characters). The server chooses the model. Streaming
clients receive `delta` events and a final `message` through the normal invocation event stream.
Only `run.completed` confirms success. With `stream: false`, read the assistant message from
`output.output[0]`. Approval resumes, actor overrides and model changes are rejected.
After a worker loss the runtime fails the abandoned turn so the next queued turn can proceed.
It never replays a Pi turn or its tool calls.

Keep `[auth.user].required` enabled. The runtime partitions invocation and session IDs by caller.
The adapter reads up to eight completed text turns from the latest 16 saved attempts. It checks
each against the matching Runtime Store record and ignores failed or expired attempts. It keeps up to 64 sessions
per worker locally and uses the bound Session Store on deployment. Each Pi process gets a fresh
private directory which is removed after the turn. Pi sees an invocation-local relay token.
Python retains the Databricks credentials and selects the AI Gateway and function URLs.

Each worker accepts up to four concurrent Pi turns. A turn has a 120-second timeout, up to eight
function bindings, twelve total model and tool requests, and 4,096 output tokens per model request.
A failed or timed-out turn can have already called a function. Check for side effects before retrying.
