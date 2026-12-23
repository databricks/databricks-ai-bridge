# Claude invocation contract

Send one user message per POST to `/api/invocations`. Use a fresh UUID per turn,
reuse the top-level session ID for follow-ups and mirror it in `X-Routing-Key`
for sticky routing.

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "session_id": "demo",
  "input": {"messages": [{"role": "user", "content": "Remember the word amber."}]},
  "stream": true
}
```

`runtime/main.py` registers the Python `DurableAgentServer`. Its request-user
policy scopes invocation and session IDs before execution. The adapter rejects
caller-supplied actor IDs, model changes, extra input fields and non-null resume.
The local runtime represents one developer. Do not expose it to other users.

The adapter emits text deltas and one final assistant message through
`context.emit`. The final message replaces the draft. Non-streaming calls get
the same message under `output.output`. Failures produce no successful final answer.
Cancellation attempts a bounded interrupt and drain, then closes the isolated CLI.
A lost connection does not cancel an invocation. Check for `run.completed`
before accepting the streamed answer. Gateway failures retain the HTTP status
and numeric retry delay in the runtime error where available. The CLI and
workspace error text stay out of client responses.

The host reads up to eight recent question/answer pairs. Only turns marked
completed for the same session in the Runtime Store enter the next prompt.
Interrupted writes or missing completion records are skipped. A bound Session
Store persists pairs across workers. Without it, the process retains up to
128 sessions. No native Claude session files are reused.
The transcript cannot resume partial execution. Approval, deferred tools and
automatic recovery fail closed. Check any external effects before retrying.

The SDK runs with no native tools, plugins or slash commands. The host forwards
only streaming Messages requests for the configured model using request-user
authentication. Up to eight individual UC functions are supported. Use simple
alphanumeric, hyphen or underscore identifiers and a tool ID of at most 48
characters. No sandbox, generic MCP service, app-auth tool, long-term memory
or automatic framework tracing is configured. The turn has a 120-second timeout,
a six-turn SDK limit, a 4096-token output cap per model request and a 16384-character
user input limit. The SDK's USD 2 budget is estimated and may be unavailable for
custom model names. Databricks billing and rate limits still apply.
