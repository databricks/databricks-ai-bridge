# Managed agent deployment and runtime

Agent Bricks CLI takes your agent code from a local project to a hosted endpoint on Databricks. Start with a
LangGraph or OpenAI Agents template, or bring an existing agent.

- **Deployment:** Scaffold a project, run it locally, and deploy it to Databricks Apps. The CLI
  provisions the stores declared in your project, grants the app access, and configures tracing.
- **Runtime:** `DurableAgentServer` provides synchronous, streaming, and background execution, with persistent
  results and automatic crash recovery on deployment. Request-user authentication stays in memory
  on the receiving worker while queued and throughout the first attempt; it is never persisted.

## Choose your server

**Managed server (`server = "agentbricks"`).** Register your agent with `DurableAgentServer` to use the managed
invocation API. This existing `server` value identifies the managed server in `agent.toml`. Deployed
managed servers receive a Lakebase-backed Runtime Store. Register a recovery handler so the runtime
can restart interrupted app-auth work and mark interrupted request-user work failed.
`DurableAgentServer` is a FastAPI application: you can add custom endpoints alongside the invocation API.

On Databricks Apps, each invocation requires user credentials if a managed tool uses `auth = "user"` or
`[auth.user]` sets `required = true`, even with only app-auth tools. Trusted Apps ingress
headers supply a process-local credential for the first execution attempt.
Synchronous, streaming, and background requests continue through the normal Runtime queue and
Runtime Store. Admission reserves the receiving worker, so another replica cannot claim queued
work through normal scheduling. The store saves request state, events, and results without the
forwarded credential. A replacement attempt after failure recovery stops before agent code runs
because the original credential is no longer available.

**Your own server (`server = "custom"`).** Keep your existing HTTP server, or scaffold a minimal
FastAPI server with `agentbricks init --server custom`. You own the endpoints, request and response
formats, and execution behavior. `agentbricks dev` and `agentbricks deploy` still run and deploy the project;
the managed runtime does not provision a Runtime Store for it.

## From a new agent to a deployed endpoint

```bash
agentbricks init my-agent --framework langgraph --server agentbricks --profile <profile>
cd my-agent
agentbricks dev
# Stop the local server when ready to deploy.
agentbricks --profile <profile> deploy my-agent
```

Use `--framework openai` for OpenAI Agents. Managed-server templates include a chat UI and tests;
pass `--disable-chat-app` for an API-only project.

1. **Initialize:** `agentbricks init` generates the agent code and runtime adapter separately. It records
   the server choice and default `my-agent-memory` / `my-agent-session` bindings in `agent.toml`.
2. **Develop:** Edit your model, prompts, and tools in `agent/`. `agentbricks dev` runs the project locally.
   Synchronous, streaming, and background requests use the same Runtime for both authorization
   policies.
3. **Deploy:** `agentbricks deploy` creates or reuses the declared Session and Memory Stores, grants the
   app's service principal access, configures tracing, and deploys the app. For a managed server,
   it also creates or reuses the deployment's Runtime Store.

The generated configuration starts with:

```toml
schema_version = 1

[agent]
framework = "langgraph"
server = "agentbricks"

[memory_store]
name = "my-agent-memory"

[session_store]
name = "my-agent-session"

[tracing]
experiment_name = "/Shared/agentbricks_traces/my-agent"
```

Override store names at initialization with `--memory-store` and `--session-store`, or later with
`agentbricks memory bind <name>` and `agentbricks sessions bind <name>`. Custom-server templates declare these
stores only when explicitly requested. Tracing is bound by experiment **name** (its presence turns
tracing on); rebind or clear it with `agentbricks tracing bind --experiment-name <path>` / `agentbricks tracing
unbind`.

Use `agentbricks deployments list`, `get`, `logs`, `start`, `stop`, and `delete` to manage deployed apps.
See the [CLI documentation](../../../README.md#commands) for command options.

## Connect your agent to the runtime

Keep framework code in `agent/` and HTTP setup and event translation in `runtime/`. The generated
[LangGraph](../../databricks_agentbricks/templates/agent-langgraph/runtime/adapter.py) and
[OpenAI Agents](../../databricks_agentbricks/templates/agent-openai/runtime/adapter.py) adapters show how to
connect framework-native agent loops to the managed runtime.

- **`@app.invoke`:** Register an async handler that receives the request's `input` and an
  `InvocationContext`. Return a JSON-serializable result.
- **`context.caller_id`:** An opaque identifier for the signed-in Databricks Apps principal,
  stable within the same workspace and app. Request-user invocations provide it automatically.
  App-auth handlers can opt in without requesting user credentials. Local runs and requests
  without a trusted Apps identity receive `None`.
- **`await context.emit(event)`:** Publish a JSON event from the handler or adapter. The Runtime
  stores and delivers events through its streaming API.
- **`@app.recover`:** Register the handler the runtime calls for a replacement attempt after interrupted
  execution. It receives the original input and a recovery context. Restore a framework checkpoint
  from the Session Store, or replay the input if that is safe for your agent. Request-user recovery
  stops with `MCP_USER_AUTH_RECOVERY_UNSUPPORTED` before this handler runs.

The client chooses `background` and `stream` on each request; separate agent handlers are not
needed. Registering a recovery hook enables automatic recovery when the Runtime uses a persistent
store.

For an existing agent, retain its framework code and add the runtime adapter and `DurableAgentServer`
entrypoint. Set `[agent].server = "agentbricks"` and have `app.yaml` start that entrypoint. Keep the
existing `agentbricks` value for projects that use the managed server. Changing the configuration field
alone does not convert a custom HTTP server into `DurableAgentServer`.

Newly generated runtime code imports from `databricks_agentkit`. The AgentKit client uses
`databricks_agentkit.AgentKitClient`.

## Invoke, stream, and reconnect

An **invocation** is one managed agent run. The client-supplied UUID `id` acts as an idempotency key
while its Runtime record is retained. Request-user invocation IDs are internally namespaced by the
forwarded principal so users cannot collide with each other.

By default, app-auth invocations keep their original retry behavior across upgrades. A matching
ID, input and session replay the saved invocation, and `context.caller_id` is `None`. To associate
app-auth requests with the signed-in caller, enable binding on the server.

```python
from databricks_agentkit import DurableAgentServer

app = DurableAgentServer(bind_caller_id=True)

@app.invoke
async def invoke(value, context):
    return {"signed_in": context.caller_id is not None}
```

With binding enabled, the runtime derives the opaque ID from `X-Forwarded-User` at the trusted
Apps ingress and saves it with the request. Queued work and recovery use that original value.
A retry that adds, changes or loses the caller returns HTTP 409. Polling and event replay require
the same binding and return HTTP 404 on a mismatch. Requests without an identity share the
anonymous binding. Require a non-null caller in your handler for caller-specific work.

Use the same setting on all replicas. Changing the setting prevents retries and reads of records
created under the other setting, including older unbound records. Older records still recover
with `None`. Binding leaves invocation and session keys and tool authorization unchanged.

The LangGraph template calls `app.enable_caller_scope()` during startup when opted in. On Apps
this enables caller binding automatically, requires a signed-in caller and scopes invocation
and session keys before submission and lookup. Each caller gets a separate key space, even
when reusing a public UUID from an older invocation. Existing records are not migrated.
The public invocation UUID is unchanged and `context.caller_scoped` is true. Resolve the same
owner on custom routes with `app.caller_scope(request)`. It returns `None` locally or when
disabled. Caller scope and request-user authorization are mutually exclusive.

Clients may also supply an optional top-level `session_id`. Runtime persists it separately from the
opaque `input`, serializes invocations that share it, and exposes it as `context.session_id`. If it
is omitted, the invocation remains sessionless; Runtime does not infer it from the invocation ID,
the input payload, a handler response, or `X-Routing-Key`.

- **Synchronous:** Wait for the result in the POST response.
- **Streaming (`stream: true`):** Receive progress events as Server-Sent Events (SSE).
- **Background (`background: true`):** Return immediately with `202`, then poll for the result.
  Add `stream: true` to include an events URL in the response.
- **Reconnect:** Read stored events with `GET .../events?after=<last-event-id>`.

These examples use an agent that returns `{"answer":"Hello"}` and emits `delta` events. The input,
output, and application event payloads are defined by your agent or framework adapter.

| API endpoint | Request | Response |
| --- | --- | --- |
| `POST /api/invocations` | `{"id":"550e8400-e29b-41d4-a716-446655440000","session_id":"support-case-123","input":{"messages":[{"role":"user","content":"Hello"}]}}` | `200`<br>`{"id":"550e8400-e29b-41d4-a716-446655440000","status":"completed","output":{"answer":"Hello"}}` |
| `POST /api/invocations` | `{"id":"550e8400-e29b-41d4-a716-446655440000","session_id":"support-case-123","input":{"messages":[{"role":"user","content":"Hello"}]},"stream":true}` | `200 text/event-stream`<br>`id: 1`<br>`event: run.started`<br>`data: {"type":"run.started"}`<br><br>`id: 2`<br>`event: delta`<br>`data: {"type":"delta","content":"Hello"}`<br><br>`id: 3`<br>`event: run.completed`<br>`data: {"type":"run.completed"}` |
| `POST /api/invocations` | `{"id":"550e8400-e29b-41d4-a716-446655440000","session_id":"support-case-123","input":{"messages":[{"role":"user","content":"Hello"}]},"background":true}` | `202`<br>`{"id":"550e8400-e29b-41d4-a716-446655440000","status":"queued","status_url":"/api/invocations/550e8400-e29b-41d4-a716-446655440000"}` |
| `POST /api/invocations` | `{"id":"550e8400-e29b-41d4-a716-446655440000","session_id":"support-case-123","input":{"messages":[{"role":"user","content":"Hello"}]},"background":true,"stream":true}` | `202`<br>`{"id":"550e8400-e29b-41d4-a716-446655440000","status":"queued","status_url":"/api/invocations/550e8400-e29b-41d4-a716-446655440000","events_url":"/api/invocations/550e8400-e29b-41d4-a716-446655440000/events"}` |
| `GET /api/invocations/550e8400-e29b-41d4-a716-446655440000` | — | `200`<br>`{"id":"550e8400-e29b-41d4-a716-446655440000","status":"completed","output":{"answer":"Hello"}}` |
| `GET /api/invocations/550e8400-e29b-41d4-a716-446655440000/events?after=1` | — | `200 text/event-stream`<br>`id: 2`<br>`event: delta`<br>`data: {"type":"delta","content":"Hello"}`<br><br>`id: 3`<br>`event: run.completed`<br>`data: {"type":"run.completed"}` |
| `POST /api/invocations` (the model rate-limited the agent) | `{"id":"550e8400-e29b-41d4-a716-446655440000","input":{"messages":[{"role":"user","content":"Hello"}]}}` | `429`, `Retry-After: 7`<br>`{"id":"550e8400-e29b-41d4-a716-446655440000","status":"failed","error":{"code":"UPSTREAM_RATE_LIMITED","type":"openai.RateLimitError","message":"Exceeded workspace input tokens per minute rate limit","upstream_status":429,"upstream_code":"REQUEST_LIMIT_EXCEEDED","retry_after":7}}` |

### Failures

When the agent raises, the synchronous response, `GET /api/invocations/{id}`, and the `run.failed`
event carry the same `error` object. The full traceback stays in the server log.

| `error.code` | Status | Cause |
| --- | --- | --- |
| `UPSTREAM_RATE_LIMITED` | `429` | An upstream call returned 429. `Retry-After` is set when the upstream sent one. |
| `UPSTREAM_TIMEOUT` | `504` | An upstream call timed out. |
| `UPSTREAM_ERROR` | `502` | An upstream call returned another HTTP error. |
| `AGENT_ERROR` | `500` | Any other exception in agent code. |

`type` is the exception class. `message` has credentials and tracebacks removed and is at most 300
characters. `upstream_status`, `upstream_code`, and `retry_after` appear only when known.
Request-user auth failures (`MCP_*` codes) keep their status and `{"error": {...}}` body.

### External browser clients

`DurableAgentServer` supports opt-in CORS for exact HTTP(S) origins. Configure `[cors].allowed_origins`
in `agent.toml`, or record it with `agentbricks deploy --allowed-origin https://chat.example.com`.
Both deploy and dev translate the manifest into the JSON array in `AGENTBRICKS_CORS_ALLOWED_ORIGINS`;
the server reads it at startup. An empty allowlist disables CORS. Redeploy after changes.
Origins must use ASCII/punycode hostnames; Unicode input is rejected. Copy `window.location.origin`
from the frontend's browser console for its serialized origin. IPv6 addresses are compressed before
matching browser requests.
See the [browser integration journey](../../../README.md#call-an-agent-from-an-external-browser-cors)
for authentication, streaming, replacing/clearing origins, and Apps ingress limitations.

When embedding the server without the CLI, pass an explicit allowlist. This overrides the environment:

```python
app = DurableAgentServer(allowed_origins=["https://chat.example.com"])
```

The server handles CORS preflight before invocation validation/auth and wraps its error middleware
so uncaught HTTP errors carry CORS headers. It allows `GET`/`POST`, including SSE and replay,
and `Authorization`, `Content-Type`, `X-Routing-Key`, and `Last-Event-ID` request headers.
Only approved origins receive access to responses. Cross-origin cookie credentials are disabled;
send a Databricks OAuth bearer token using `fetch` with `credentials: "omit"`.
Apps ingress continues to authenticate requests; runtime CORS cannot modify ingress-generated errors.

For an older SDK runtime, a middleware workaround can be applied in the project's `runtime/main.py`
after registering all handlers and any UI routes:

```python
from fastapi.middleware.cors import CORSMiddleware

# `server` is the DurableAgentServer with invoke/recover handlers already registered.
app = CORSMiddleware(
    server,
    allow_origins=["https://chat.example.com"],
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Routing-Key", "Last-Event-ID"],
    allow_credentials=False,
)
```

Expose this wrapped `app` through the existing Uvicorn entry point. The same ingress limitations apply.

## Execution state and agent state

The state diagram below applies to both authorization policies. Request-user authentication is a
process-local input to the active first attempt; it is not part of the Runtime Store, Session Store,
or Memory Store.

```mermaid
flowchart LR
    CLIENT[Client] <-->|invoke, poll, stream, reconnect| RUNTIME["Managed Runtime / HTTP server"]
    RUNTIME -->|invoke or recovery hook| AGENT["Agent loop"]
    AGENT -->|stream events and result| RUNTIME
    RUNTIME <--> RUNTIME_STORE[("Runtime Store<br/>requests, status, heartbeats,<br/>events, and results")]
    AGENT <--> SESSION_STORE[("Session Store<br/>conversation state and checkpoints")]
```

- **Runtime Store:** Requests, status, heartbeats, events, and results used by the runtime to manage
  invocations, serve polling and reconnection, and detect interrupted work.
- **Session Store:** Conversation history and framework checkpoints used by the agent. A recovery
  handler can use these checkpoints to resume the agent loop.
- **Memory Store:** Long-term facts and preferences reused across conversations.

### Local development

`agentbricks dev` supports the same invocation APIs with an **In-process Runtime Store**. Run state,
events, and results are lost when the serving process exits. Interrupted work is not automatically
restarted. Session and Memory Store persistence is separate from this local execution state.

### Deployed execution

`agentbricks deploy` provisions a dedicated PostgreSQL database for each deployment with `server = "agentbricks"` and
reuses it on redeployment. Results and events survive worker restarts, and any replica can serve
polling and stream-reconnection requests. With a recovery handler registered, the runtime detects stale
heartbeats and starts a replacement attempt on an available worker in the same recovery group.

Queued invocations stay on the accepting worker, which holds their user credentials in memory.
Each session queue head gets fresh grace to start. With `@app.recover`, abandoned queued work and
stale active attempts can transfer within the same recovery group; app-auth calls the recovery
handler. OBO takeover fails with `MCP_USER_AUTH_RECOVERY_UNSUPPORTED`, even before the first attempt.

Reconnecting replays saved events; it does not restore execution credentials. Fresh credentials on
an idempotent retry do not authorize recovery.

For a pending approval, the same signed-in user can resume a saved interruption in the current
LangGraph and OpenAI Agents templates. Submit the decision with a new invocation `id` and the
same `session_id`. This invocation uses its own request credentials. Bind a Session Store to keep
the paused state across worker restarts. The Runtime Store alone does not preserve that state.

Schema additions are automatic. Upgrade every replica sharing the store before relying on affinity.
See [worker affinity and request auth](ARCHITECTURE.md#worker-affinity-and-request-auth) for the
ownership, recovery-group, and credential-lifetime rules.

Recovery is **at-least-once**: an interrupted attempt may already have performed external side
effects before its replacement starts. Make those operations idempotent. Request deduplication
does not guarantee that agent code or external side effects execute only once.

The managed deployment provisions the Runtime Store's database, schema, and access, so you do not
create or bind it separately. Session and Memory Stores are independently named resources that
can be shared intentionally between agents.

Changing the server type of an existing deployment is not supported. Scaffold a new project with
the desired `agentbricks init --server` option and deploy it under a new name. `agent.toml` remains editable,
but changing its `server` field does not convert application code or clean up deployment resources.

For runtime contributors, see the [architecture and code map](ARCHITECTURE.md).
