# Managed runtime integration contract for Google ADK

This document owns the requirements shared by generated projects and existing agents adopting
the managed runtime. The [README](README.md) owns commands and HTTP examples; adapter docstrings own API details.
The adjacent template is an example, not a required agent architecture. Runtime internals live in
the installed package's runtime guide.

## Command requirements

Agent Bricks CLI commands operate on an application directory; they do not rewrite its agent. Each capability
needs runtime wiring as well as manifest configuration.

| Command | Required integration |
| --- | --- |
| `dev`, `deploy` | Installable dependencies and an `app.yaml` command starting the application |
| `tools add mcp`, `uc-function`, `genie`, `sandbox` | Load bindings into agent tool lists and tool execution |
| `sessions bind` | Select the bound session store and supply session/actor identity; off by default in `dev`, connects after `deploy` |
| `memory bind` | Include bound, actor-scoped memory tools in the agent tool list; off by default in `dev`, connects after `deploy` |
| `tracing bind`, `tracing unbind` | Initialize tracing and open a root span from resolved config |
| `endpoint invoke` | An HTTP endpoint; the caller supplies its path and complete request body |

### Project and startup

Use `agent.toml` for framework, tool/store bindings, and tracing. The existing `.agentbricks/project.toml`
file records framework and template provenance; keep it when working with projects that have it.
Metadata alone does not integrate adapters. Install a compatible `databricks-agentbricks[google-adk]`
distribution, supply the real command in `app.yaml`, load configuration before adapters, and listen
on the app port. The Agent Bricks CLI and runtime find `agent.toml` from the working directory or
`AGENTBRICKS_PROJECT_ROOT`. Keep credentials out of `app.yaml`.

Store binding commands declare intent. `dev` and `deploy` resolve or provision declared stores and
supply runtime config; deploy grants app access. The resolved Memory Store ID reaches the runtime
as `AGENT_MEMORY_STORE`, rather than being stored as an ID in the manifest. Do not hardcode values
that make later bindings ineffective.

The model provider is a choice, not a requirement. The template's [agent/agent.py](agent/agent.py)
uses `chat_model("system.ai.*")`, an ADK `LiteLlm` model that calls the Unity Catalog AI Gateway's
OpenAI-compatible route with the app's Databricks auth, refreshed on every call. An agent may keep
its existing model instead (for example a Gemini model string with a Google API key). Whichever is
chosen, deployment must ensure the model is reachable from the app.

### Tools

Use `databricks_agentkit.google_adk.mcp_toolsets()` for MCP, UC function, Genie One, and sandbox
bindings, combined with agent-owned toolsets from [agent/mcps.py](agent/mcps.py). Sandbox bindings
become a `DatabricksSandboxToolset`, which sends the binding's `_meta` policy (`downscope`,
`databricks_access_token_included`) on every `tools/call`; ADK's own `McpTool` cannot. Genie Agent
bindings arrive as tools from `genie_tools()`. Local Python tools belong in source; the template
collects module-level `FunctionTool`s through [agent/tools/__init__.py](agent/tools/__init__.py).

Feed selected tools into the agent's tool list while preserving approval policy. Local tools that
gate on approval use `FunctionTool(fn, require_confirmation=True)`. For CLI-declared MCP tools, add
their exposed tool names to the template's `REQUIRE_APPROVAL` set, for example
`{"send_message", "web_search"}`. The template passes that policy to
`mcp_toolsets(require_approval=...)` on every invocation, including resumes. These are callable tool
names, not manifest binding IDs or service names. Agent-owned toolsets keep their own policy. Build
toolsets per invocation, so new bindings take effect on the next invocation.

### Sessions and memory

Pass `session_service()` as `Runner(session_service=...)` and the actor as
`run_async(user_id=...)`. It selects the bound Session Store (`DatabricksSessionService`, one store
item per ADK event) or a process-wide `InMemorySessionService`; explicit arguments and environment
overrides take precedence. The session's events hold the transcript, each event's `state_delta`,
and pending tool confirmations. `user:` and `app:` state stay in that session; they are not shared
across sessions. Restart after a binding change.

Include `memory_tools(actor)` in the agent's tool list. It returns no tools when unconfigured.
Its closures capture actor identity, so never reuse them across users. These are ADK tools, not a
`BaseMemoryService`: `load_memory` and `preload_memory` are not backed by the managed store. The
application owns trusted actor/tenant authentication; a payload field alone does not establish
identity. The template adapter reads `input.actor` and defaults it to the session ID, so memory
carries across sessions only when the client sends a stable actor.

### Tracing

Call `configure_tracing()` after loading config; it binds `mlflow.litellm.autolog` for LLM spans.
Pass `tracing_plugin()` in `App(plugins=[...])` for tool spans, then wrap agent execution, including
streams, in `start_trace(..., session_id=session_id)`. The root span lets the children attach. The
helper enables tracing when destination and experiment settings are present and disables it
otherwise. ADK's native OpenTelemetry agent spans are not forwarded to MLflow.

## Managed server adapter

For the managed invocation protocol, construct `DurableAgentServer` in [runtime/main.py](runtime/main.py)
and register [runtime/adapter.py](runtime/adapter.py) hooks. Keep framework-native execution in
[agent/agent.py](agent/agent.py), independent of runtime request/context types.

The invoke hook translates opaque application input, runs the agent through the ADK `Runner`,
translates native events, calls `await context.emit(event)`, and returns JSON output. DurableAgentServer owns
foreground/background transport, polling, and replay. Invocation UUIDs differ from stable
application session IDs; the `X-Routing-Key` sticky-routing header is not the application session.
`DurableAgentServer` accepts the application session as an optional top-level `session_id`; this
template requires it for conversation state. The adapter reads it only from `InvocationContext`
and does not echo it in the agent response; clients retain the value they submitted.
`X-Routing-Key` is routing only and is never used as the session ID. The header is non-blank, no
more than 128 UTF-8 bytes, used verbatim, and takes precedence over the legacy
`__Host-databricks-app-router` cookie (for routing).

The example assumes `messages` input and message, delta, and interrupt events. Custom inputs,
outputs, and interruptions require explicit mappings and must not be discarded to fit the example.

### Invocation requests

This template uses `/api/invocations`. Framework-specific fields belong under `input`.
For an authorized cross-conversation memory check, put `actor` inside the `input` object alongside
`messages`, not at the top level of the invocation:

```json
{
  "id": "11111111-1111-4111-8111-111111111111",
  "session_id": "memory-write",
  "input": {
    "messages": [
      {"role": "user", "content": "Remember this test fact: my test color is teal."}
    ],
    "actor": "memory-test-actor"
  }
}
```

Use fresh invocation UUIDs and a distinct test fact. Once the fact is stored, send a recall question
with a different `session_id`, keeping `input.actor` and the authenticated identity unchanged.
Two turns in the same session test conversation history, not cross-conversation memory.

A top-level `actor` is rejected by the transport. Message-list shorthand (`"input": [...]`) has no
actor field; the adapter defaults actor identity to `session_id`, so changing sessions also changes
the memory partition. Use object-form input for this check. With request-user authentication, the
adapter namespaces an explicit actor by the authenticated principal. The actor field does not
establish authentication; preserve the application's trusted identity mapping. Custom or migrated
adapters may use a different input contract.

### Interactive approval with user authentication

A gated tool call pauses the run: ADK records an `adk_request_confirmation` call in the session, and
the adapter emits an `interrupt` whose `value.action_requests` carry each paused call's `name`,
`args`, and `call_id`. Resume with a new invocation (new UUID, same `session_id` and
`input.actor`, if set) whose input is `{"resume": {"decisions": [{"type": "approve" | "reject",
"call_id": ...}]}}`, one decision per paused call. A rejection may add a string `message`;
`approval_plugin()` in `App(plugins=[...])` passes it to the model. Invalid decisions return
`INVALID_APPROVAL` before any call is answered. A new message while a call is paused is rejected. With request-user
authentication, the runtime namespaces the session by the authenticated user, and the resumed
invocation builds its tool clients from that request's `workspace_client_for` resolver.

This is a first attempt for a new invocation, not `@app.recover`. Automatic OBO recovery remains
unsupported because no new authenticated request supplies credentials.

### Recovery and durability

Runtime Store persistence covers invocations and emitted events. The pause lives in the session's
events, so it survives worker loss when a Session Store is bound and stays process-local otherwise.
Once a decision is appended, the call is no longer pending, so a repeated resume does not rerun it.
Concurrent workers require shared Runtime Store scheduling.

Register recovery when intended. The recover hook replays the persisted application input against
the same session and adds a text part warning that the prior attempt may have partially completed.
ADK has no node-level checkpoint continuation here; replayed side effects must be idempotent.

## Optional chat app

No CLI command requires the chat UI. The default overlay supplies it; `--disable-chat-app` omits
it. When adopting it, inspect `CHAT_APP.md`, `runtime/ui.py`, and browser code. Adapt model choice,
history, approval interrupts, and authentication to the actual agent. Its message-oriented
assumptions must not silently change custom application behavior.
