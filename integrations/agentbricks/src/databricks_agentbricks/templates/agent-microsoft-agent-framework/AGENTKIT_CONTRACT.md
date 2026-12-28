# Managed runtime integration contract for Microsoft Agent Framework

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
Metadata alone does not integrate adapters. Install a compatible
`databricks-agentbricks[microsoft-agent-framework]` distribution (Python 3.11+), supply the real
command in `app.yaml`, load configuration before adapters, and listen on the app port. The Agent
Bricks CLI and runtime find `agent.toml` from the working directory or `AGENTBRICKS_PROJECT_ROOT`.
Keep credentials out of `app.yaml`.

Store binding commands declare intent. `dev` and `deploy` resolve or provision declared stores and
supply runtime config; deploy grants app access. The resolved Memory Store ID reaches the runtime
as `AGENT_MEMORY_STORE`, rather than being stored as an ID in the manifest. Do not hardcode values
that make later bindings ineffective.

The model provider is a choice, not a requirement. The template's [agent/agent.py](agent/agent.py)
uses `chat_client(model)`: Agent Framework's `OpenAIChatCompletionClient` pointed at the Databricks
Unity Catalog AI Gateway (`<host>/ai-gateway/mlflow/v1`) with workspace auth and a `system.ai.*`
model. An agent may keep another Agent Framework chat client instead (for example Azure OpenAI or
Foundry); deployment must then ensure that provider and its credentials are reachable from the app.

### Tools

Use `databricks_agentkit.microsoft_agent_framework.mcp_tools()` for MCP, UC function, Genie (MCP),
and sandbox bindings, combining them with agent-owned tools without duplicates. Each is a
`DatabricksMCPTool` (an mcp 1.x streamable-HTTP session) that signs requests with Databricks auth;
sandbox tools carry the manifest's downscoping in every call's `_meta`. Connect them for the request
(`async with`), then pass each one's `functions` (Agent Framework `FunctionTool`s) to the agent. Genie Agent bindings arrive as tools from `genie_tools()`. Local Python tools belong in
source; the template discovers `@tool` functions through [agent/tools/__init__.py](agent/tools/__init__.py).

Feed selected tools into the agent's tool list while preserving approval policy. Local tools that
gate on approval declare `approval_mode="always_require"`. For CLI-declared MCP tools, add their
exposed tool names to the template's `REQUIRE_APPROVAL` set, for example `{"send_message", "web_search"}`.
The template passes that policy to `mcp_tools(require_approval=...)` on every invocation,
including resumes. These are callable tool names, not manifest binding IDs or service names.
Agent-owned extra tools retain their own approval policy. New bindings must become effective
on the next agent construction or restart without another source edit.

### Sessions and memory

Add `history_provider(session_id, actor)` to the agent's `context_providers` and pass an
`AgentSession(session_id=session_id)` to `agent.run`. The provider stores each `Message.to_dict()`
in the bound Session Store, or keeps the transcript in process when none is bound; explicit
arguments and environment overrides take precedence. The actor is only recorded when the store
session is created; transcripts are looked up by `session_id` alone, so namespace `session_id`
yourself if users could reuse one. Agent Framework's server-side threads (`service_session_id`) are
not used: the gateway path is stateless Chat Completions.

Include `memory_tools(actor)` in the agent's tool list. It returns no tools when unconfigured.
Its closures capture actor identity, so never reuse them across users. The application owns
trusted actor/tenant authentication; a payload field alone does not establish identity. The
template adapter reads `input.actor` and defaults it to the session ID, so memory carries across
sessions only when the client sends a stable actor.

### Tracing

Call `configure_tracing()` after loading config; it binds `mlflow.openai.autolog`, which records
each gateway call as an LLM span. Add `ToolSpanMiddleware()` to the agent's `middleware` for one
TOOL span per function call, and wrap agent execution, including streams, in
`start_trace(..., session_id=session_id)` so those spans share a root. MLflow has no Agent Framework
autolog, so Agent Framework's own agent and OpenTelemetry spans are not in MLflow traces. The helper
enables tracing when destination and experiment settings are present and disables it otherwise.

## Managed server adapter

For the managed invocation protocol, construct `DurableAgentServer` in [runtime/main.py](runtime/main.py)
and register [runtime/adapter.py](runtime/adapter.py) hooks. Keep framework-native execution in
[agent/agent.py](agent/agent.py), independent of runtime request/context types.

The invoke hook translates opaque application input, runs the agent through `agent.run(...,
stream=True)`, translates `AgentResponseUpdate`s into delta and message events, calls
`await context.emit(event)`, and returns JSON output. DurableAgentServer owns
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

A tool that requires approval makes the run finish with `function_approval_request`s in
`response.user_input_requests`; the adapter reports them as one `interrupt` event whose
`action_requests` carry each call's `name`, `args`, and `call_id`. Resume with a new authenticated
invocation (new UUID, same `session_id` and `input.actor`, if set) whose input is
`{"resume": {"decisions": [{"type": "approve", "call_id": "..."}]}}`, one decision per pending call.
The runtime namespaces the session by the authenticated user. Build new tool clients and MCP
connections from that request's `workspace_client_for` resolver, restore the saved
`AgentSession.from_dict(...)` (Agent Framework binds approval responses to the pending requests it
recorded there), and send the decisions as `function_approval_response`s. Persist JSON state only;
never retain the live agent, resolver, or credential-bound clients.

Invalid decisions return `INVALID_APPROVAL` before consuming state. Approval uses the browser's
existing login when valid; it does not require an additional login merely because the previous
invocation paused.

This is a first attempt for a new invocation, not `@app.recover`. Automatic OBO recovery remains
unsupported because no new authenticated request supplies credentials.

### Recovery and durability

Runtime Store persistence covers invocations and emitted events. The harness saves the paused
`AgentSession` and its pending requests in a separate Session Store session before emitting
interrupts. These checkpoints never enter the conversation transcript. With a binding, pending
approvals survive worker loss; without one they stay process-local. Concurrent workers require
shared Runtime Store scheduling.

Validate every decision before changing saved state. Persist a consumed marker before continuing
an accepted approval; subsequent resume requests must not rerun it, even after failure or recovery.
If execution was interrupted after acceptance, its outcome may be uncertain; check the invocation
and tool side effects before starting a new ordinary turn with a new invocation ID. A later pause
saves new approval state. Completed responses remain the runtime's responsibility.

Register recovery when intended. The recover hook replays the persisted application input against
the same session, except for already accepted approvals, and prepends a system instruction
warning that the prior attempt may have partially completed. Agent Framework agents have no
node-level checkpoint continuation (Workflows checkpoints are not used); replayed side effects must
be idempotent.

## Optional chat app

No CLI command requires the chat UI. The default overlay supplies it; `--disable-chat-app` omits
it. When adopting it, inspect `CHAT_APP.md`, `runtime/ui.py`, and browser code. Adapt model choice,
history, approval interrupts, and authentication to the actual agent. Its message-oriented
assumptions must not silently change custom application behavior.
