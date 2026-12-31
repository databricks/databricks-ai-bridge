# Microsoft Agent Framework template

A Microsoft Agent Framework (`agent_framework`, Python) agent served by
`databricks_agentkit.DurableAgentServer`. It calls a Databricks-hosted `system.ai.*` model through
the AI Gateway with your Databricks auth. The managed runtime keeps invocation state and events in
memory during `agentbricks dev`. Deployment attaches a persistent Runtime Store, so invocation
state and events survive process loss and interrupted work can be recovered.

The generated project separates portable agent execution from the managed HTTP protocol:

```text
client -> runtime/main.py -> runtime/adapter.py -> agent/agent.py:run_agent
```

- `agent/agent.py` owns the framework-native agent, sessions, tools, MCP lifetime, HITL state, and
  `run_agent`.
- `agent/checkpoints.py` persists the example's checkpoints through the Session Store.
- `runtime/adapter.py` owns the agent-author integration hooks: runtime input/output translation plus
  `invoke` and `recover`.
- `runtime/main.py` constructs the server and registers those hooks.

To bring an existing Agent Framework agent, keep its normal execution code in `agent/agent.py`,
expose a `run_agent` function that yields the native `agent.run(..., stream=True)` stream, and make
only the small payload/event mapping changes needed in `runtime/adapter.py`.

## What differs from the other templates

| Area | This template |
| --- | --- |
| Model | `chat_client(model)`: Agent Framework's Chat Completions client on the AI Gateway |
| Sessions | `history_provider(...)` over the Session Store; in process locally |
| Memory, MCP, UC functions, Genie, sandbox | Same coverage as the other templates |
| Tracing | Root, LLM, and tool spans. No Agent Framework autolog exists, so its own agent spans are not in MLflow |
| Recovery | Replays the input against the same session; no node-level continuation |
| Not used | Workflows, hosted (Responses API) tools, Azure credentials, server-side threads |

## Run locally

```bash
agentbricks dev
```

The API is available at `http://localhost:8000/api/invocations`, or on the port you pass with
`--app-port`. Requests can fail for a few seconds while the server starts; wait for
`Uvicorn running on ...` in the log.

Every request supplies a UUID `id`.
That ID is the invocation identifier and idempotency key. Supply the stable application session as
the top-level `session_id`; agent-specific values live inside the opaque `input` object:

```bash
SESSION_ID=$(uuidgen)
INVOCATION_ID=$(uuidgen)

curl -sS http://localhost:8000/api/invocations \
  -H 'Content-Type: application/json' \
  -d "{\"id\":\"$INVOCATION_ID\",\"session_id\":\"$SESSION_ID\",\"input\":{\"messages\":[{\"role\":\"user\",\"content\":\"What time is it? Use your tool.\"}]}}"
```

Reuse `SESSION_ID` for multi-turn conversation history. Generate a new `INVOCATION_ID` for each
turn. Retrying the same request with the same invocation ID returns the persisted result; changing
the request while reusing the ID returns `409`.

## Long-term memory

The Session Store keeps one conversation's state, keyed by the top-level `session_id`. The Memory Store
keeps facts the agent recalls across conversations, keyed by `actor`: `runtime/adapter.py` reads
`input.actor` and passes it to `memory_tools(actor)`. If you leave out `actor`, it defaults to the
`session_id`, so long-term memory won't carry across sessions. For memory that persists, pass a stable
`actor`, such as the end user's ID, from trusted application context. With a request-user
(`auth = "user"`) tool bound, the adapter also namespaces a supplied `actor` to the signed-in user; see
[Request-user authorization](#request-user-authorization).

Memory is off by default under `agentbricks dev`, so try it against the deployed app: two
invocations with different `session_id`s and the same `actor`.

```bash
ACTOR=user-123

# Conversation 1: the agent saves a fact with its memory tool.
agentbricks --profile <profile> endpoint invoke agent-bricks-<name> --path /api/invocations \
  --json "{\"id\":\"$(uuidgen)\",\"session_id\":\"$(uuidgen)\",\"input\":{\"actor\":\"$ACTOR\",\"messages\":[{\"role\":\"user\",\"content\":\"Remember that I prefer answers as bullet points.\"}]}}"

# Conversation 2: a new session_id, same actor, so the agent can recall it.
agentbricks --profile <profile> endpoint invoke agent-bricks-<name> --path /api/invocations \
  --json "{\"id\":\"$(uuidgen)\",\"session_id\":\"$(uuidgen)\",\"input\":{\"actor\":\"$ACTOR\",\"messages\":[{\"role\":\"user\",\"content\":\"How do I like my answers formatted?\"}]}}"
```

## Invocation modes

- Foreground: omit `background` and `stream`; the response contains the agent result under `output`.
- Foreground streaming: set `stream: true`; the response is SSE backed by persisted events.
- Background: set `background: true`; poll the returned `status_url`.
- Background streaming: set both flags; the `202` response includes `status_url` and `events_url`.

```bash
INVOCATION_ID=$(uuidgen)
curl -sN http://localhost:8000/api/invocations \
  -H 'Content-Type: application/json' \
  -d "{\"id\":\"$INVOCATION_ID\",\"session_id\":\"$SESSION_ID\",\"input\":{\"messages\":[{\"role\":\"user\",\"content\":\"Count to three.\"}]},\"stream\":true}"

INVOCATION_ID=$(uuidgen)
curl -sS http://localhost:8000/api/invocations \
  -H 'Content-Type: application/json' \
  -d "{\"id\":\"$INVOCATION_ID\",\"session_id\":\"$SESSION_ID\",\"input\":{\"messages\":[{\"role\":\"user\",\"content\":\"Summarize durable agents.\"}]},\"background\":true}" | jq
curl -sS "http://localhost:8000/api/invocations/$INVOCATION_ID" | jq
```

SSE records contain events translated by `runtime/adapter.py`: token `delta`s, completed `message`s,
and HITL `interrupt`s. Replay from a cursor with
`GET /api/invocations/{id}/events?after={sequence}`.

A message's `content` is its answer text. Models that reason (Claude 5.x) add a separate
`{"role": "assistant", "content": [{"type": "reasoning", ...}]}` message before the answer.

## Human approval

`send_message` requires approval. When output or the event stream contains an `interrupt`, submit a
new invocation with the same application session:

```json
{
  "id": "<new-uuid>",
  "session_id": "<same-session-id>",
  "input": {
    "resume": {"decisions": [{"type": "approve", "call_id": "<action-request-call-id>"}]}
  }
}
```

Supply one decision per `action_requests` entry, in order, using its `call_id`. A decision's `type`
must be `approve` or `reject`. A rejection may include a string `message`, but it is not forwarded:
Agent Framework approval responses carry no reason, so the model sees only that the user rejected
the call.

OBO tools (`auth = "user"`) support the same interactive approval flow. The same signed-in user
submits a new invocation with the same `session_id` and, if supplied, `input.actor`. The harness
rebuilds the agent and tool clients using the new request's credentials, then restores the saved
`AgentSession` into that agent. It never retains the previous request's live agent or clients.
The browser normally uses its existing authenticated session; a page refresh or another login is
unnecessary unless that session has expired. Automatic OBO crash recovery remains unsupported.

Malformed decisions return `INVALID_APPROVAL` before consuming the pending approval. Correct the
decision and submit it with a new invocation ID. Agent Framework approvals support approve/reject;
LangGraph also supports editing a pending tool call according to its middleware policy.

Pending approvals survive restarts when a Session Store is bound. The harness saves the paused
`AgentSession` separately from conversation history; without a binding, it stays process-local. Invalid
decisions leave the approval intact. A valid decision consumes it before execution, so submitting
it again cannot repeat the action. If execution fails after acceptance, check the invocation and
tool side effects: the outcome may be uncertain, and the approval will not be retried automatically.
You can start a new conversation turn; any later approval prompt requires its own decisions.
Concurrent workers require a shared Runtime Store to serialize invocations within a session.

## Crash recovery

`runtime/main.py` always registers the adapter's `invoke` and `recover` hooks. Both call the same
`agent.agent.run_agent` function. Agent Framework agents do not expose LangGraph-style node
checkpoints. An approval already accepted by the harness cannot be recovered by rerunning it. For
other invocations, `recover` replays the original application input against the same session. The
adapter prepends a system instruction telling the agent that this is a recovery attempt and that
some tool calls or external side effects may already have completed or may still be in progress.
When deployment attaches a Runtime Store, invocation state and emitted events survive process loss
and the runtime can call `recover` on a replacement worker. Without a Runtime Store, invocation state
remains process-local and interrupted work is not automatically recovered. Replayed turns may repeat
external side effects; tools must be idempotent.

## Chat app

The browser UI is included by default. It generates a stable application session ID in local
storage, sends it as the top-level `session_id`, and generates a fresh invocation UUID per turn.
Use `agentbricks init --framework microsoft-agent-framework --disable-chat-app` for API-only output.

## Configure and deploy

- Change the model, instructions, tools, and framework-native execution in `agent/agent.py`.
- Change `runtime/adapter.py` only to map a different application input/output contract.
- Add local tools under `agent/tools/`; modules are auto-discovered.
- Add MCP tools in `agent/mcps.py` or with `agentbricks tools add mcp`.
- Bind long-term memory with `agentbricks memory bind <store>`; `agentbricks deploy` creates the
  store if it doesn't exist. Memory and session stores are off by default in `agentbricks dev` (the
  chat app shows "Not connected" for memory locally) and connect after deploy. To start with
  memories already in the store, create it and add entries before you bind and deploy:

  ```bash
  agentbricks memory stores create --name <store>    # prints a Store ID
  agentbricks memory entries create --store <Store ID> --actor-id you@example.com \
    --path /preferences/style.md --content "Prefers concise answers."
  ```

  `--path` is the entry's key in the store, not a file on your machine; the deployed chat app uses
  the signed-in user's email as the actor.
- Route the agent's model through a Unity Gateway model service you own with
  `agentbricks experimental models bind`, then search for a better model and prompt on your own
  eval set with `agentbricks experimental models upgrade`. These commands are experimental, so
  their flags may change between releases.
- Bind durable transcript history with `agentbricks sessions bind <store>`.
  Session stores are off by default in `agentbricks dev`; the binding takes effect after
  `agentbricks deploy`.

```bash
agentbricks --profile <profile> deploy my-agent --source .
```

When deployment provisions a dedicated Runtime Store, only the app-owned
`databricks_agentkit_runtime_<hash>` schema and runtime tables are added. Managed Runtime Store
deployments use their own default schema.

To keep a session on one app replica (sticky routing), set the `X-Routing-Key` request header to your
stable session id on every call. It is a routing hint only: non-blank, no more than 128 UTF-8 bytes,
used verbatim, and it takes precedence over the legacy `__Host-databricks-app-router` cookie. It is not
authentication and is never used as the application's session id. Send that separately as the
top-level `session_id` in the request body.

# Request-user authorization

Declared tools in `agent.toml` select `auth = "user"` or `auth = "app"`; legacy missing auth
continues to use the application/default identity. Deployed user tools require the request resolver
and never fall back to application credentials. Model, memory-service, session-service, and custom
MCP server credentials are unchanged.

`runtime/main.py` derives the invocation policy after `configure()`. The runtime adapter namespaces
public session IDs and actor values for the request owner, then passes only `workspace_client_for`
to the framework-native agent. Internal session keys are never returned to clients.

User-policy invocations use the existing Runtime for synchronous, streaming, and background calls,
including status polling, event replay, and invocation-ID idempotency. The Runtime Store persists no
credential; request-user authentication remains process-local for the active first attempt. A
replacement attempt fails with `MCP_USER_AUTH_RECOVERY_UNSUPPORTED` before agent code runs.
Interactive approvals use new authenticated invocations and the harness's existing JSON checkpoint
store. Existing namespaced memory and conversation-store behavior is unchanged; OBO does not add
another saver.

Existing generated projects must update their copies of `agent/agent.py` and `runtime/adapter.py`
to remove the OBO pause/resume rejection guards and translate malformed decisions to
`INVALID_APPROVAL`. Upgrading the installed package alone does not rewrite these files. Keep the
runtime's automatic-recovery guard.
