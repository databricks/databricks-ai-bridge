# LangGraph agent template

A LangGraph agent served by `databricks_agentkit.DurableAgentServer`. The managed runtime keeps invocation state and events in
memory during `agentbricks dev`. Deployment attaches a persistent Runtime Store, so invocation state and
events survive process loss. See [Crash recovery](#crash-recovery) for when work can resume.

The generated project separates portable agent execution from the managed HTTP protocol:

```text
client -> runtime/main.py -> runtime/adapter.py -> agent/agent.py:run_agent
```

- `agent/agent.py` owns the framework-native agent, sessions, tools, MCP lifetime, and `run_agent`.
- `runtime/adapter.py` owns the agent-author integration hooks: runtime input/output translation plus
  `invoke` and `recover`.
- `runtime/main.py` constructs the server and registers those hooks.

To bring an existing LangGraph agent, run `agentbricks init --framework langgraph --existing .` in its
project and follow the generated prompt in your coding agent. The migration skill and this template share
[AGENTKIT_CONTRACT.md](AGENTKIT_CONTRACT.md), which owns integration requirements. This README owns
configuration and client examples; [AGENTS.md](AGENTS.md) provides the development map.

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

Reuse `SESSION_ID` for multi-turn conversation state. Generate a new `INVOCATION_ID` for each turn.
Retrying the same request with the same invocation ID returns the persisted result; changing the
request while reusing the ID returns `409`.

## Long-term memory

The Session Store keeps one conversation's state, keyed by the top-level `session_id`. The Memory Store
keeps facts the agent recalls across conversations, keyed by `actor`: `runtime/adapter.py` reads
`input.actor` and passes it to `memory_tools(actor)`. If you leave out `actor`, it defaults to the
`session_id`, so long-term memory won't carry across sessions. For memory that persists, pass a stable
`actor` from trusted application context. Changing `actor` alone keeps the same conversation.
With [caller scope](#caller-scope-for-app-auth-tools), the signed-in user is always the actor,
including when you omit `input.actor`. The example below uses the default delegated mode.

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

`send_message` is gated by `HumanInTheLoopMiddleware`. Start a turn asking the agent to use that
tool. When the output or event stream contains an `interrupt`, submit a new invocation with the same
application session:

```json
{
  "id": "<new-uuid>",
  "session_id": "<same-session-id>",
  "input": {
    "resume": {"decisions": [{"type": "approve"}]}
  }
}
```

For OBO tools (`auth = "user"`), the same signed-in user submits the approval as a new
invocation. Keep the same `session_id` and, if supplied, `input.actor`. The new request supplies
its own user credentials; the paused invocation's credentials are discarded. The browser normally
uses its existing authenticated session, so approval does not require a page refresh or another
login unless that session has expired. Automatic crash recovery still cannot recover OBO work.

Malformed middleware decisions return `INVALID_APPROVAL` before the resume value is checkpointed,
so the user can correct the decision and submit it with a new invocation ID.

The default checkpointer is process-local. Bind a managed Session Store to preserve multi-turn and
paused LangGraph state across restarts (session stores are off by default in `agentbricks dev`; the
binding takes effect after `agentbricks deploy`):

```bash
agentbricks sessions bind my-agent-sessions
```

## Crash recovery

The Runtime Store can recover work after worker loss when request-user authorization is off.
Graph checkpoints require a separate Session Store for persistence. Recovery can replay work,
so tools must tolerate repeated side effects.
See [Recovery and durability](AGENTKIT_CONTRACT.md#recovery-and-durability).

## Chat app

The browser UI is included by default. It generates a stable application session ID in local
storage, sends it as the top-level `session_id`, and generates a fresh invocation UUID per turn.
Use `agentbricks init --framework langgraph --disable-chat-app` for API-only output.

## Configure and deploy

- Change the model, instructions, tools, graph, and framework-native execution in `agent/agent.py`.
- Change `runtime/adapter.py` only to map a different application input/output contract.
- Add local tools under `agent/tools/`; modules are auto-discovered.
- Add MCP servers in `agent/mcps.py` or with `agentbricks tools add mcp`.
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
  the signed-in user's email as the actor when available in delegated mode. With caller scope
  or request-user authorization, the agent uses a scoped key, so a raw email key won't match.
- Route the agent's model through a Unity Gateway model service you own with
  `agentbricks experimental models bind`, then search for a better model and prompt on your own
  eval set with `agentbricks experimental models upgrade`. These commands are experimental, so
  their flags may change between releases.

Deploy from the project directory. With no NAME, `agentbricks deploy` uses the deployment name
`agentbricks init` recorded in `agent.toml`:

```bash
agentbricks --profile <profile> deploy
```

When deployment provisions a dedicated Runtime Store, only the app-owned
`databricks_agentkit_runtime_<hash>` schema and runtime tables are added. Managed Runtime Store
deployments use their own default schema.

To keep a session on one app replica (sticky routing), set the `X-Routing-Key` request header to your
stable session id on every call. It is a routing hint only: non-blank, no more than 128 UTF-8 bytes,
used verbatim, and it takes precedence over the legacy `__Host-databricks-app-router` cookie. It is not
authentication and is never used as the application's session id. Send that separately as the
top-level `session_id` in the request body.

## Caller scope for app-auth tools

To give each signed-in Databricks Apps user their own conversations and memory while tools run
as the app, add this entry to the `env` list in `app.yaml` and redeploy.

```yaml
env:
  - name: AGENTBRICKS_LANGGRAPH_CALLER_SCOPE
    value: "true"
```

Use this only behind [trusted Apps ingress](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/http-headers).
The server requires the Apps user identity and returns HTTP 401 when it is missing. Tools keep
their app permissions. This mode requires no forwarded access token and supports crash recovery.
It cannot be combined with request-user authorization. Local `agentbricks dev` stays unscoped.

Keep using public invocation and session IDs. The runtime scopes both to the signed-in caller,
including retries, polling and event replay. The agent ignores `input.actor` and shares memory
across that caller's sessions. The chat UI lists the caller's own chats and hides the actor
selector and store-wide pipeline controls.

**Compatibility.** Enable this option only with an SDK that provides
`DurableAgentServer.enable_caller_scope()`. Version 0.14.0 lacks this API. The updated template
stops at startup if enabled on an older SDK. For existing projects, update `runtime/main.py`,
`runtime/adapter.py` and, if using the UI, `runtime/ui.py` and `ui/app.js` together.
Older templates ignore this setting. Switching modes changes storage keys without migrating
prior conversations, memories or invocation IDs. Drain pending work and plan data migration
before switching. Use dedicated stores for this app.

## Request-user authorization

Declared tools in `agent.toml` select `auth = "user"` or `auth = "app"`; legacy missing auth
continues to use the application/default identity. Deployed user tools require the request resolver
and never fall back to application credentials. Model, memory-service, session-service, and custom
MCP server credentials are unchanged.

With both caller scope and request-user authorization off (the default for app-only tools),
the runtime uses supplied IDs directly. In this mode a trusted backend must assign or authorize
each user's invocation IDs, session IDs, and actors, including on retries and reads. An
`input.actor` value alone cannot establish ownership.

To require request-user credentials even with only `auth = "app"` tools, add this to
`agent.toml` and redeploy.

```toml
[auth.user]
required = true
```

This enables the same request-user policy as a tool with `auth = "user"`. In either case,
the deployed app requires a user identity and an on-behalf-of (OBO) access token from trusted
Apps ingress. Automatic recovery of in-flight work is unavailable even when every tool runs
as the app. Local `agentbricks dev` uses a single developer identity.

The runtime scopes invocation IDs (including retries, status and event replay) and session IDs to the
signed-in user. The adapter scopes an explicit `input.actor` to that user and otherwise uses the
scoped session ID. The chat transcript reloads with the same public `session_id`. This policy
does not migrate existing sessions or memories. Review the demo's store management routes
separately before sharing the app.

The adapter passes the `workspace_client_for` resolver to the agent. For synchronous, streaming,
and background calls, the worker keeps credentials in memory only for the first attempt. A replacement
attempt fails with `MCP_USER_AUTH_RECOVERY_UNSUPPORTED` before agent code runs.
Interactive approval uses a new authenticated invocation and rebuilds tools with that request's
credentials. The agent's existing namespaced memory, conversation store, and checkpointer behavior
is unchanged; OBO does not add another saver.

Existing generated projects must update their copies of `agent/agent.py` and `runtime/adapter.py`
to remove the OBO pause/resume rejection guards. Upgrading the installed package alone does not
rewrite these files. Keep the runtime's automatic-recovery guard.
