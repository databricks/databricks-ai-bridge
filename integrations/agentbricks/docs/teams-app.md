# Compare solo and team mode in an app

In a fresh generated app, a startup switch selects the original agent or a
[Team](teams.md) of researchers. In team mode, each HTTP request runs the framework's
agent loop with fresh member sessions and returns only the main answer.

## Prepare a local app

Run these commands in `integrations/agentbricks` with a configured workspace profile.
Choose `langgraph` or `openai` and `agentbricks` (managed chat UI) or `custom`
(FastAPI). Use a new directory for each combination. The generated app requires
Python 3.11 or newer. Model calls use your workspace and can incur charges.

```sh
sdk="$PWD"
uv sync --no-dev
export PATH="$sdk/.venv/bin:$PATH"
framework=langgraph
server=agentbricks
app="/tmp/$framework-$server"
agentbricks init "$app" --name "demo-$framework" --framework "$framework" --server "$server"
cp examples/teams.py examples/teams_app.py "$app/agent/"
cd "$app"
```

For development against this checkout, append this source override to the new
app's `pyproject.toml` in the same shell. Use a compatible released SDK for
deployment. Leave the generated `agent.toml` and the solo agent code intact.

```sh
cat >> pyproject.toml <<TOML
[tool.uv.sources]
databricks-agentbricks = { path = "$sdk", editable = true }
databricks-ai-bridge = { path = "$sdk/../..", editable = true }
TOML
uv sync
uv run python -c 'from databricks_agentkit.teams import Team; print(Team)'
```

Apply **one** of the four edits to `runtime/main.py`. Keep imports in the enabled branch
and select the mode at startup so requests cannot change agents or tool grants.

## Managed chat UI

Keep `configure()`, `app = DurableAgentServer()` and `install_ui(app)`. Replace
only the two lines `app.invoke(invoke)` and `app.recover(recover)`.

### Managed LangGraph

```python
if os.getenv("TEAM_ENABLED") == "1":
    from agent.agent import MODEL, _RoutedChatDatabricks, _app_workspace_client
    from agent.teams_app import managed
    from databricks_agentkit.teams.langgraph import create_runner

    def runner_for(model):
        chat = _RoutedChatDatabricks(
            endpoint=model, workspace_client=_app_workspace_client(), use_ai_gateway=True
        )
        return create_runner(model=chat)

    app.invoke(managed(runner_for, MODEL))
else:
    app.invoke(invoke)
    app.recover(recover)
```

### Managed OpenAI Agents SDK

```python
if os.getenv("TEAM_ENABLED") == "1":
    from agent.agent import MODEL
    from agent.teams_app import managed, openai_runner

    app.invoke(managed(openai_runner(gateway=True), MODEL))
else:
    app.invoke(invoke)
    app.recover(recover)
```

The UI picker selects the gateway model. For one text message, `managed` passes the
invocation to `Team.run` and emits one final assistant message via `context.emit`.
The UI session ID groups traces. Member histories stay separate from solo chat across
prompts, and the solo tools panel does not control team tools.

## Custom FastAPI

Insert the block immediately **after** `load_dotenv(...)`. Keep the `/invocations` route
and original `invoke` import. Team mode replaces only the route's callable.

### Custom LangGraph

```python
if os.getenv("TEAM_ENABLED") == "1":
    from agent.agent import _model
    from agent.teams_app import answer
    from databricks_agentkit.teams.langgraph import create_runner

    assistant = create_runner(model=_model())

    async def invoke(messages):
        return await answer(messages, assistant)
```

### Custom OpenAI Agents SDK

```python
if os.getenv("TEAM_ENABLED") == "1":
    from agent.agent import MODEL
    from agent.teams_app import answer, openai_runner

    assistant = openai_runner(gateway=False)(MODEL)

    async def invoke(messages):
        return await answer(messages, assistant)
```

Both custom examples use the generated serving endpoint. The OpenAI helper builds
an explicit SDK model even when the installed adapter returns only a model name.

## Run the comparison

From the app directory, use the SDK CLI on your PATH and a profile with model access.
Try the prompts in solo mode, then restart in team mode. Use a fresh browser session per trial.

```sh
TEAM_ENABLED=0 agentbricks dev
# Stop the first server, then run
TEAM_ENABLED=1 TEAM_BACKEND=memory agentbricks dev
```

From the SDK checkout, use the same settings with
`uv run --project "$sdk" agentbricks dev --source "$app"`. You can set the switch in
the generated `.env`. Process environment variables take precedence. Restart after changes.

- **Managed** — open [the chat app](http://localhost:8000/) and send the text.
  The browser posts to `/api/invocations`. Choose an available tool-capable model.
- **Custom** — open [FastAPI Docs](http://localhost:8000/docs), expand
  `POST /invocations`, choose **Try it out**, paste the JSON and click **Execute**.
  To change the prompt, edit `content`.

```json
{"input":[{"role":"user","content":"Compare rail and bus for a 30 km commute. Ask one researcher per option. Wait for both, then give one benefit and risk for each."}]}
```

1. Send `Reply with just hello. Answer directly without delegating.` Expect one
   answer and no launches.
2. Send the comparison above. Expect one combined answer from two researchers.
3. Ask `Ask a researcher about rail. After its first result, use team_send to ask
   the same researcher about cost. Wait for its follow-up and summarize.`
   This asks the model to exercise the mailbox within a single request.

### Verify delegation

The model chooses its calls. Wording alone cannot prove delegation. Managed MLflow
tracing requires both a destination (`MLFLOW_TRACKING_URI` or `MLFLOW_TRACING_DESTINATION`)
and an experiment (`MLFLOW_EXPERIMENT_ID` or `MLFLOW_EXPERIMENT_NAME`) at startup.
Custom FastAPI neither configures tracing nor starts a root span.

- **With tool traces**, match two distinct member IDs from `team_spawn` to completed
  `team_wait` results for the comparison. After the first researcher's initial result,
  verify that `team_send` targets that researcher and returns a receipt. This proves
  acceptance only. Check `team_wait` for a completed `turn_finished` event with the
  same `agent.id` and a new `turn_id`.
- **Without traces**, enable INFO for `agent.teams_app` on the server. Group
  `Team run=… member=… persona=…` lines by run ID. Expect only `main` for the direct
  reply and `main` plus two distinct `researcher` IDs for the comparison. Each member
  logs initialization once. Logs cannot confirm delivery, completion or another turn.
  Leave the follow-up unverified without the tool events above.

### Require a completed follow-up

When completion matters, use a deterministic controller in the main runner. Neither a
receipt nor progress queued before a follow-up proves completion. Wait for `type="turn_finished"`,
`status="completed"`, the expected `agent.id` and a new top-level `turn_id`. The nested
`agent.turn_id` always identifies the initial assignment. Handle timeouts, delivery
failures and failed or cancelled turns before publishing an answer.

Pending messages can share a turn. For one result per assignment, send one follow-up
to an idle member and wait for its new outcome before sending another. For concurrent
requests, require explicit replies. Match each `sender.id` and `in_reply_to` to the
intended member and receipt ID, then check turn completion separately.

### Check request boundaries

Each chat UI request sends one new user message and starts a fresh team with new member
sessions, even in the same chat. Verify that a batch of two user messages fails before any model call.

| Mode | Expected response to the invalid batch |
| --- | --- |
| Managed synchronous | HTTP 400 with `INVALID_INPUT` |
| Managed streaming | HTTP 200, then a terminal `run.failed` event with `INVALID_INPUT` |
| Managed background | HTTP 202, then `GET` the returned `status_url` until `status` is `failed` with `INVALID_INPUT` |
| Custom FastAPI | HTTP 422 |

Approval resumes are unsupported in team mode. Switch back to solo mode to use
the original tools, approvals, conversation history and recovery hooks.

## Choose storage explicitly

The defaults are private in-process sessions, no memory tools and in-memory
mailboxes. The application selects the following settings at startup. Do not
take them from message content, the actor field or request credentials.

| Setting | What changes |
| --- | --- |
| `TEAM_SESSION_STORE` | Use an accessible Session Store name for framework history. Every member receives a new session ID. |
| `TEAM_MEMORY_STORE` | Enable memory tools for an explicit Memory Store ID. Each member's ID scopes its memory. |
| `TEAM_BACKEND=lakebase` | Set `TEAM_SCHEMA` and `TEAM_ENDPOINT` to use an existing application schema and autoscaling endpoint for mailboxes. |

For example, with an existing [Lakebase mailbox setup](teams.md#select-a-communication-backend),
use a fresh dedicated schema and run the follow-up prompt with these settings. The example initializes the table
and disposes the engine after each request. For a local disposable PostgreSQL
test, use `TEAM_TEST_POSTGRES=1` and `AGENTKIT_TEST_POSTGRES_URL` instead of
`TEAM_ENDPOINT`. Keep connection details out of source control.

```sh
TEAM_ENABLED=1 TEAM_BACKEND=lakebase TEAM_SCHEMA=my_team \
TEAM_ENDPOINT=projects/PROJECT/branches/BRANCH/endpoints/ENDPOINT agentbricks dev
```

The demo trusts in-process agents. String personas reuse the model without main tool
grants. Review tools before adding them to a `Persona`. Never give children the parent
transcript, credentials or approvals. Protect traces and stores as private data.

## Recover safely

Team mode omits the managed recovery hook and rejects recovery. The default solo mode
keeps the original handler. Never switch modes with pending work or approvals.

For a recoverable workflow, the parent must keep a stable launch ID and persona
revision for each assignment. Validate the saved input and current grants before
continuing. Persist the session, attempt and turn before dispatch. Commit a result
only if its attempt and turn are still current. On recovery, use the committed
report. If an external write might have happened, reconcile it using its
idempotency key before any explicit safe retry. A child transcript or retained
mailbox alone cannot authorize replay.
