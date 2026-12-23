# Compare solo and team mode in an app

Start with a fresh generated app. One startup switch selects either the original
agent or a [Team](teams.md) that can ask several researchers to compare options.
The example uses the actual framework agent loop and one incoming HTTP request.
Each request starts fresh. Only the main answer goes back to the client.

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

Choose **one** of the four edits below. Each goes in the app's `runtime/main.py`.
The imports stay inside the enabled branch. Selecting the mode at startup keeps
the request body from granting access to a different agent or set of tools.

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

The UI picker chooses the gateway model. `managed` reads a single text message,
passes the invocation to `Team.run` and emits one final assistant message through
`context.emit`. The UI's session ID groups traces. The demo keeps per-member
history separate from the solo chat transcript, including across prompts. Its
tool list is independent of the UI's solo tools panel.

## Custom FastAPI

Insert the selected block immediately **after** `load_dotenv(...)`. Keep the
existing `/invocations` route and the original import of `invoke`. The enabled
branch replaces only the callable used by that route.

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

In the app directory, choose a profile with access to the selected model. With
the SDK's CLI on your PATH, start in solo mode, try the prompts below, stop the
server and restart in team mode. Use a fresh browser session for each trial.

```sh
TEAM_ENABLED=0 agentbricks dev --prepare-environment
# Stop the first server, then run
TEAM_ENABLED=1 TEAM_BACKEND=memory agentbricks dev
```

If running the CLI through uv from the SDK checkout, use
`uv run --project "$sdk" agentbricks dev --source "$app"` with the same settings.
The generated `.env` can also hold the switch. Process environment values take
precedence. Restart after changing configuration.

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

The model chooses its calls. The final wording alone cannot prove delegation.
The managed example enables MLflow tracing when it has both a destination
(`MLFLOW_TRACKING_URI` or `MLFLOW_TRACING_DESTINATION`) and an experiment
(`MLFLOW_EXPERIMENT_ID` or `MLFLOW_EXPERIMENT_NAME`) at startup. The custom
FastAPI example does not configure tracing or start a root span.

- **With tool traces**, look for two `team_spawn` results with distinct member
  IDs in the comparison. Match each to a completed `team_wait` result. For the
  follow-up, check that `team_send` targets the first researcher after its
  initial result and returns a receipt. Then find a completed `turn_finished`
  event from `team_wait` with the same `agent.id` and a new `turn_id`. A receipt
  alone shows acceptance.
- **Without traces**, enable INFO for the `agent.teams_app` logger in the
  server's logging configuration. Group `Team run=… member=… persona=…` lines
  by run ID. Expect only `main` for the direct reply, and `main` plus two
  distinct `researcher` member IDs for the comparison. The logger records
  initialization once per member. It cannot confirm completion, message delivery
  or another turn on that member. Leave the follow-up unverified unless you can
  inspect tool events as described above.

### Require a completed follow-up

When a task must finish, use a deterministic controller in the main runner.
A queued progress message can arrive after you send a follow-up. Neither that
message nor the send receipt proves completion. Wait for an event with
`type="turn_finished"`, `status="completed"`, the expected `agent.id` and a new
top-level `turn_id`. The nested `agent.turn_id` always identifies the initial
assignment. Handle timeouts, delivery failures and failed or cancelled turns
explicitly before publishing an answer.

For one result per assignment, send one follow-up at a time to an idle member
and wait for its new outcome before sending the next. Multiple pending messages
can share a turn. If several requests must be in flight, require explicit replies
and match each `sender.id` and `in_reply_to` to the intended member and the
corresponding receipt ID. Check turn completion separately.

### Check request boundaries

The generated chat UI sends one new user message on each request. Another prompt
in the same chat starts a new team with fresh member sessions. A batch of two
user messages fails before any model call. Check the result for the selected mode.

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

The demo uses trusted in-process agents. String personas reuse the model with
no main tool grants. Review any tools before adding them explicitly to a
`Persona`. Never pass the parent transcript, credentials or approvals as child
input. Protect traces and stores as private data.

## Recover safely

Team mode deliberately omits the managed recovery hook and rejects recovery
attempts. Do not switch modes while work or approvals are outstanding. The
default solo mode retains the original recovery handler.

For a recoverable workflow, the parent must keep a stable launch ID and persona
revision for each assignment. Validate the saved input and current grants before
continuing. Persist the session, attempt and turn before dispatch. Commit a result
only if its attempt and turn are still current. On recovery, use the committed
report. If an external write might have happened, reconcile it using its
idempotency key before any explicit safe retry. A child transcript or retained
mailbox alone cannot authorize replay.
