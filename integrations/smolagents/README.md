# Databricks smolagents Integration

The `databricks-smolagents` package connects [Hugging Face smolagents](https://github.com/huggingface/smolagents)
to Databricks:
- model services on Databricks Unity Gateway;
- Databricks Sandbox, to run the code a `CodeAgent` writes;
- Databricks unified authentication for both.

## Installation

### From PyPI
```sh
pip install "databricks-smolagents[sandbox,mcp]"   # [sandbox]: code executor, [mcp]: Genie One tools
```

### From Source
```sh
pip install "git+https://git@github.com/databricks/databricks-ai-bridge.git#subdirectory=integrations/smolagents"
```

## Key Features

- **Unity Gateway models:** `DatabricksModel` runs any model service (`system.ai.*` or
  `<catalog>.<schema>.<service>`) as a smolagents model, through the gateway's OpenAI-compatible API.
- **Databricks Sandbox executor:** `DatabricksSandboxExecutor` runs `CodeAgent` code in a serverless microVM, with
  variables, imports and tools kept across steps.
- **Genie One data tools:** `GenieOneToolkit` lets agents ask Databricks Genie One natural-language questions over
  the Unity Catalog data they can access, on the host or inside the sandbox.
- **Standard Databricks auth:** every class takes a `WorkspaceClient`, so any Databricks SDK auth method works and
  tokens refresh automatically. No host credential is sent into the sandbox.

## Getting Started

```python
from databricks.sdk import WorkspaceClient
from smolagents import CodeAgent
from databricks_smolagents import DatabricksModel, DatabricksSandboxExecutor

w = WorkspaceClient(profile="my-profile")  # see "Authentication" below

with CodeAgent(
    tools=[],
    model=DatabricksModel("system.ai.claude-sonnet-5", workspace_client=w),
    executor=DatabricksSandboxExecutor(workspace_client=w, additional_imports=["pandas"]),
    additional_authorized_imports=["pandas"],
) as agent:  # leaving the block deletes the sandbox
    agent.run("Build a DataFrame of three numbers and return their sum.")
```

For a complete Databricks notebook (Genie One questions, analysis in the sandbox, MLflow traces), see
[`examples/smolagents_on_databricks.py`](https://github.com/databricks/databricks-ai-bridge/blob/main/integrations/smolagents/examples/smolagents_on_databricks.py).

The model and the executor are independent:
- `DatabricksModel` also works with smolagents' local executor;
- `DatabricksSandboxExecutor` works with any smolagents model.

### Authentication

`DatabricksModel`, `DatabricksSandboxExecutor` and `GenieOneToolkit` all take `workspace_client=` (a
`databricks.sdk.WorkspaceClient`). Without one they use `WorkspaceClient()`, the SDK's unified auth.

| Method | Use it for | How |
|---|---|---|
| Notebook, Job, Databricks App | Running on Databricks | `WorkspaceClient()` (the runtime's identity) |
| OAuth U2M, CLI profile | Local development | `databricks auth login --profile p`, then `WorkspaceClient(profile="p")` |
| OAuth M2M | Backends and services | `WorkspaceClient(host=..., client_id=..., client_secret=...)` |
| OAuth U2M, browser | Interactive use without the CLI | `WorkspaceClient(host=..., auth_type="external-browser")` |
| OAuth U2M, custom OAuth app | Sign-in through your own OAuth app | `DatabricksAuth(host=..., client_id=..., client_secret=..., redirect_url="http://localhost:8080/callback").workspace_client()` |
| Token pass-through | A Databricks App acting as the signed-in user | `WorkspaceClient(host=..., token=..., auth_type="pat")` (not refreshed) |

`DatabricksAuth` is an optional helper that returns a `WorkspaceClient`. Use it when you need what it adds:
- `redirect_url=`: the SDK's own browser flow always listens on `http://localhost:8020`. This runs the same PKCE flow
  on the port registered on your OAuth app, or on any free port.
- a browser login that ignores a service principal's `DATABRICKS_CLIENT_ID` in the environment.

### Identity and permissions

The sandbox belongs to whoever creates it. Code in the sandbox reaches Databricks with the sandbox's built-in
credential for that identity:
- with OAuth M2M, that is the service principal;
- with U2M or token pass-through, it is the user.

Grant that identity:
- `CAN QUERY` on the model services;
- access to Databricks Sandbox;
- Unity Catalog privileges on the data its tools read.

### Reading Databricks data with Genie One

`GenieOneToolkit` connects agents to Genie One, the Databricks managed MCP service that answers natural-language
questions over the Unity Catalog data the caller can access. It gives the model two tools:

- `genie_ask_and_wait(question, conversation_id=None)`: asks Genie and waits for the answer. It returns the
  status, the answer (markdown), a deep link to the conversation in Databricks, and the SQL Genie ran (`query_items`).
  Pass `conversation_id` for a follow-up question.
- `genie_get_query_result(conversation_id, response_id, item_id)`: the columns and rows of one of those queries
  (capped by `max_rows`).

```python
from databricks.sdk import WorkspaceClient
from smolagents import ToolCallingAgent
from databricks_smolagents import DatabricksModel, GenieOneToolkit

w = WorkspaceClient(profile="my-profile")
agent = ToolCallingAgent(
    tools=GenieOneToolkit(workspace_client=w).get_tools(),
    model=DatabricksModel("system.ai.claude-sonnet-5", workspace_client=w),
)
agent.run("Which region had the biggest revenue drop last quarter?")
```

The same tools work in both setups:

| Setup | Where Genie is called from | Identity |
|---|---|---|
| `ToolCallingAgent`, or `CodeAgent` with the local executor | Your process | The toolkit's `workspace_client` |
| `CodeAgent` with `DatabricksSandboxExecutor` | Inside the sandbox | The sandbox's built-in credential (the identity that created it) |

The host credential is never shipped into the sandbox. The sandbox image already includes the MCP client.

Options: `GenieOneToolkit(workspace_client=..., timeout_s=300, poll_interval_s=3, call_timeout_s=120, max_rows=100,
max_answer_chars=8000)`. `timeout_s` bounds a whole `genie_ask_and_wait` call. Inside the sandbox, Genie calls in one
code action share that action's `execution_timeout` (default 120 s) and stop 15 s before it ends, returning a
`timed_out` status. Raise `execution_timeout` for questions that take Genie longer, or that ask several in one step.

Requirements:
- Genie One enabled in the workspace;
- `EXECUTE` on the `system.ai.genie_one_mcp` service, plus access to the data;
- a Databricks App acting as the signed-in user also needs the `genie`, `ai-gateway`, `sql` and catalog read scopes.

For anything Genie doesn't cover (bulk extracts, files in Volumes), write your own tool, or let sandbox code use the
Databricks SDK directly. Both are described next.

### Tools that call Databricks from the sandbox

smolagents ships tools into the sandbox as source code and keeps only their *class* attributes. Put configuration
such as a warehouse ID on the class, and create clients in `forward()`:

```python
from smolagents import Tool


class WarehouseSQLTool(Tool):
    name = "run_sql"
    description = "Run a read-only SQL query on Databricks."
    inputs = {"query": {"type": "string", "description": "A SQL SELECT statement"}}
    output_type = "array"
    warehouse_id = "<warehouse-id>"

    def forward(self, query: str):
        from databricks.sdk import WorkspaceClient

        w = WorkspaceClient()  # the sandbox's built-in credential
        result = w.statement_execution.execute_statement(
            statement=query, warehouse_id=self.warehouse_id, wait_timeout="50s"
        )
        return result.result.data_array if result.result else []
```

### Model behaviour

Some model services refuse parameters that smolagents sends:
- `stop` sequences (GPT);
- function tools while reasoning is on (GPT on Chat Completions).

`DatabricksModel` learns this from the first refusal, remembers it per model, and retries. To keep reasoning on
while GPT calls tools, use the Responses API instead:

```python
DatabricksModel("system.ai.gpt-6-sol", workspace_client=w, api="responses", reasoning={"effort": "medium"})
```

Multi-turn tool use works on every family: smolagents replays earlier tool calls as text, so nothing from a previous
turn's reasoning needs to be sent back. `DatabricksModel` also joins content parts (Claude reasoning, Gemini thought
signatures) into text and ignores partial token usage in streams.

### Sandbox lifecycle

- **Cleanup:** `cleanup()`, or leaving `with CodeAgent(...)`, deletes the sandbox. `keep_sandbox=True` keeps it.
- **Leaked sandboxes:** a sandbox left behind by a process that exited stops by itself after
  `inactivity_timeout`. `cleanup_sandboxes(workspace_client)` then deletes it: it only touches sandboxes tagged
  `created_by=smolagents` that are stopped and haven't changed for `older_than_s` seconds (default 3600). Running
  sandboxes are kept. An idle executor's sandbox also stops, and may be deleted; that executor then creates a new
  sandbox on its next action and tells the model that earlier variables and files are lost. `older_than_s=0`
  deletes every tagged sandbox, running or not, so don't use it where other agents share the same identity.
- **Recovery:** if the agent's code kills the Python process, runs past `execution_timeout`, or the platform stops
  an idle sandbox, the executor restarts it, restores the tools, and tells the agent its own variables are gone.
- **Errors that stop the run:** when the sandbox can't be reached or restarted, the executor raises
  `ExecutorUnavailableError` instead of returning a step error. It derives from `BaseException`, so catch it
  explicitly around `agent.run()`.
- **Output size:** printed output per code action is capped at `max_output_chars` (default 50,000, the same as
  smolagents' local executor).

Databricks Sandbox is in Beta.

## Tracing with MLflow

The package doesn't create experiments or turn tracing on. Opt in from your application:

```python
import mlflow

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment("/Users/<you>/smolagents-traces")
mlflow.smolagents.autolog()
```

Each `agent.run()` is then a trace in that experiment, containing:
- the agent run;
- a `CHAT_MODEL` span for every `DatabricksModel` call (model, token counts, tool calls requested);
- host-side tool calls;
- each Genie One MCP request;
- with `DatabricksSandboxExecutor`, a span per code action (the code and its output).

Code inside the sandbox, including tools it calls there, appears only as that code action's span.

With a streamed run (`agent.run(task, stream=True)`, as `GradioUI` uses), autolog closes the agent span as soon as
`run()` returns its generator. To keep a chat turn in one trace, open a span around the iteration yourself:

```python
def traced_run(agent, task):
    with mlflow.start_span(name="agent.run", span_type="AGENT"):
        yield from agent.run(task, stream=True)
```

## Development

```sh
cd integrations/smolagents
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run --group tests --all-extras pytest tests/unit_tests

# Live tests against a workspace (SDK unified-auth environment, e.g. DATABRICKS_HOST + DATABRICKS_CLIENT_ID/SECRET)
RUN_SMOLAGENTS_INTEGRATION_TESTS=1 uv run --group tests --all-extras pytest tests/integration_tests
```

## Contribution Guide
We welcome contributions! Please see our [contribution guidelines](https://github.com/databricks/databricks-ai-bridge/blob/main/CONTRIBUTING.md) for details.

## License
This project is licensed under the Apache License 2.0. See
[LICENSE.txt](https://github.com/databricks/databricks-ai-bridge/blob/main/LICENSE.txt).
