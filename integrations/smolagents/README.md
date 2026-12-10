# Databricks smolagents Integration

The `databricks-smolagents` package connects [Hugging Face smolagents](https://github.com/huggingface/smolagents)
to model services on Databricks Unity Gateway, with Databricks unified authentication.

## Installation

### From PyPI
```sh
pip install databricks-smolagents
```

### From Source
```sh
pip install "git+https://git@github.com/databricks/databricks-ai-bridge.git#subdirectory=integrations/smolagents"
```

## Key Features

- **Unity Gateway models:** `DatabricksModel` runs any model service (`system.ai.*` or
  `<catalog>.<schema>.<service>`) as a smolagents model, through the gateway's OpenAI-compatible API.
- **Standard Databricks auth:** `DatabricksModel` takes a `WorkspaceClient`, so any Databricks SDK auth method
  works and tokens refresh automatically.

## Getting Started

```python
from databricks.sdk import WorkspaceClient
from smolagents import CodeAgent
from databricks_smolagents import DatabricksModel

w = WorkspaceClient(profile="my-profile")  # see "Authentication" below

agent = CodeAgent(tools=[], model=DatabricksModel("system.ai.claude-sonnet-5", workspace_client=w))
agent.run("What is the 20th Fibonacci number?")
```

### Authentication

`DatabricksModel` takes `workspace_client=` (a `databricks.sdk.WorkspaceClient`). Without one it uses `WorkspaceClient()`, the SDK's unified auth.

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

## Development

```sh
cd integrations/smolagents
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run --group tests pytest tests/unit_tests

## Contribution Guide
We welcome contributions! Please see our [contribution guidelines](https://github.com/databricks/databricks-ai-bridge/blob/main/CONTRIBUTING.md) for details.

## License
This project is licensed under the Apache License 2.0. See
[LICENSE.txt](https://github.com/databricks/databricks-ai-bridge/blob/main/LICENSE.txt).
