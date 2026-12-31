# Chat with Pi on Databricks Apps

This project uses Python's `DurableAgentServer` and runs Pi in RPC mode for each turn. The chat UI
is served at `/` unless you chose `--disable-chat-app`. See [the invocation contract](AGENTKIT_CONTRACT.md).

## Run

Use Linux x64, Python 3.11+, uv and npm. Choose a Databricks profile with access to the
AI Gateway model in `runtime/main.py` (default `system.ai.claude-sonnet-5-5`). Select another
chat-completions model service there if necessary. A deployed model service binding takes
precedence. Callers need permission to query the selected model and use any bound functions.

```sh
npm ci --ignore-scripts
agentbricks doctor .
agentbricks dev
```

Open http://localhost:8000. Local development uses your configured profile as one developer.
Keep this local server private. Start a new chat to use a different session.

## Deploy

Run `agentbricks deploy` from the project directory. Keep `package.json` and `package-lock.json`
at the root so the Databricks Apps build can install Pi 1.10.0 and Node 24.22.1 alongside the
Python project. The runtime reads those exact packages from `node_modules` and never installs them.
Use an Apps environment supporting both build steps. Verify the install in deployment logs.
The app needs request-user authorization with the `ai-gateway` scope. Keep the app behind trusted
Apps ingress. Each person must authorize the app before chatting.

## Bind a function

```sh
agentbricks tools add uc-function catalog.schema.lookup --auth user
```

Use a trusted, read-only, idempotent function that returns text. Redeploy and authorize the
`mcp.functions` scope. Ask Pi to call `managed_lookup`. The name is `managed_` followed by the
tool ID. IDs start with a letter and use at most 56 ASCII letters, digits, underscores or hyphens.
UC names must fit the 64-character MCP limit after replacing dots with double underscores.
Only individually named UC functions with explicit user auth are supported. Adding a
function permits automatic execution without approval. Avoid tools with side effects.

No native shell, filesystem, code execution, MCP discovery, arbitrary extensions, sandbox, Genie,
approval, crash replay, long-term memory or automatic tracing is enabled. Processes run under the
app identity at the OS level. This isolation does not provide an OS sandbox for untrusted software.
