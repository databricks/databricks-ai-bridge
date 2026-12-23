# Claude Agent SDK on Agent Bricks

Use an isolated Linux runtime with Python 3.11+ and a Databricks workspace that
supports [Anthropic Messages](https://docs.databricks.com/aws/en/machine-learning/model-serving/query-anthropic-messages).
The app uses the signed-in user's access to `system.ai.claude-sonnet-4-6`.
Choose another supported `system.ai.claude-*` service in `agent/agent.py` if needed.
No Anthropic account, CLI installation or API key is required. System-wide Claude
configuration can inject hooks or change destinations, so the launcher refuses
environments with managed Claude settings.

```sh
agentbricks doctor .
uv run pytest
agentbricks dev
```

Use a local Databricks profile for single-user development. For example, copy
`.env.example` to `.env` and edit the profile. Open the local URL to chat when the UI
is installed. Use `agentbricks deploy` to provision the declared Session Store and
deploy on Databricks Apps. Approve the requested user authorization scopes.
Keep access behind the trusted Apps ingress.

## Optional functions

Only bind functions safe to call automatically with the caller's privileges.
For example, given a read-only lookup function:

```sh
agentbricks tools add uc-function main.tools.lookup --auth user
```

Redeploy after changes. The user needs permission to execute that function.
The host checks that each endpoint advertises exactly the configured function.
It exposes the binding ID to Claude through an in-process MCP server. No tools
are enabled by default. See [the invocation contract](AGENTKIT_CONTRACT.md)
for limits, unsupported features and state handling.
