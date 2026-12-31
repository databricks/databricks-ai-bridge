# Developing the Claude agent

Read [README.md](README.md), [AGENTKIT_CONTRACT.md](AGENTKIT_CONTRACT.md) and
[the workflow skill](.agents/skills/agent-bricks-workflow/SKILL.md).
Edit the model and instructions in `agent/agent.py`. Keep the invocation boundary
in `runtime/adapter.py` and preserve request-user isolation. Run `uv run pytest`
and `agentbricks doctor .` after changes.
