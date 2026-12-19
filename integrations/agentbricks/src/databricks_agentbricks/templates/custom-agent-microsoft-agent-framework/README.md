# Custom Microsoft Agent Framework server

This template shows how to serve a Microsoft Agent Framework (`agent_framework`) agent with an
ordinary FastAPI application. It does not use the managed `DurableAgentServer` HTTP server or durable
runtime.

This template does not load managed tool bindings from `agent.toml`, so `agentbricks tools add` is not
supported. Wire framework-native Python tools and MCP tools directly in `agent/agent.py`.

```bash
agentbricks dev
```

Call its single foreground endpoint:

```bash
curl -sS http://localhost:8000/invocations \
  -H 'Content-Type: application/json' \
  -d '{"input":[{"role":"user","content":"Hello"}]}'
```

Edit `runtime/main.py` to define your own HTTP contract. Edit `agent/agent.py` to change the model
or agent behavior; `chat_client` points Agent Framework's OpenAI chat-completions client at the
workspace AI Gateway with your Databricks auth. Deploy with
`agentbricks --profile <profile> deploy custom-maf`.
