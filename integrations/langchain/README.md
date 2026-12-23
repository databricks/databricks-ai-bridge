# 🦜🔗 Databricks LangChain Integration

The `databricks-langchain` package provides seamless integration of Databricks AI features into LangChain applications. This repository is now the central hub for all Databricks-related LangChain components, consolidating previous packages such as `langchain-databricks` and `langchain-community`.

## Installation

### From PyPI
```sh
pip install databricks-langchain
```

### From Source
```sh
pip install git+https://git@github.com/databricks/databricks-ai-bridge.git#subdirectory=integrations/langchain
```

## Key Features

- **LLMs Integration:** Use Databricks-hosted large language models (LLMs) like Llama and Mixtral through `ChatDatabricks`.
- **Vector Search:** Store and query vector representations using `DatabricksVectorSearch`.
- **Embeddings:** Generate embeddings with `DatabricksEmbeddings`.
- **Genie:** Use [Genie](https://www.databricks.com/product/ai-bi/genie) in Langchain.
- **Deep Agents Sandbox:** Run [Deep Agents](https://github.com/langchain-ai/deepagents) shell and filesystem tools inside a Databricks sandbox with `DatabricksSandbox` (install `databricks-langchain[deepagents]`).
- **Sandbox Tool:** Run shell commands in a Databricks sandbox from any LangChain or LangGraph agent with `DatabricksSandboxTool` (install `databricks-langchain[sandbox]`).
- **Sandbox Session:** Provision, wait for, and auto-delete a sandbox for that tool with the `DatabricksSandboxSession` context manager, keeping sandbox lifecycle in your application rather than the model.

## Getting Started

### Use LLMs on Databricks
```python
from databricks_langchain import ChatDatabricks

llm = ChatDatabricks(endpoint="databricks-meta-llama-3-1-70b-instruct")
```

### Use a Genie Space as an Agent (Preview)
> **Note:** Requires Genie API Private Preview. Contact your Databricks account team for enablement.

```python
from databricks_langchain.genie import GenieAgent

genie_agent = GenieAgent(
    "space-id", "Genie",
    description="This Genie space has access to sales data in Europe"
)
```

---

## Contribution Guide
We welcome contributions! Please see our [contribution guidelines](https://github.com/databricks/databricks-ai-bridge/tree/main/integrations/langchain) for details.

## License
This project is licensed under the [MIT License](LICENSE).

Thank you for using Databricks LangChain!

# PostgreSQL checkpointing and memory

Install `databricks-langchain[memory]` to use `CheckpointSaver`,
`AsyncCheckpointSaver`, `DatabricksStore`, and `AsyncDatabricksStore`
with Lakebase. Call `setup()` before the first operation. The asynchronous
classes support async context managers, and the synchronous checkpoint saver
supports a context manager. Call `close()` on a synchronous store when finished.

These classes use asyncpg and implement LangGraph's base checkpoint and store
interfaces. Existing LangGraph PostgreSQL checkpoint and store tables are used
directly. They no longer inherit LangGraph's psycopg-specific PostgreSQL
classes or expose their underlying pools. The common `min_size`, `max_size`,
and `timeout` pool options map to SQLAlchemy pool settings. `max_lifetime`
limits connection age, capped at the 14-minute OAuth recycle interval, and
`max_idle` expires idle connections when they are next checked out. Setting
`min_size=0` closes each connection when returned while retaining the `max_size`
concurrency limit. Driver-specific
callbacks such as `configure` are unsupported and raise an error. Semantic search
requires the PostgreSQL vector extension.
For TTL-enabled stores, call `sweep_ttl()` periodically to remove expired
items, and use `ttl={"omit_expired": True}` to hide expired items before a
sweep. The async store's `sweep_ttl()` must be awaited.

