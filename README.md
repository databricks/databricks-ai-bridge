# Databricks AI Bridge library

The Databricks AI Bridge library provides a shared layer of APIs to interact with Databricks AI features, such as [Databricks AI/BI Genie ](https://www.databricks.com/product/ai-bi/genie) and [Vector Search](https://docs.databricks.com/en/generative-ai/vector-search.html). Use these packages to help [author agents with Agent Framework](https://docs.databricks.com/aws/en/generative-ai/agent-framework/author-agent#requirements) on Databricks.

## Integration Packages

If you are using LangChain/LangGraph or the OpenAI SDK, we provide these integration packages for seamless integration of Databricks AI features.

- [`databricks-langchain`](./integrations/langchain/README.md) - For LangChain/LangGraph users
- [`databricks-openai`](./integrations/openai/README.md) - For OpenAI SDK users

## Installation

If you're using LangChain/LangGraph or OpenAI:

```sh
pip install databricks-langchain
pip install databricks-openai
```

For frameworks without dedicated integration packages:

```sh
pip install databricks-ai-bridge
```

### Lakebase PostgreSQL

Install `databricks-ai-bridge[memory]` for Lakebase pools and
`databricks-ai-bridge[agent-server]` for the long-running agent server. Both use
SQLAlchemy and asyncpg with automatically refreshed Databricks credentials.
`LakebaseClient.execute` continues to accept positional `%s` and named
`%(name)s` parameters.

The pool connection interfaces now expose SQLAlchemy operations. An async pool's
`connection()` yields an `AsyncConnection`; a sync pool yields a synchronous
facade supporting `execute` with SQLAlchemy statements and `exec_driver_sql`.
Both pool interfaces use autocommit. Psycopg-specific cursors, concrete pool
objects and `configure` callbacks are no longer available. Use the async engine
directly for explicit transactions. The default `AsyncLakebaseSQLAlchemy`
driver is asyncpg; selecting the old psycopg driver raises an error.
Pool options `min_size`, `max_size`, `timeout`, `max_idle`, and `max_lifetime`
remain supported. Connections open lazily; `min_size=0` closes each connection
on return. Idle connections expire on the next checkout, and lifetime is capped
at 14 minutes. Closing a synchronous pool rejects new connections and lets
borrowed connections finish before disposing the pool.

### Install from source

With https:

```sh
# For LangChain/LangGraph users (recommended):
pip install git+https://git@github.com/databricks/databricks-ai-bridge.git#subdirectory=integrations/langchain
# For OpenAI users (recommended):
pip install git+https://git@github.com/databricks/databricks-ai-bridge.git#subdirectory=integrations/openai
# Generic installation (only if needed):
pip install git+https://git@github.com/databricks/databricks-ai-bridge.git
```
