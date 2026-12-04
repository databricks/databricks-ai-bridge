# CHANGELOG

## databricks-smolagents 0.1.0 (unreleased)

### New Features
- databricks-smolagents: new integration for Hugging Face smolagents.
  - `DatabricksModel` for Unity Gateway model services, including an opt-in Responses API mode (`api="responses"`) for GPT with reasoning and tools.
  - `DatabricksSandboxExecutor` to run `CodeAgent` code in Databricks Sandbox (`sandbox` extra), with an output cap and `ExecutorUnavailableError` for infrastructure failures.
  - Every class takes a `WorkspaceClient`; the optional `DatabricksAuth` helper adds a browser login on a custom redirect URL.
  - `GenieOneToolkit` for Genie One data questions (`mcp` extra), on the host or inside the sandbox.
  - MLflow traces include model calls, Genie One MCP requests and sandbox code actions when tracing is on.

## databricks-anthropic 0.1.0 (unreleased)

### New Features
- databricks-anthropic: new package that runs Claude Managed Agents self-hosted sessions in Databricks Sandbox. Each session's tools run in their own sandbox with a Databricks identity, served by a Databricks App dispatcher (service mode, or user mode with on-behalf-of sign-in) or by the `databricks-anthropic` CLI on a laptop or VM; Genie One tools run inside the sandbox; optional per-identity Databricks managed memory (`run --memory`) (#844)

## databricks-langchain 0.23.0 databricks-openai 0.19.0 (2026-11-18)

### New Features
- databricks-langchain, databricks-openai: sandbox clients now add a `databricks-langchain/<version>` / `databricks-openai/<version>` User-Agent token so sandbox usage can be attributed to each integration (#845)

### Bug Fixes
- databricks-langchain, databricks-openai: keep Claude 5.x reasoning out of agent replies (#800)
- databricks-langchain, databricks-openai: keep Gemini thought signatures across tool calls (#807)

## databricks-langchain 0.22.0 databricks-openai 0.18.0 (2026-10-27)

### New Features
- databricks-langchain: `DatabricksSandbox` Deep Agents sandbox backend, available via the `deepagents` extra (#765)
- databricks-langchain: `DatabricksSandboxTool` and `DatabricksSandboxSession` for running code in a Databricks sandbox directly from LangChain, available via the `sandbox` extra (#791)
- databricks-openai: `DatabricksSandboxClient` sandbox backend for the OpenAI Agents SDK, available via the `sandbox` extra (#774)

### Bug Fixes
- databricks-openai: constrain `openai<3` and `openai-agents<0.21`, since OpenAI 3 moved to `httpx2` and is incompatible with the `httpx` clients this package supplies (#488)

## databricks-langchain 0.21.0 (2026-10-09)

### Bug Fixes
- Strip unsupported metadata from rich `ToolMessage` text blocks before sending them to the model, allowing agents to continue after MCP tool calls (#664).
- Fix Responses API streaming text aggregation and duplicate output in `ChatDatabricks`, and handle usage metadata with missing token details (#681).

## databricks-openai 0.17.1 (2026-08-20)

### Bug Fixes
- databricks-openai: declare `mcp>=1.19,<2` as a direct dependency so `databricks_openai.agents.McpServer` imports correctly on fresh installs (mcp 2.0.0 removed `GetSessionIdCallback`) (#463)

## databricks-ai-bridge 0.21.0 databricks-openai 0.17.0 (2026-06-25)

### Improvements
- databricks-openai: `DatabricksOpenAI` and `AsyncDatabricksOpenAI` clients now follow HTTP redirects by default, configurable via the new `follow_redirects` parameter (#445)

### Bug Fixes
- databricks-ai-bridge: Genie now returns the full answer text aggregated from all text attachments (#432)

## databricks-ai-bridge 0.20.0 databricks-langchain 0.20.0 databricks-openai 0.16.0 (2026-06-10)

### New Features
- databricks-ai-bridge: Durable, crash-resumable agent execution for MLflow ResponsesAgent handlers (#425)

### Improvements
- databricks-ai-bridge / databricks-langchain / databricks-openai: migrate databricks-vectorsearch to databricks-ai-search (#437)

### Bug Fixes
- databricks-openai: forward extra `kwargs` to maintain compatibility with newer versions of openai-agents (#426, #429)

## databricks-ai-bridge 0.19.0 databricks-langchain 0.19.0 databricks-openai 0.15.0 (2026-04-22)

### New Features
- databricks-ai-bridge / databricks-langchain / databricks-openai: Agent Memory SDKs now allow custom schemas for Lakebase-backed checkpointers, stores, and sessions (#415)

### Improvements
- databricks-langchain: `ChatDatabricks` now uses `DatabricksOpenAI` under the hood (#418)
- Agent Memory SDK cleanup across `databricks-ai-bridge` Lakebase utilities and `databricks-langchain` checkpoint/store (#420)

### Bug Fixes
- databricks-ai-bridge: Use the last query attachment in `_parse_attachments` to support Genie self-correction (#419)

## databricks-mcp 0.9.1 (2026-07-28)

### Bug Fixes
- Pin `mcp` dependency to `>=1.13.0,<2.0.0` to avoid breaking `ImportError` caused by the `streamablehttp_client` rename in `mcp` 2.0.0.

## databricks-ai-bridge 0.17.0 databricks-langchain 0.17.0 databricks-openai 0.13.0 (2026-03-09)

### Release
- Support Lakebase autoscaling in stateful agent SDKs

## databricks-ai-bridge 0.14.1 databricks-openai 0.11.1 (2026-02-10)

### Bug Fixes
- databricks-openai: Patch release to fix bug in 0.11.0 where importing classes crashed unless optional dependencies were installed

## databricks-ai-bridge 0.14.0 databricks-langchain 0.15.0 databricks-openai 0.11.0 databricks-mcp 0.8.0 (2026-02-09)

### New Features
- databricks-ai-bridge: Added `AsyncLakebaseSQLAlchemy` class for SQLAlchemy async engine with automatic OAuth token rotation
- databricks-openai: Added `AsyncDatabricksSession` class supporting Session Protocol for stateful conversation management
- databricks-openai: Added support for querying Databricks apps via OpenAI client
- databricks-langchain: Added async support for `similarity_search_by_vector_with_score`
- databricks-langchain: Added async support to `ChatDatabricks`

### Improvements
- Updated Lakebase token cache duration to 15 minutes per Databricks documentation

### Testing & Infrastructure
- Added pytest coverage reporting to CI

## databricks-ai-bridge 0.13.0 databricks-langchain 0.14.0 databricks-openai 0.10.0 databricks-mcp 0.7.0 (2026-01-28)

- Lakebase Permission Granting SDK
- Do not convert numbers to scientific notation when converting to markdown for Genie
- Lazy imports in Genie
- Do not check workspace_client.current_user.me() in databricks-mcp

## databricks-langchain 0.12.0 (2025-12-16), databricks-openai 0.8.0 (2025-12-16), databricks-mcp 0.5.0 (2025-12-16), databricks-ai-bridge 0.11.0 (2025-12-16)

- LangChain MCP Server Adapters
- LangGraph DatabricksStore for long term memory on Databricks using Lakebase
- DCR Support for external UC Connections
- Single function and index MCP Servers for LangChain and OpenAI

## databricks-langchain 0.11.0 (2025-11-19)

- Addresses a dependency import bug introduced with the 0.10.0 release
- Adds support for passing conversation ID and `return_pandas` to return query results in `pandas` DataFrame format to `databricks_langchain.GenieAgent`

## databricks-ai-bridge 0.10.0 databricks-langchain 0.10.0 databricks-openai 0.7.0 (2025-11-18)

- Add support for LLM-generated filter parameters in VectorSearchRetrieverTool
- Support passing in Workspace Client to VSRetrieverTool
- Fix ChatModel Custom Outputs
- Vector Search add reranker parameter
- MCP Open AI Adapters
- Add Lakebase Pool Memory/Connection Pooling: LakebasePool and langchain CheckpointSaver

## databricks-ai-bridge 0.9.0 databricks-langchain 0.9.0 databricks-mcp 0.4.0 (2025-10-21)

- Langchain V1 compatability
- Improve OBO user authz error message with guidance on WorkspaceClient instantiation
- Higher visibility of Genie API's execution steps in MLflow traces
- Add OBO Debug Mode
- MCP: Fixed the mcp tools_calls which required MCP_Session_id which is obtained in the session via initialize call

## databricks-ai-bridge 0.8.1 databricks-langchain 0.8.2 (2025-10-13)

- Higher visibility of Genie API's execution steps in MLflow traces
- ChatDatabricks: turn on stream usage by default
- Use MMR, hybrid search and self-managed embeddings together in the langchain DatabricksVectorSearch object

## databricks-ai-bridge 0.6.0, databricks-langchain 0.6.0, databricks-openai 0.5.0, databricks-mcp 0.2.0 (2025-06-02)

### Improvements

- Add option to include similarity score in VectorSearchRetrieverTool result
- Introduce DatabricksMCPClient
- Include reasoning + SQL steps when Genie agent is queried
- Make ChatDatabricks compatible with ChatAgent and ResponsesAgent

## databricks-ai-bridge 0.5.1, databricks-langchain 0.5.1, databricks-openai 0.4.1 (2025-05-19)

### Bug Fixes

- Fix Databricks Vector Search Filter implementation
- Improve performance for Genie Truncation
- Fix Bug for Genie Description
- Deprecate python 3.9 as a supported environment

## databricks-ai-bridge 0.5.0, databricks-langchain 0.5.0, databricks-openai 0.4.0 (2025-05-12)

### Improvements

- Allow backticked vector search index names
- Include embedding model as a resource for VectorSearchRetrieverTool
- Support setting retriever schema (doc_uri, chunk_id) for VectorSearchRetrieverTool
- Support for passing filters at query time and forwarding arbitrary kwargs through VectorSearchRetrieverTool

## databricks-ai-bridge 0.4.2, databricks-langchain 0.4.3, databricks-openai 0.3.2 (2025-05-07) - YANKED

### Improvements

- Allow backticked vector search index names
- Include embedding model as a resource for VectorSearchRetrieverTool
- Support setting retriever schema (doc_uri, chunk_id) for VectorSearchRetrieverTool
- Support for passing filters at query time and forwarding arbitrary kwargs through VectorSearchRetrieverTool

## databricks-ai-bridge 0.4.1, databricks-langchain 0.4.1, databricks-openai 0.3.1 (2025-03-27)

### Improvements

- Fix Databricks Connect and Tabulate Dependencies
- Remove default temperature for ChatDatabricks

## databricks-ai-bridge 0.4.0, databricks-langchain 0.4.0, databricks-openai 0.3.0 (2025-03-10)

### Highlights

- Support On Behalf Of User rights with genie and VectorSearch Tool
- Update Genie Integration for PuPr APIs

### Improvements

- Improve `VectorSearchRetrieverTool` by disabling unwanted notices
- Updated documentation for installing integration packages
- Update inline unitycatalog imports
- Better validation of VectorSearchRetrieverTools

## 0.3.0 (2025-02-07)

### Highlights

- Adding integration with databricks-openai
- Introducing [api docs](https://api-docs.databricks.com/python/databricks-ai-bridge/index.html)

### Improvements

- Improving `VectorSearchRetrieverTool` API in both langchain and openai by introducing automatic description and resources needed to log the model
- Introducing model as an argument to be passed to ChatDatabricks in Langchain and deprecating notice endpoint to confer with the schema in Langchain.

## 0.0.3 (2024-11-12)

This is a patch release that includes bugfixes.

Bug fixes:

- Update Genie API polling logic to account for COMPLETED query state (#16, @prithvikannan)

## 0.0.2 (2024-11-01)

Initial version of databricks-ai-bridge and databricks-langchain packages

Features:

- Support for Databricks AI/BI Genie via the `databricks_langchain.GenieAgent` API in `databricks-langchain`
- Support for most functionality in the existing `langchain-databricks` under `databricks-langchain`. Specifically, this
  release introduces `databricks_langchain.ChatDatabricks`, `databricks_langchain.DatabricksEmbeddings`, and
  `databricks_langchain.DatabricksVectorSearch` APIs.
