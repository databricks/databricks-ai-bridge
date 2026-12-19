"""ADK model for a Databricks-hosted model, called through the AI Gateway with workspace auth."""

from __future__ import annotations

from typing import Any

from databricks.sdk import WorkspaceClient
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient

from databricks_agentkit.runtime.workspace import workspace_client as _default_workspace_client
from databricks_agentkit.runtime.workspace import workspace_headers

# The gateway's OpenAI-compatible chat completions route, the same one the other templates call.
_GATEWAY_PATH = "/ai-gateway/mlflow/v1"

_environment_client: WorkspaceClient | None = None


def _shared_client() -> WorkspaceClient:
    """The environment's client, built once: agents build a model per request, and resolving the
    profile on each would add an auth lookup to every turn. The SDK refreshes its token itself."""
    global _environment_client
    if _environment_client is None:
        _environment_client = _default_workspace_client()
    return _environment_client


class DatabricksLiteLLMClient(LiteLLMClient):
    """A ``LiteLLMClient`` that sends fresh workspace auth with every model call.

    ``LiteLlm`` makes both streaming and non-streaming calls through ``acompletion``. Auth is resolved
    per call rather than baked into a static key, so short-lived OAuth tokens (a local CLI profile,
    a deployed App's service principal) keep working for the life of the process.
    """

    def __init__(self, workspace_client: WorkspaceClient | None = None) -> None:
        self._workspace_client = workspace_client

    def _client(self) -> WorkspaceClient:
        if self._workspace_client is None:
            self._workspace_client = _shared_client()
        return self._workspace_client

    def _gateway_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        client = self._client()
        headers = dict(client.config.authenticate())
        authorization = headers.pop("Authorization", "")
        extra_headers = {**(kwargs.get("extra_headers") or {}), **headers, **workspace_headers()}
        if authorization.startswith("Bearer "):
            api_key = authorization.removeprefix("Bearer ")
        else:
            # Not a bearer token: send the header as-is; the provider still needs a key to start.
            if authorization:
                extra_headers["Authorization"] = authorization
            api_key = "databricks"
        return {
            **kwargs,
            "api_base": f"{client.config.host.rstrip('/')}{_GATEWAY_PATH}",
            "api_key": api_key,
            "extra_headers": extra_headers,
        }

    async def acompletion(self, model: Any, messages: Any, tools: Any, **kwargs: Any) -> Any:
        kwargs = self._gateway_kwargs(kwargs)
        # Tools here are ADK function declarations, never LiteLLM-proxy MCP servers. Skipping
        # LiteLLM's MCP handler also avoids its import of the `mcp` 2.x API, which fails whenever
        # another framework in the environment holds `mcp` below 2.
        kwargs.setdefault("_skip_mcp_handler", True)
        return await super().acompletion(model, messages, tools, **kwargs)

    def completion(
        self, model: Any, messages: Any, tools: Any, stream: bool = False, **kwargs: Any
    ) -> Any:
        return super().completion(
            model, messages, tools, stream=stream, **self._gateway_kwargs(kwargs)
        )


def chat_model(model: str, *, workspace_client: WorkspaceClient | None = None) -> LiteLlm:
    """Return the ADK model for ``model`` (a ``system.ai.*`` model service or endpoint name).

    Pass the result to ``LlmAgent(model=...)``. It calls the workspace AI Gateway through LiteLLM's
    OpenAI-compatible provider, authenticated as ``workspace_client`` (default: the environment's
    profile or the App's service principal). No Google or OpenAI API key is needed.
    """
    return LiteLlm(
        model=f"openai/{model}",
        llm_client=DatabricksLiteLLMClient(workspace_client),
    )
