"""ADK model for a Databricks-hosted model, called through the AI Gateway with workspace auth."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator
from contextvars import ContextVar
from typing import Any, cast

import litellm
from databricks.sdk import WorkspaceClient
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from databricks_agentkit.runtime.workspace import workspace_client as _default_workspace_client
from databricks_agentkit.runtime.workspace import workspace_headers

# The gateway's OpenAI-compatible chat completions route, the same one the other templates call.
_GATEWAY_PATH = "/ai-gateway/mlflow/v1"

# Retries for 429s, 5xx and dropped connections, with the OpenAI client's backoff (0.5s doubling to
# 8s, or the gateway's Retry-After). More than its default 2, so a busy gateway's rate limit passes.
_MAX_RETRIES = 5

_environment_client: WorkspaceClient | None = None

# Claude 5.x on the gateway returns signed reasoning as `reasoning` content parts, which LiteLLM's
# OpenAI provider can't read (it expects string content). The client splits them into
# `thinking_blocks`, which ADK keeps as signed thought parts, and sends the signed parts of
# tool-calling turns back in the gateway's shape, as Claude requires.
_signed_reasoning: ContextVar[dict[str, list[dict[str, Any]]] | None] = ContextVar(
    "databricks_adk_signed_reasoning", default=None
)


def _shared_client() -> WorkspaceClient:
    """The environment's client, built once: agents build a model per request, and resolving the
    profile on each would add an auth lookup to every turn. The SDK refreshes its token itself."""
    global _environment_client
    if _environment_client is None:
        _environment_client = _default_workspace_client()
    return _environment_client


def _split_reasoning(content: list) -> tuple[str | None, list[dict[str, Any]]]:
    """Split gateway content parts into answer text and Anthropic-shaped thinking blocks."""
    texts: list[str] = []
    blocks: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            texts.append(part.get("text") or "")
        elif isinstance(part, dict) and part.get("type") == "reasoning":
            for summary in part.get("summary") or []:
                if isinstance(summary, dict):
                    blocks.append(
                        {
                            "type": "thinking",
                            "thinking": summary.get("text") or "",
                            "signature": summary.get("signature") or "",
                        }
                    )
    return ("".join(texts) if texts else None), blocks


def _split_message(message: Any) -> None:
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return
    text, blocks = _split_reasoning(content)
    message.content = text
    if blocks:
        message.thinking_blocks = blocks
        message.reasoning_content = "".join(block["thinking"] for block in blocks)


async def _split_stream(stream: Any) -> AsyncGenerator[Any, None]:
    async for chunk in stream:
        for choice in getattr(chunk, "choices", None) or []:
            _split_message(getattr(choice, "delta", None))
        yield chunk


def _signature(value: bytes | str) -> str:
    # ADK decodes signatures to bytes; the gateway wants the base64 text it sent.
    return base64.b64encode(value).decode() if isinstance(value, bytes) else value


def _reasoning_by_tool_call(contents: list[types.Content]) -> dict[str, list[dict[str, Any]]]:
    """Each model turn's signed reasoning parts, keyed by the turn's first tool call id."""
    signed: dict[str, list[dict[str, Any]]] = {}
    for content in contents:
        parts = content.parts or []
        call_ids = [p.function_call.id for p in parts if p.function_call and p.function_call.id]
        reasoning = [
            {
                "type": "reasoning",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": part.text or "",
                        "signature": _signature(part.thought_signature),
                    }
                ],
            }
            for part in parts
            if part.thought and part.thought_signature
        ]
        if call_ids and reasoning:
            signed[call_ids[0]] = reasoning
    return signed


def _gateway_messages(messages: Any) -> Any:
    """Drop ADK's unsigned ``reasoning_content``; restore signed reasoning on tool-call turns."""
    if not isinstance(messages, list):
        return messages
    signed = _signed_reasoning.get() or {}
    restored = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            restored.append(message)
            continue
        message = {
            key: value
            for key, value in message.items()
            if key not in ("reasoning_content", "thinking_blocks")
        }
        first_call = (message.get("tool_calls") or [None])[0]
        call_id = first_call.get("id") if isinstance(first_call, dict) else None
        if reasoning := signed.get(call_id or ""):
            # Reasoning goes before any text; the tool calls keep it from being the final block.
            content = message.get("content")
            if isinstance(content, list):
                message["content"] = [*reasoning, *content]
            elif isinstance(content, str) and content:
                message["content"] = [*reasoning, {"type": "text", "text": content}]
            else:
                message["content"] = reasoning
        restored.append(message)
    return restored


class DatabricksLiteLlm(LiteLlm):
    """``LiteLlm`` that hands each request's signed reasoning to :class:`DatabricksLiteLLMClient`."""

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        # Overwritten by every model call, so it never outlives the request that set it.
        _signed_reasoning.set(_reasoning_by_tool_call(llm_request.contents))
        async for response in super().generate_content_async(llm_request, stream):
            yield response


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
            "max_retries": _MAX_RETRIES,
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
        messages = _gateway_messages(messages)
        stream = kwargs.pop("stream", False)
        # Always stream from the gateway: Claude's reasoning parts must be split before LiteLLM
        # reads the content, and only the stream gives the client that chance.
        response = cast(
            Any, await super().acompletion(model, messages, tools, stream=True, **kwargs)
        )
        response.completion_stream = _split_stream(response.completion_stream)
        if stream:
            return response
        chunks = [chunk async for chunk in response]
        return litellm.stream_chunk_builder(chunks, messages=messages)

    def completion(
        self, model: Any, messages: Any, tools: Any, stream: bool = False, **kwargs: Any
    ) -> Any:
        return super().completion(
            model, _gateway_messages(messages), tools, stream=stream, **self._gateway_kwargs(kwargs)
        )


def chat_model(model: str, *, workspace_client: WorkspaceClient | None = None) -> LiteLlm:
    """Return the ADK model for ``model`` (a ``system.ai.*`` model service or endpoint name).

    Pass the result to ``LlmAgent(model=...)``. It calls the workspace AI Gateway through LiteLLM's
    OpenAI-compatible provider, authenticated as ``workspace_client`` (default: the environment's
    profile or the App's service principal). No Google or OpenAI API key is needed.
    """
    return DatabricksLiteLlm(
        model=f"openai/{model}",
        llm_client=DatabricksLiteLLMClient(workspace_client),
    )
