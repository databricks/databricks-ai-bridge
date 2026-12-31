"""Agent Framework chat client for AI Gateway chat completions, with Databricks auth.

``chat_client(model)`` returns an ``OpenAIChatCompletionClient`` whose ``AsyncOpenAI`` client points
at ``<host>/ai-gateway/mlflow/v1`` and signs every request with the workspace's Databricks auth, so
``model`` is a ``system.ai.*`` model service name. It talks to the gateway directly rather than
through ``databricks-openai``, so the extra doesn't pull in the OpenAI Agents SDK, and applies the
same model-family fixes to the gateway's wire format:

- Claude 5.x returns ``reasoning`` content parts (summary text plus a ``signature``) before the
  answer. They are moved out of the reply text into ``reasoning_details``, which Agent Framework
  keeps on the message as protected reasoning, and sent back as ``reasoning`` parts on the next
  request, as Claude requires after a tool call.
- Gemini returns a ``thoughtSignature`` beside each tool call, uses the function name as the call
  id, and signs text parts. Signatures ride in ``reasoning_details`` and go back on their tool
  calls, call ids get a local suffix so repeated calls stay distinct, and signed text is joined.

For every model, requests drop the ``name`` Agent Framework sets from the agent's name (the gateway
rejects it), send a no-argument tool call's empty ``arguments`` as ``{}``, and put ``content``
before ``tool_calls`` (the gateway builds Claude's blocks in key order). One reply stays one
assistant message: Agent Framework starts a new message whenever a stream's chunk id changes, so
each stream keeps its first chunk's id, and back-to-back assistant messages (also from saved
transcripts) are joined before they're sent. Empty replies are dropped. Other models' replies pass
through otherwise unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
from openai import AsyncOpenAI, AsyncStream
from openai.resources.chat import AsyncChat
from openai.resources.chat.completions import AsyncCompletions

from databricks_agentkit.runtime.workspace import workspace_client, workspace_headers

if TYPE_CHECKING:
    from agent_framework.openai import OpenAIChatCompletionClient
    from databricks.sdk import WorkspaceClient

# Agent Framework stores this field as protected reasoning and sends it back on the next turn.
_REASONING_FIELD = "reasoning_details"
_SIGNATURE_PART = "databricks_thought_signature"
_GATEWAY_SIGNATURE_KEY = "thoughtSignature"
_LOCAL_ID_SUFFIX = re.compile(r"__gw[0-9a-f]{8}$")


def chat_client(
    model: str, *, workspace: WorkspaceClient | None = None
) -> OpenAIChatCompletionClient:
    """The Agent Framework chat client for ``model`` on the workspace's AI Gateway.

    ``workspace`` defaults to the environment-authenticated client (the profile in ``.env`` locally,
    the App service principal when deployed).
    """
    from agent_framework.openai import OpenAIChatCompletionClient

    return OpenAIChatCompletionClient(model=model, async_client=gateway_client(workspace))


def gateway_client(workspace: WorkspaceClient | None = None) -> AsyncOpenAI:
    """An ``AsyncOpenAI`` client for ``<host>/ai-gateway/mlflow/v1`` with Databricks auth."""
    workspace = workspace or workspace_client()
    host = (workspace.config.host or "").rstrip("/")
    return _GatewayOpenAI(
        base_url=f"{host}/ai-gateway/mlflow/v1",
        # Auth is set per request by the http client below; the SDK still requires a key.
        api_key="databricks",
        default_headers=workspace_headers() or None,
        http_client=httpx.AsyncClient(auth=_DatabricksAuth(workspace), follow_redirects=True),
    )


class _DatabricksAuth(httpx.Auth):
    """Sign each request with fresh workspace credentials (tokens refresh as they expire)."""

    def __init__(self, workspace: WorkspaceClient) -> None:
        self._workspace = workspace

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        request.headers.update(self._workspace.config.authenticate())
        yield request


class _GatewayCompletions(AsyncCompletions):
    async def create(self, **kwargs: Any) -> Any:
        model = str(kwargs.get("model") or "").lower()
        family = "claude" if "claude" in model else "gemini" if "gemini" in model else None
        messages = kwargs.get("messages")
        if isinstance(messages, list):
            prepared = [_prepare_message(message, family) for message in _join_replies(messages)]
            kwargs["messages"] = [message for message in prepared if not _is_empty_reply(message)]
        response = await super().create(**kwargs)
        if isinstance(response, AsyncStream):
            return _AdaptedStream(response, family)
        if family is None:
            return response
        for choice in getattr(response, "choices", None) or []:
            state = _ReplyState()
            _adapt_reply(choice.message, family, state, complete=True)
            if state.details:
                setattr(choice.message, _REASONING_FIELD, state.details)
        return response


# MLflow's OpenAI autolog names each LLM span after this class; keep the SDK's name, as in the
# other templates' traces.
_GatewayCompletions.__name__ = _GatewayCompletions.__qualname__ = AsyncCompletions.__name__


class _GatewayChat(AsyncChat):
    @property
    def completions(self) -> AsyncCompletions:
        return _GatewayCompletions(self._client)


class _GatewayOpenAI(AsyncOpenAI):
    @property
    def chat(self) -> AsyncChat:
        return _GatewayChat(self)


class _ReplyState:
    """What one reply (one choice of a stream) has returned so far."""

    def __init__(self) -> None:
        self.reasoning: list[dict[str, Any]] = []
        self.signatures: dict[Any, str] = {}
        self.ids: dict[Any, str] = {}
        self.calls: dict[Any, str] = {}

    @property
    def details(self) -> list[dict[str, Any]]:
        signatures = [
            {"type": _SIGNATURE_PART, "id": self.calls.get(index), "signature": signature}
            for index, signature in self.signatures.items()
        ]
        return [*self.reasoning, *signatures]


class _AdaptedStream:
    """Adapt chunks as they arrive; attach each reply's reasoning to its finishing chunk.

    Every chunk keeps the stream's first id: Agent Framework uses the chunk id as the message id,
    so a finishing chunk with a new id would split the reply's reasoning from its tool calls.
    """

    def __init__(self, stream: AsyncStream, family: str | None) -> None:
        self._stream = stream
        self._family = family

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    async def __aenter__(self) -> _AdaptedStream:
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> Any:
        return await self._stream.__aexit__(*args)

    async def __aiter__(self) -> Any:
        states: dict[Any, _ReplyState] = {}
        family = self._family
        reply_id = None
        async for chunk in self._stream:
            reply_id = reply_id or getattr(chunk, "id", None)
            if reply_id:
                chunk.id = reply_id
            if family is None:
                yield chunk
                continue
            for choice in getattr(chunk, "choices", None) or []:
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                state = states.setdefault(getattr(choice, "index", None), _ReplyState())
                _adapt_reply(delta, family, state)
                # Attach once, complete: Agent Framework keeps the last reasoning per message.
                if getattr(choice, "finish_reason", None) and state.details:
                    setattr(delta, _REASONING_FIELD, state.details)
            yield chunk


def _adapt_reply(message: Any, family: str, state: _ReplyState, *, complete: bool = False) -> None:
    """Move gateway-specific reply fields where Agent Framework reads them.

    Streamed deltas carry call fragments keyed by ``index``; a ``complete`` (non-streamed) message
    has no index, so each of its calls is keyed by position.
    """
    content = getattr(message, "content", None)
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                texts.append(part.get("text") or "")
            elif isinstance(part, dict) and part.get("type") == "reasoning":
                _add_reasoning(state.reasoning, part)
        message.content = "".join(texts) or None
    if family != "gemini":
        return
    for position, call in enumerate(getattr(message, "tool_calls", None) or []):
        index = position if complete else getattr(call, "index", None)
        function = getattr(call, "function", None)
        call_id = getattr(call, "id", None)
        if call_id and call_id == getattr(function, "name", None):
            call.id = state.ids.setdefault(index, f"{call_id}__gw{uuid4().hex[:8]}")
        if call.id:
            state.calls[index] = call.id
        signature = getattr(call, _GATEWAY_SIGNATURE_KEY, None)
        if signature:
            # Streamed signatures may arrive in fragments; a complete call's is whole.
            previous = "" if complete else state.signatures.get(index, "")
            state.signatures[index] = previous + signature


def _with_json_arguments(call: Any) -> Any:
    """A streamed no-argument call has empty ``arguments``; the gateway needs a JSON string."""
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or function.get("arguments"):
        return call
    return {**call, "function": {**function, "arguments": "{}"}}


def _add_reasoning(blocks: list[dict[str, Any]], part: dict[str, Any]) -> None:
    """Merge streamed reasoning fragments into one block per signed summary."""
    for summary in part.get("summary") or []:
        if not isinstance(summary, dict):
            continue
        text, signature = summary.get("text") or "", summary.get("signature") or ""
        last = blocks[-1]["summary"][0] if blocks else None
        if last is not None and not last["signature"]:
            last["text"] += text
            last["signature"] = signature
        else:
            blocks.append(
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": text, "signature": signature}],
                }
            )


def _join_replies(messages: list[Any]) -> list[Any]:
    """Join back-to-back assistant messages, so each reply goes out as one message.

    A reply Agent Framework split in two (tool calls in one, reasoning in the next) would send
    Claude a reasoning-only message, which it rejects. Transcripts saved that way join too.
    """
    joined: list[Any] = []
    for message in messages:
        previous = joined[-1] if joined else None
        if (
            isinstance(message, dict)
            and isinstance(previous, dict)
            and message.get("role") == previous.get("role") == "assistant"
        ):
            joined[-1] = _join_reply(previous, message)
        else:
            joined.append(message)
    return joined


def _join_reply(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    reply = {**second, **first}
    parts = [*_content_parts(first.get("content")), *_content_parts(second.get("content"))]
    if all(isinstance(part, dict) and part.get("type") == "text" for part in parts):
        reply["content"] = "".join(part.get("text") or "" for part in parts) or None
    else:
        reply["content"] = parts
    for key in ("tool_calls", _REASONING_FIELD):
        if values := [*_as_list(first.get(key)), *_as_list(second.get(key))]:
            reply[key] = values
    if reply["content"] is None and "content" not in first and "content" not in second:
        del reply["content"]
    return reply


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _content_parts(content: Any) -> list[Any]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return list(content) if isinstance(content, list) else []


def _is_empty_reply(message: Any) -> bool:
    """An assistant message with no answer text and no tool calls (at most reasoning)."""
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return False
    if message.get("tool_calls") or message.get("refusal"):
        return False
    content = message.get("content")
    if isinstance(content, str):
        return not content.strip()
    return not any(
        not (isinstance(part, dict) and part.get("type") == "reasoning") for part in content or []
    )


def _prepare_message(message: Any, family: str | None) -> Any:
    """Send stored reasoning and signatures back the way the gateway returned them."""
    if not isinstance(message, dict):
        return message
    prepared = _prepare_fields(dict(message), family)
    # The gateway builds Claude's blocks in key order; content after tool_calls would put the tool
    # use first, so reasoning or text ends the message and Claude rejects the request.
    order = {"role": 0, "content": 1}
    return {key: prepared[key] for key in sorted(prepared, key=lambda key: order.get(key, 2))}


def _prepare_fields(message: dict[str, Any], family: str | None) -> dict[str, Any]:
    # Agent Framework labels messages with the agent's name; the gateway rejects the field.
    message.pop("name", None)
    if isinstance(message.get("tool_calls"), list):
        message["tool_calls"] = [_with_json_arguments(call) for call in message["tool_calls"]]
    if family is None:
        return message
    if message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str):
        message["tool_call_id"] = _LOCAL_ID_SUFFIX.sub("", message["tool_call_id"])
    if message.get("role") != "assistant":
        return message
    details = message.pop(_REASONING_FIELD, None)
    details = details if isinstance(details, list) else []
    reasoning = [d for d in details if isinstance(d, dict) and d.get("type") == "reasoning"]
    signatures = {
        d.get("id"): d.get("signature")
        for d in details
        if isinstance(d, dict) and d.get("type") == _SIGNATURE_PART
    }
    if isinstance(message.get("tool_calls"), list):
        calls = []
        for call in message["tool_calls"]:
            if isinstance(call, dict):
                call = dict(call)
                if signature := signatures.get(call.get("id")):
                    call[_GATEWAY_SIGNATURE_KEY] = signature
                if isinstance(call.get("id"), str):
                    call["id"] = _LOCAL_ID_SUFFIX.sub("", call["id"])
            calls.append(call)
        message["tool_calls"] = calls
    if family != "claude":
        return message
    content = message.get("content")
    if reasoning:
        parts: list[Any] = list(reasoning)
        if isinstance(content, str) and content:
            parts.append({"type": "text", "text": content})
        elif isinstance(content, list):
            parts.extend(content)
        message["content"] = parts
    elif message.get("tool_calls") and not (isinstance(content, (str, list)) and content):
        # Claude rejects an assistant tool-call message whose text content is empty.
        message["content"] = " "
    return message
