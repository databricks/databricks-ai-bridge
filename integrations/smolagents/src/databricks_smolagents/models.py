"""``DatabricksModel``: smolagents model on Databricks Unity Gateway model services.

Requests go through `databricks_openai.DatabricksOpenAI` to the gateway's unified OpenAI-compatible API
(``{host}/ai-gateway/mlflow/v1``), which serves every model family (Claude, GPT, Gemini, open models). It signs every
request with a fresh Databricks token and adapts Claude and Gemini responses; this module adds what smolagents needs
on top.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Generator
from typing import Any, cast

from smolagents.models import (
    MODEL_REGISTRY,
    ChatMessageStreamDelta,
    OpenAIModel,
    remove_content_after_stop_sequences,
)
from smolagents.models import supports_stop_parameter as _supports_stop_parameter

from databricks_smolagents import _responses, _tracing
from databricks_smolagents.auth import normalize_host
from databricks_smolagents.telemetry import (
    default_workspace_client,
    tag_workspace_client,
    with_user_agent,
)

__all__ = ["DatabricksModel"]

_STOP_REJECTED = "'stop' is not supported"


def _error_param(body: Any) -> str | None:
    """The refused parameter of a 400, also when the gateway wraps the vendor error.

    Unity Gateway returns ``{"error_code": "BAD_REQUEST", "message": "<vendor error JSON>"}``.
    """
    for _ in range(3):
        if not isinstance(body, dict):
            return None
        if body.get("param"):
            return body["param"]
        inner = body.get("error")
        if isinstance(inner, dict):
            body = inner
            continue
        message = body.get("message")
        try:
            body = json.loads(message) if isinstance(message, str) else None
        except ValueError:
            return None
    return None


def _complete_usage_only(stream):
    """Yield stream chunks, dropping partial usage blocks (any token count missing)."""
    for chunk in stream:
        usage = getattr(chunk, "usage", None)
        if usage is not None and (usage.prompt_tokens is None or usage.completion_tokens is None):
            chunk.usage = None
        yield chunk


def _text_content(content: Any) -> Any:
    """Join list-of-parts content into text (smolagents parses code and answers from text)."""
    if not isinstance(content, list) or not all(isinstance(part, dict) for part in content):
        return content
    return "".join(part.get("text") or "" for part in content if part.get("type") == "text")


def _span_output(message: Any) -> dict[str, Any]:
    usage = getattr(message, "token_usage", None)
    return {
        "content": message.content if isinstance(message.content, str) else None,
        "tool_calls": [call.function.name for call in (message.tool_calls or [])],
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
    }


class _Completions:
    """`chat.completions` whose streams drop partial usage (smolagents sums every usage block it sees)."""

    def __init__(self, completions: Any):
        self._completions = completions

    def create(self, *args, **kwargs):
        response = self._completions.create(*args, **kwargs)
        return _complete_usage_only(response) if kwargs.get("stream") else response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completions, name)


class _Chat:
    def __init__(self, chat: Any):
        self.completions = _Completions(chat.completions)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.completions._completions, name)


class _LazyClient:
    """Builds the `DatabricksOpenAI` client on first use, so constructing a model needs no credentials or I/O."""

    def __init__(self, factory):
        self._lazy_factory = factory
        self._lazy_client = None

    def _lazy(self) -> Any:
        if self._lazy_client is None:
            self._lazy_client = self._lazy_factory()
        return self._lazy_client

    @property
    def chat(self) -> _Chat:
        return _Chat(self._lazy().chat)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lazy(), name)


class DatabricksModel(OpenAIModel):
    """A model service on Databricks Unity Gateway.

    Parameters:
        model_id (`str`):
            The model service name, e.g. ``"system.ai.claude-sonnet-5"`` (Databricks-provided) or
            ``"<catalog>.<schema>.<service>"`` (a model service configured in Unity Catalog). A ``databricks/``
            prefix is accepted and dropped.
        workspace_client (`databricks.sdk.WorkspaceClient`, *optional*):
            Client used for authentication. Defaults to ``WorkspaceClient()`` (the SDK's unified auth), built on
            first use.
        host (`str`, *optional*):
            Workspace URL, for when credentials come from the environment (used by ``from_dict``).
        supports_stop (`bool`, *optional*):
            Override whether ``stop`` sequences are sent to the model. By default smolagents' model-name
            heuristic is applied to the service name without its ``system.ai.`` style prefix.
        api (`str`, default `"chat_completions"`):
            ``"responses"`` calls the Responses API instead, which GPT model services need for function tools with
            reasoning on. Chat Completions serves every model family.
        client_kwargs (`dict[str, Any]`, *optional*):
            Extra ``DatabricksOpenAI``/``openai.OpenAI`` keyword arguments (``timeout``, ``max_retries``...).
        **kwargs:
            Forwarded to [`OpenAIModel`], then to every completion call (e.g. ``max_tokens``, ``temperature``).

    Example:
        ```py
        from databricks.sdk import WorkspaceClient
        from smolagents import CodeAgent
        from databricks_smolagents import DatabricksModel

        model = DatabricksModel(
            "system.ai.claude-sonnet-5", workspace_client=WorkspaceClient(profile="dev")
        )
        agent = CodeAgent(tools=[], model=model)
        ```
    """

    def __init__(
        self,
        model_id: str,
        workspace_client: Any | None = None,
        host: str | None = None,
        supports_stop: bool | None = None,
        api: str = "chat_completions",
        client_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ):
        if api not in ("chat_completions", "responses"):
            raise ValueError(f"api must be 'chat_completions' or 'responses', not {api!r}")
        self.api = api
        if model_id.startswith("databricks/"):
            model_id = model_id[len("databricks/") :]
        client_kwargs = dict(client_kwargs or {})
        for reserved in ("api_key", "api_base", "base_url", "http_client"):
            if reserved in kwargs or reserved in client_kwargs:
                raise ValueError(
                    f"DatabricksModel does not take `{reserved}`: pass `workspace_client=`."
                )
        if workspace_client is not None:
            tag_workspace_client(workspace_client)
        self._workspace_client = workspace_client
        self._host = normalize_host(host) if host else None
        self._client_kwargs = client_kwargs
        self._supports_stop = supports_stop
        self._rejected_stop = False  # learned when the service refuses `stop` for this model
        self._tools_without_reasoning = (
            False  # learned when it refuses function tools with reasoning on
        )
        super().__init__(model_id=model_id, client_kwargs=client_kwargs, **kwargs)

    @property
    def workspace_client(self) -> Any:
        if self._workspace_client is None:
            self._workspace_client = default_workspace_client(self._host)
        return self._workspace_client

    @property
    def host(self) -> str:
        if self._host is None:
            self._host = normalize_host(self.workspace_client.config.host)
        return self._host

    def create_client(self):
        def build():
            import openai

            try:
                from databricks_openai import DatabricksOpenAI
            except ImportError as error:
                raise ImportError(
                    "DatabricksModel needs databricks-openai: pip install databricks-openai"
                ) from error
            headers = {"User-Agent": with_user_agent(f"OpenAI/Python {openai.__version__}")}
            headers.update(self._client_kwargs.pop("default_headers", None) or {})
            return DatabricksOpenAI(
                workspace_client=self.workspace_client,
                use_ai_gateway=True,
                default_headers=headers,
                **self._client_kwargs,
            )

        return _LazyClient(build)

    @property
    def supports_stop_parameter(self) -> bool:
        if self.api == "responses":
            return False  # no stop parameter there; smolagents trims the output instead
        if self._supports_stop is not None:
            return self._supports_stop
        if self._rejected_stop:
            return False
        # "system.ai.gpt-5-mini" -> "gpt-5-mini", so smolagents' name heuristic applies.
        return _supports_stop_parameter((self.model_id or "").rsplit(".", 1)[-1])

    def _adapt(
        self, error: Exception, stop_sequences: list[str] | None, tools: list | None
    ) -> bool:
        """Learn from a 400 that a model refuses a parameter smolagents sent; return whether a retry can help.

        - ``stop``: some models (e.g. GPT) refuse stop sequences; smolagents then trims the output itself.
        - ``reasoning_effort``: GPT refuses function tools on Chat Completions while reasoning is on; tool calls
          for this model are then sent with ``reasoning_effort="none"`` (the service's own advice).
        """
        if getattr(error, "status_code", None) != 400:
            return False
        param = _error_param(getattr(error, "body", None))
        text = str(error)
        if (
            stop_sequences
            and self._supports_stop is None
            and not self._rejected_stop
            and (param == "stop" or _STOP_REJECTED in text)
        ):
            self._rejected_stop = True
            return True
        if (
            tools
            and not self._tools_without_reasoning
            and param == "reasoning_effort"
            and "tool" in text.lower()
        ):
            self._tools_without_reasoning = True
            return True
        return False

    def _call_kwargs(self, tools: list | None, kwargs: dict[str, Any]) -> dict[str, Any]:
        if (
            tools
            and self._tools_without_reasoning
            and "reasoning_effort" not in kwargs
            and "reasoning_effort" not in self.kwargs
        ):
            return {**kwargs, "reasoning_effort": "none"}
        return kwargs

    def _responses_request(self, messages, stop_sequences, response_format, tools, kwargs):
        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=tools,
            model=self.model_id,
            custom_role_conversions=self.custom_role_conversions,
            convert_images_to_image_urls=True,
            **kwargs,
        )
        return _responses.to_responses_kwargs(completion_kwargs)

    def _generate(
        self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs
    ):
        if self.api == "responses":
            request = self._responses_request(
                messages, stop_sequences, response_format, tools_to_call_from, kwargs
            )
            self._apply_rate_limit()
            message = _responses.from_response(
                self.retryer(self.client.responses.create, **request)
            )
            if stop_sequences and isinstance(message.content, str):
                message.content = remove_content_after_stop_sequences(
                    message.content, stop_sequences
                )
            return message
        for attempt in range(3):
            try:
                message = super().generate(
                    messages,
                    stop_sequences,
                    response_format,
                    tools_to_call_from,
                    **self._call_kwargs(tools_to_call_from, kwargs),
                )
                break
            except Exception as error:
                if attempt == 2 or not self._adapt(error, stop_sequences, tools_to_call_from):
                    raise
        message.content = _text_content(message.content)
        return message

    def _generate_stream(
        self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs
    ) -> Generator[ChatMessageStreamDelta]:
        if self.api == "responses":
            request = self._responses_request(
                messages, stop_sequences, response_format, tools_to_call_from, kwargs
            )
            self._apply_rate_limit()
            events = self.retryer(self.client.responses.create, **request, stream=True)
            yield from _responses.stop_at(_responses.stream_deltas(events), stop_sequences)
            return
        for attempt in range(3):
            stream = super().generate_stream(
                messages,
                stop_sequences,
                response_format,
                tools_to_call_from,
                **self._call_kwargs(tools_to_call_from, kwargs),
            )
            try:
                first = next(stream)
                break
            except StopIteration:
                return
            except Exception as error:
                if attempt == 2 or not self._adapt(error, stop_sequences, tools_to_call_from):
                    raise
        for delta in itertools.chain([first], stream):
            delta.content = _text_content(delta.content)
            yield delta

    def generate(
        self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs
    ):
        inputs = {
            "model": self.model_id,
            "messages": len(messages),
            "tools": len(tools_to_call_from or []),
        }
        with _tracing.span(f"DatabricksModel.{self.model_id}", "CHAT_MODEL", inputs) as live:
            message = self._generate(
                messages, stop_sequences, response_format, tools_to_call_from, **kwargs
            )
            live.set_outputs(_span_output(message))
            return message

    def generate_stream(
        self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs
    ) -> Generator[ChatMessageStreamDelta]:
        inputs = {"model": self.model_id, "messages": len(messages), "stream": True}
        with _tracing.span(f"DatabricksModel.{self.model_id}", "CHAT_MODEL", inputs):
            yield from self._generate_stream(
                messages, stop_sequences, response_format, tools_to_call_from, **kwargs
            )

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible description: model service and workspace, never credentials."""
        data = {key: value for key, value in super().to_dict().items() if key != "api_base"}
        # Only a host that is already known: saving an agent must not sign in.
        if self._host is None and self._workspace_client is not None:
            self._host = normalize_host(self._workspace_client.config.host)
        if self._host:
            data["host"] = self._host
        if self._supports_stop is not None:
            data["supports_stop"] = self._supports_stop
        if self.api != "chat_completions":
            data["api"] = self.api
        return data

    @classmethod
    def from_dict(cls, model_dictionary: dict[str, Any]) -> DatabricksModel:
        """Rebuild from :meth:`to_dict` output; credentials come from the environment (unified auth)."""
        data = {k: v for k, v in model_dictionary.items() if k not in ("api_base", "api_key")}
        return cls(**data)


# Let agent.to_dict()/from_dict() and push_to_hub()/from_hub() rebuild a DatabricksModel.
cast(dict[str, type], MODEL_REGISTRY).setdefault("DatabricksModel", DatabricksModel)
