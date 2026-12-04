import json
from types import SimpleNamespace

import httpx
import pytest
from smolagents import ChatMessage, MessageRole
from smolagents.models import agglomerate_stream_deltas

from databricks_smolagents import DatabricksModel
from databricks_smolagents._responses import from_response, stream_deltas, to_responses_kwargs

HOST = "https://dbc-1.cloud.databricks.com"


class FakeConfig:
    host = HOST

    def authenticate(self):
        return {"Authorization": "Bearer t"}

    def with_user_agent_extra(self, key, value):
        return self


def workspace():
    return SimpleNamespace(config=FakeConfig())


def test_request_mapping():
    kwargs = to_responses_kwargs(
        {
            "model": "system.ai.gpt-6-sol",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "be brief"}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "a cat"}]},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "f", "description": "d", "parameters": {"type": "object"}},
                }
            ],
            "tool_choice": "required",
            "stop": ["<end_code>"],
            "max_tokens": 50,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": {"type": "object"}},
            },
            "reasoning": {"effort": "medium"},
        }
    )
    assert kwargs["input"][0] == {"role": "system", "content": "be brief"}
    assert kwargs["input"][1]["content"] == [
        {"type": "input_text", "text": "what is this?"},
        {"type": "input_image", "image_url": "data:image/png;base64,AAA"},
    ]
    assert kwargs["input"][2] == {"role": "assistant", "content": "a cat"}
    assert kwargs["tools"] == [
        {"type": "function", "name": "f", "parameters": {"type": "object"}, "description": "d"}
    ]
    assert kwargs["tool_choice"] == "required" and kwargs["max_output_tokens"] == 50
    assert kwargs["text"]["format"]["name"] == "out" and kwargs["reasoning"] == {"effort": "medium"}
    assert "stop" not in kwargs and "messages" not in kwargs and "max_tokens" not in kwargs


def test_named_tool_choice():
    kwargs = to_responses_kwargs(
        {
            "messages": [],
            "tools": [{"function": {"name": "f"}}],
            "tool_choice": {"type": "function", "function": {"name": "f"}},
        }
    )
    assert kwargs["tool_choice"] == {"type": "function", "name": "f"}


def test_response_mapping():
    response = SimpleNamespace(
        output=[
            SimpleNamespace(type="reasoning", summary=[]),
            SimpleNamespace(
                type="message", content=[SimpleNamespace(type="output_text", text="Thought: ok")]
            ),
            SimpleNamespace(type="function_call", call_id="c1", name="f", arguments='{"x": 1}'),
        ],
        usage=SimpleNamespace(input_tokens=10, output_tokens=4),
    )
    message = from_response(response)
    assert message.content == "Thought: ok" and message.tool_calls
    assert (message.tool_calls[0].id, message.tool_calls[0].function.name) == ("c1", "f")
    assert message.token_usage and message.token_usage.total_tokens == 14


def event(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


def test_stream_mapping_agglomerates():
    events = [
        event("response.output_text.delta", delta="po"),
        event("response.output_text.delta", delta="ng"),
        event(
            "response.output_item.added",
            output_index=1,
            item=SimpleNamespace(type="function_call", call_id="c1", name="f"),
        ),
        event("response.function_call_arguments.delta", output_index=1, delta='{"x"'),
        event("response.function_call_arguments.delta", output_index=1, delta=": 1}"),
        event(
            "response.completed",
            response=SimpleNamespace(usage=SimpleNamespace(input_tokens=3, output_tokens=2)),
        ),
    ]
    message = agglomerate_stream_deltas(list(stream_deltas(events)))
    assert message.content == "pong"
    assert message.tool_calls and message.tool_calls[0].function.arguments == '{"x": 1}'
    assert message.token_usage and message.token_usage.output_tokens == 2


def test_failed_stream_raises():
    with pytest.raises(RuntimeError, match="stream failed"):
        list(
            stream_deltas(
                [event("response.failed", response=SimpleNamespace(error={"message": "boom"}))]
            )
        )


def test_model_calls_the_responses_endpoint():
    seen = []
    body = {
        "id": "r1",
        "object": "response",
        "created_at": 0,
        "model": "system.ai.gpt-6-sol",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "m1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "answer<end_code>extra", "annotations": []}
                ],
            }
        ],
        "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    model = DatabricksModel("system.ai.gpt-6-sol", workspace_client=workspace(), api="responses")
    model.client._client._transport = httpx.MockTransport(
        lambda request: seen.append(request) or httpx.Response(200, json=body)
    )
    message = model.generate(
        [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "hi"}])],
        stop_sequences=["<end_code>"],
    )
    assert str(seen[0].url) == HOST + "/ai-gateway/mlflow/v1/responses"
    sent = json.loads(seen[0].content)
    assert (
        sent["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}]
        and "stop" not in sent
    )
    assert message.content == "answer"  # trimmed after the stop sequence
    assert model.supports_stop_parameter is False and model.to_dict()["api"] == "responses"


def test_api_is_validated():
    with pytest.raises(ValueError, match="api must be"):
        DatabricksModel("m", workspace_client=workspace(), api="completions")


def test_chat_reasoning_effort_becomes_responses_reasoning():
    kwargs = to_responses_kwargs({"model": "m", "messages": [], "reasoning_effort": "low"})
    assert kwargs["reasoning"] == {"effort": "low"} and "reasoning_effort" not in kwargs
    explicit = to_responses_kwargs(
        {"model": "m", "messages": [], "reasoning_effort": "low", "reasoning": {"effort": "high"}}
    )
    assert explicit["reasoning"] == {"effort": "high"} and "reasoning_effort" not in explicit


def test_json_object_output_is_kept():
    kwargs = to_responses_kwargs(
        {"model": "m", "messages": [], "response_format": {"type": "json_object"}}
    )
    assert kwargs["text"] == {"format": {"type": "json_object"}}


def test_a_failed_response_raises():
    failed = SimpleNamespace(status="failed", error={"code": "server_error"}, output=[], usage=None)
    with pytest.raises(RuntimeError, match="server_error"):
        from_response(failed)


def test_streaming_stops_at_a_stop_sequence_split_across_deltas():
    from smolagents.models import ChatMessageStreamDelta

    from databricks_smolagents._responses import stop_at

    deltas = [
        ChatMessageStreamDelta(content=c)
        for c in ("Answer: 4", "2 <end", "_code> trailing", " more")
    ]
    usage = ChatMessageStreamDelta(content="", token_usage=None)
    text = "".join(d.content or "" for d in stop_at([*deltas, usage], ["<end_code>"]))
    assert text == "Answer: 42 "


def test_streaming_without_stop_sequences_is_unchanged():
    from smolagents.models import ChatMessageStreamDelta

    from databricks_smolagents._responses import stop_at

    deltas = [ChatMessageStreamDelta(content=c) for c in ("a", "b")]
    assert "".join(d.content for d in stop_at(deltas, None)) == "ab"


def test_an_incomplete_stream_still_reports_usage():
    usage = SimpleNamespace(input_tokens=7, output_tokens=3)
    events = [
        SimpleNamespace(type="response.output_text.delta", delta="partial"),
        SimpleNamespace(type="response.incomplete", response=SimpleNamespace(usage=usage)),
    ]
    deltas = list(stream_deltas(events))
    assert deltas[-1].token_usage.input_tokens == 7 and deltas[-1].token_usage.output_tokens == 3
