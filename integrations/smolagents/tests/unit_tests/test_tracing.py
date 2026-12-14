import sys
from types import SimpleNamespace

import httpx
from smolagents import ChatMessage, MessageRole

from databricks_smolagents import DatabricksModel, _tracing


class Span:
    def __init__(self, record, name, span_type):
        self.record, self.name, self.span_type = record, name, span_type
        self.inputs = self.outputs = None

    def __enter__(self):
        self.record.append(self)
        return self

    def __exit__(self, *exc):
        return False

    def set_inputs(self, value):
        self.inputs = value

    def set_outputs(self, value):
        self.outputs = value


def fake_mlflow(active=True):
    record = []
    module = SimpleNamespace(
        get_current_active_span=lambda: object() if active else None,
        start_span=lambda name, span_type: Span(record, name, span_type),
    )
    return module, record


def test_no_span_without_an_active_trace(monkeypatch):
    module, record = fake_mlflow(active=False)
    monkeypatch.setitem(sys.modules, "mlflow", module)
    with _tracing.span("x", "TOOL") as live:
        live.set_outputs({"ok": True})
    assert record == []


def test_no_span_without_mlflow(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with _tracing.span("x", "TOOL") as live:
        live.set_inputs({})


def test_model_call_is_a_chat_model_span(monkeypatch):
    module, record = fake_mlflow()
    monkeypatch.setitem(sys.modules, "mlflow", module)
    config = SimpleNamespace(
        host="https://h.cloud.databricks.com",
        authenticate=lambda: {"Authorization": "Bearer t"},
        with_user_agent_extra=lambda k, v: None,
    )
    model = DatabricksModel(
        "system.ai.claude-sonnet-5", workspace_client=SimpleNamespace(config=config)
    )
    body = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "pong"},
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }
    model.client._client._transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=body)
    )
    model.generate([ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "ping"}])])
    assert [(s.span_type, s.name) for s in record] == [
        ("CHAT_MODEL", "DatabricksModel.system.ai.claude-sonnet-5")
    ]
    assert record[0].inputs["messages"] == 1
    assert record[0].outputs["content"] == "pong" and record[0].outputs["output_tokens"] == 1


def test_sandbox_code_action_is_a_span(monkeypatch, executor):
    module, record = fake_mlflow()
    monkeypatch.setitem(sys.modules, "mlflow", module)
    executor("x = 2\nx * 21")
    span = record[-1]
    assert (span.span_type, span.name) == ("TOOL", "DatabricksSandbox.run_code")
    assert span.inputs == {"code": "x = 2\nx * 21"} and span.outputs["output"] == "'42'"
