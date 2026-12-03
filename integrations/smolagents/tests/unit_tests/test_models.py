import json
from typing import Any

import httpx
import pytest
from smolagents import ChatMessage, MessageRole
from smolagents.agents import CodeAgent
from smolagents.models import MODEL_REGISTRY

from databricks_smolagents import DatabricksModel
from databricks_smolagents.models import _text_content
from databricks_smolagents.telemetry import USER_AGENT_PRODUCT

HOST = "https://dbc-1.cloud.databricks.com"


class FakeConfig:
    def __init__(self):
        self.host = HOST
        self.calls = 0
        self._user_agent_other_info = []

    def authenticate(self):
        self.calls += 1
        return {"Authorization": f"Bearer t{self.calls}"}

    def with_user_agent_extra(self, key, value):
        self._user_agent_other_info.append((key, value))
        return self


class FakeWorkspace:
    """A WorkspaceClient stand-in: fixed host, a counting token."""

    def __init__(self):
        self.config = FakeConfig()


def _workspace() -> Any:
    return FakeWorkspace()


def completion(content="pong"):
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


@pytest.fixture
def requests_seen():
    return []


def make_model(requests_seen, responses, model_id="system.ai.claude-sonnet-5", **kwargs):
    model = DatabricksModel(model_id, workspace_client=_workspace(), **kwargs)
    queue = list(responses)

    def handler(request):
        requests_seen.append(request)
        status, body = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx.Response(status, json=body)

    model.client._client._transport = httpx.MockTransport(handler)
    return model


USER = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "ping"}])]


def test_requests_go_to_the_gateway_with_fresh_token_and_user_agent(requests_seen):
    model = make_model(requests_seen, [(200, completion())])
    assert model.generate(USER).content == "pong"
    model.generate(USER)
    first = requests_seen[0]
    assert str(first.url) == HOST + "/ai-gateway/mlflow/v1/chat/completions"
    assert [r.headers["Authorization"] for r in requests_seen] == ["Bearer t1", "Bearer t2"]
    assert first.headers["User-Agent"].startswith(f"{USER_AGENT_PRODUCT}/")
    assert json.loads(first.content)["model"] == "system.ai.claude-sonnet-5"


def test_databricks_prefix_is_dropped():
    assert (
        DatabricksModel("databricks/system.ai.gpt-6-sol", workspace_client=_workspace()).model_id
        == "system.ai.gpt-6-sol"
    )


def test_reserved_arguments_are_rejected():
    cases: list[dict[str, Any]] = [
        {"api_key": "k"},
        {"api_base": "u"},
        {"client_kwargs": {"http_client": object()}},
    ]
    for kwargs in cases:
        with pytest.raises(ValueError):
            DatabricksModel("m", workspace_client=_workspace(), **kwargs)


def test_stop_rejection_is_learned_and_retried(requests_seen):
    rejected = {
        "error": {
            "message": "Unsupported parameter: 'stop' is not supported with this model.",
            "param": "stop",
        }
    }
    model = make_model(
        requests_seen,
        [(400, rejected), (200, completion("answer<end_code>tail"))],
        "system.ai.gpt-6-sol",
    )
    message = model.generate(USER, stop_sequences=["<end_code>"])
    assert message.content == "answer"  # smolagents trims after the stop sequence itself
    assert "stop" in json.loads(requests_seen[0].content) and "stop" not in json.loads(
        requests_seen[1].content
    )
    assert model.supports_stop_parameter is False


def test_other_400s_are_not_retried(requests_seen):
    model = make_model(
        requests_seen, [(400, {"error": {"message": "bad tools", "param": "tools"}})]
    )
    with pytest.raises(Exception, match="bad tools"):
        model.generate(USER, stop_sequences=["x"])
    assert len(requests_seen) == 1


def test_explicit_supports_stop_wins():
    assert (
        DatabricksModel(
            "system.ai.gpt-5-mini", workspace_client=_workspace()
        ).supports_stop_parameter
        is False
    )
    assert DatabricksModel(
        "system.ai.gpt-5-mini", workspace_client=_workspace(), supports_stop=True
    ).supports_stop_parameter


@pytest.mark.parametrize(
    "content, expected",
    [
        ("plain", "plain"),
        (None, None),
        (
            [
                {"type": "reasoning", "summary": []},
                {"type": "text", "text": "a"},
                {"type": "text", "text": "b"},
            ],
            "ab",
        ),
        ([{"type": "text", "text": "pong", "thoughtSignature": "sig"}], "pong"),
    ],
)
def test_text_content(content, expected):
    assert _text_content(content) == expected


def test_list_content_from_the_service_is_flattened(requests_seen):
    parts = [{"type": "reasoning", "summary": []}, {"type": "text", "text": "Thought: done"}]
    assert (
        make_model(requests_seen, [(200, completion(parts))]).generate(USER).content
        == "Thought: done"
    )


def test_to_dict_has_no_credentials_and_round_trips(monkeypatch):
    model = DatabricksModel(
        "system.ai.claude-sonnet-5", workspace_client=_workspace(), max_tokens=100
    )
    data = model.to_dict()
    assert data["host"] == HOST and "api_base" not in data and "api_key" not in data
    assert data["max_tokens"] == 100
    rebuilt = DatabricksModel.from_dict(data)  # host given: no credentials resolved yet
    assert rebuilt.model_id == model.model_id and rebuilt.host == model.host


def test_registered_for_agent_serialization():
    assert MODEL_REGISTRY["DatabricksModel"] is DatabricksModel
    agent = CodeAgent(
        tools=[], model=DatabricksModel("system.ai.claude-sonnet-5", workspace_client=_workspace())
    )
    assert agent.to_dict()["model"]["class"] == "DatabricksModel"


def _wrapped(message, param):
    # Unity Gateway wraps the vendor error: {"error_code": ..., "message": "<vendor JSON>"}.
    return {
        "error_code": "BAD_REQUEST",
        "message": json.dumps({"error": {"message": message, "param": param}}),
    }


def test_gateway_wrapped_errors_are_unwrapped():
    from databricks_smolagents.models import _error_param

    assert _error_param(_wrapped("x", "stop")) == "stop"
    assert _error_param({"param": "tools"}) == "tools"
    assert _error_param({"error_code": "BAD_REQUEST", "message": "not json"}) is None


def test_tools_with_reasoning_rejection_is_learned(requests_seen):
    from smolagents import tool

    @tool
    def double(x: int) -> int:
        """Double a number.

        Args:
            x: The number.
        """
        return 2 * x

    rejected = _wrapped(
        "Function tools with reasoning_effort are not supported", "reasoning_effort"
    )
    model = make_model(
        requests_seen, [(400, rejected), (200, completion("ok"))], "system.ai.gpt-6-sol"
    )
    model.generate(USER, tools_to_call_from=[double])
    model.generate(USER)  # no tools: reasoning stays on
    bodies = [json.loads(r.content) for r in requests_seen]
    assert "reasoning_effort" not in bodies[0] and bodies[1]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in bodies[2]


def test_streaming_drops_partial_usage(requests_seen):
    model = DatabricksModel("system.ai.claude-sonnet-5", workspace_client=_workspace())
    chunks = [
        {
            "choices": [{"index": 0, "delta": {"content": "po"}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": None},
        },
        {
            "choices": [{"index": 0, "delta": {"content": "ng"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
        },
    ]
    sse = (
        "".join(
            "data: "
            + json.dumps(
                {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", **c}
            )
            + "\n\n"
            for c in chunks
        )
        + "data: [DONE]\n\n"
    )
    model.client._client._transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
    )
    deltas = list(model.generate_stream(USER))
    assert "".join(d.content or "" for d in deltas) == "pong"
    usages = [d.token_usage for d in deltas if d.token_usage]
    assert [(u.input_tokens, u.output_tokens) for u in usages] == [(9, 2)]


def test_saved_agent_reloads_with_a_custom_executor(tmp_path):
    class Executor:
        def send_tools(self, tools):
            pass

        def send_variables(self, variables):
            pass

    agent = CodeAgent(tools=[], model=DatabricksModel("system.ai.claude-sonnet-5", host=HOST))
    agent.save(tmp_path)
    saved = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert "Bearer" not in saved and "api_key" not in saved
    executor = Executor()
    loaded = CodeAgent.from_folder(tmp_path, executor=executor)
    assert isinstance(loaded.model, DatabricksModel) and loaded.model.host == HOST
    assert loaded.python_executor is executor


def test_supplied_workspace_client_is_tagged_once():
    from databricks_smolagents.telemetry import USER_AGENT_PRODUCT as PRODUCT

    workspace = _workspace()
    DatabricksModel("system.ai.claude-sonnet-5", workspace_client=workspace)
    DatabricksModel("system.ai.gpt-6-sol", workspace_client=workspace)
    assert [key for key, _ in workspace.config._user_agent_other_info] == [PRODUCT]


def test_construction_needs_no_credentials():
    model = DatabricksModel(
        "system.ai.claude-sonnet-5", host=HOST
    )  # e.g. from_dict, before any request
    assert model.host == HOST and model._workspace_client is None


def test_to_dict_does_not_sign_in():
    model = DatabricksModel("system.ai.claude-sonnet-5")  # no host, no client: nothing resolved yet
    assert "host" not in model.to_dict() and model._workspace_client is None
