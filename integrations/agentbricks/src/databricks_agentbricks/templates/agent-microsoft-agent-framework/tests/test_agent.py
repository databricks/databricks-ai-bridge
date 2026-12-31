import json
import os
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
import pytest
from agent.agent import REQUIRE_APPROVAL, run_agent
from agent.tools import all_tools

import databricks_agentkit.microsoft_agent_framework.models as models
import databricks_agentkit.microsoft_agent_framework.sessions as sessions


class Gateway:
    """AI Gateway stand-in: replays streamed chat-completion replies and records requests."""

    def __init__(self):
        self.replies: list[list[dict[str, Any]]] = []
        self.requests: list[httpx.Request] = []

    def text(self, text: str) -> None:
        self.replies.append([{"role": "assistant", "content": text}])

    def call(self, name: str, args: dict[str, Any], call_id: str = "call_1") -> None:
        self.replies.append(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            ]
        )

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        deltas = self.replies.pop(0)
        chunks = [
            {
                "id": f"chunk-{len(self.requests)}",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": (
                            ("tool_calls" if "tool_calls" in str(deltas) else "stop")
                            if index == len(deltas) - 1
                            else None
                        ),
                    }
                ],
            }
            for index, delta in enumerate(deltas)
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    import agent.agent as agent_module

    gateway = Gateway()
    workspace = SimpleNamespace(
        config=SimpleNamespace(
            host="https://example.cloud.databricks.com",
            authenticate=lambda: {"Authorization": "Bearer workspace-token"},
        )
    )
    monkeypatch.setattr(models, "workspace_client", lambda: workspace)

    class GatewayClient(httpx.AsyncClient):
        def __init__(self, **kwargs):
            super().__init__(transport=httpx.MockTransport(gateway), **kwargs)

    monkeypatch.setattr(models.httpx, "AsyncClient", GatewayClient)
    (tmp_path / "agent.toml").write_text(
        'schema_version = 1\n\n[agent]\nframework = "microsoft-agent-framework"\n'
        'server = "agentbricks"\n'
    )
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("AGENT_SESSION_STORE", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_STORE", raising=False)
    monkeypatch.setattr(agent_module, "_pending_runs", {})
    agent_module._chat_client.cache_clear()
    sessions._local_transcripts.clear()
    yield gateway
    agent_module._chat_client.cache_clear()


async def _turn(prompt: str | None, session_id: str, **kwargs) -> Any:
    messages = [{"role": "user", "content": prompt}] if prompt else []
    async with run_agent(messages, session_id=session_id, **kwargs) as stream:
        async for _ in stream:
            pass
        return await stream.get_final_response()


def test_tools_autoregister():
    names = {tool.name for tool in all_tools()}
    assert {"get_current_time", "send_message"} <= names


def test_gated_tool_needs_approval():
    tools = {tool.name: tool for tool in all_tools()}
    assert tools["send_message"].approval_mode == "always_require"
    assert tools["get_current_time"].approval_mode != "always_require"
    assert "send_message" in REQUIRE_APPROVAL


def test_configure_raises_clear_error_without_auth(monkeypatch):
    import agent.agent as agent_module

    def broken():
        raise ValueError("no profile")

    monkeypatch.setattr(agent_module, "workspace_client", broken)
    with pytest.raises(RuntimeError, match="Databricks auth is not configured"):
        agent_module.configure()


async def test_multi_turn_chat_uses_gateway_with_workspace_auth(gateway):
    gateway.text("Nice to meet you, Ada.")
    gateway.text("Your name is Ada.")
    session = str(uuid4())

    first = await _turn("My name is Ada.", session)
    second = await _turn("What is my name?", session)

    assert first.text == "Nice to meet you, Ada."
    assert second.text == "Your name is Ada."
    request = gateway.requests[0]
    assert str(request.url) == (
        "https://example.cloud.databricks.com/ai-gateway/mlflow/v1/chat/completions"
    )
    assert request.headers["Authorization"] == "Bearer workspace-token"
    assert gateway.bodies()[0]["model"] == "system.ai.claude-sonnet-5-5"
    # Turn 2 sees turn 1.
    contents = [message.get("content") for message in gateway.bodies()[1]["messages"]]
    assert "My name is Ada." in contents
    assert "Nice to meet you, Ada." in contents


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_approval_pauses_then_resumes_once(gateway, decision):
    session = str(uuid4())
    gateway.call("send_message", {"recipient": "bob", "body": "hi"})
    paused = await _turn("Tell bob hi", session)
    [request] = paused.user_input_requests
    assert request.function_call.name == "send_message"

    gateway.text("Done.")
    resume = {"decisions": [{"type": decision, "call_id": request.function_call.call_id}]}
    resumed = await _turn(None, session, resume=resume)

    assert resumed.text == "Done."
    tool_reply = next(
        message for message in gateway.bodies()[-1]["messages"] if message["role"] == "tool"
    )
    if decision == "approve":
        assert tool_reply["content"] == "Message sent to bob: hi"
    else:
        assert "Message sent" not in tool_reply["content"]
    # The accepted approval can't be replayed.
    with pytest.raises(RuntimeError, match="already accepted"):
        await _turn(None, session, resume=resume)


async def test_new_turn_is_refused_while_an_approval_is_pending(gateway):
    session = str(uuid4())
    gateway.call("send_message", {"recipient": "bob", "body": "hi"})
    await _turn("Tell bob hi", session)
    with pytest.raises(ValueError, match="Resolve the pending approval"):
        await _turn("Something else", session)


async def test_invalid_decision_does_not_consume_the_pause(gateway):
    from databricks_agentkit.runtime.auth import AuthError

    session = str(uuid4())
    gateway.call("send_message", {"recipient": "bob", "body": "hi"})
    paused = await _turn("Tell bob hi", session)
    with pytest.raises(AuthError, match="mismatched"):
        await _turn(None, session, resume={"decisions": [{"type": "approve", "call_id": "x"}]})
    gateway.text("Done.")
    call_id = paused.user_input_requests[0].function_call.call_id
    resumed = await _turn(
        None, session, resume={"decisions": [{"type": "approve", "call_id": call_id}]}
    )
    assert resumed.text == "Done."


async def test_adapter_emits_interrupt_and_tool_messages(gateway):
    from runtime import adapter

    events = []

    async def emit(event):
        events.append(event)

    context = SimpleNamespace(
        session_id=str(uuid4()), invocation_id=str(uuid4()), attempt=1, emit=emit
    )
    gateway.call("get_current_time", {})
    gateway.call("send_message", {"recipient": "bob", "body": "hi"}, call_id="call_2")
    result = await adapter.invoke({"messages": [{"role": "user", "content": "go"}]}, context)

    assert result["status"] == "interrupted"
    interrupt = result["output"][-1]
    assert interrupt["type"] == "interrupt"
    assert interrupt["value"]["action_requests"] == [
        {"name": "send_message", "args": {"recipient": "bob", "body": "hi"}, "call_id": "call_2"}
    ]
    messages = [event["message"] for event in events if event["type"] == "message"]
    assert messages[0]["tool_calls"] == [{"name": "get_current_time", "args": {}}]
    assert messages[1]["role"] == "tool" and messages[1]["name"] == "get_current_time"

    gateway.text("Sent.")
    resumed = await adapter.invoke(
        {"resume": {"decisions": [{"type": "approve", "call_id": "call_2"}]}},
        SimpleNamespace(
            session_id=context.session_id, invocation_id=str(uuid4()), attempt=1, emit=emit
        ),
    )
    assert resumed["status"] == "completed"
    assert resumed["output"][-1] == {"role": "assistant", "content": "Sent."}
    deltas = [event["content"] for event in events if event["type"] == "delta"]
    assert deltas == ["Sent."]


async def test_text_around_a_tool_call_shows_once_in_order_live_and_after_reload(gateway):
    from runtime import adapter

    from databricks_agentkit.microsoft_agent_framework import read_history

    events = []

    async def emit(event):
        events.append(event)

    context = SimpleNamespace(
        session_id=str(uuid4()), invocation_id=str(uuid4()), attempt=1, emit=emit
    )
    # Claude's reply: reasoning, text, then a tool call; its reasoning lands on the finishing chunk.
    reasoning = {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "Check the clock.", "signature": "sig"}],
    }
    gateway.replies.append(
        [
            {"role": "assistant", "content": [reasoning]},
            {"content": "Let me check the time."},
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_current_time", "arguments": "{}"},
                    }
                ]
            },
        ]
    )
    gateway.text("It is noon.")
    await adapter.invoke({"messages": [{"role": "user", "content": "time?"}]}, context)

    def shown(items):
        # What the chat shows, in order: answer text, tool requests, and tool results.
        rows = []
        for item in items:
            if item.get("tool_calls"):
                rows.append(("call", item["tool_calls"][0]["name"]))
            elif item["role"] == "tool":
                rows.append(("result", item["name"]))
            elif isinstance(item.get("content"), str) and item["content"]:
                rows.append((item["role"], item["content"]))
        return rows

    expected = [
        ("assistant", "Let me check the time."),
        ("call", "get_current_time"),
        ("result", "get_current_time"),
        ("assistant", "It is noon."),
    ]
    live = [event for event in events if event["type"] in ("delta", "message")]
    messages = [event["message"] for event in live if event["type"] == "message"]
    assert shown(messages) == expected
    # The first reply's text streams, then its message event closes that draft before the call.
    first_call = next(i for i, event in enumerate(live) if event.get("message", {}).get("tool_calls"))
    assert [event["content"] for event in live[:first_call] if event["type"] == "delta"] == [
        "Let me check the time."
    ]

    history = await read_history(context.session_id)
    assert shown([item["data"] for item in history["session_items"]]) == [
        ("user", "time?"),
        *expected,
    ]


async def test_recovery_marks_replayed_input(gateway):
    from runtime import adapter

    async def emit(_event):
        pass

    gateway.text("Recovered.")
    context = SimpleNamespace(
        session_id=str(uuid4()), invocation_id=str(uuid4()), attempt=2, emit=emit
    )
    result = await adapter.recover({"messages": [{"role": "user", "content": "hi"}]}, context)

    assert result["status"] == "completed"
    sent = gateway.bodies()[0]["messages"]
    assert any("recovery attempt" in str(message.get("content")) for message in sent)


async def test_connected_mcp_server_functions_reach_the_agent(gateway, monkeypatch):
    import agent.agent as agent_module
    from agent_framework import FunctionTool

    calls = []

    async def lookup(**arguments):
        calls.append(arguments)
        return "42"

    class Server:
        name = "svc"
        request_user = False
        functions = [
            FunctionTool(
                name="lookup",
                description="Look up a value.",
                func=lookup,
                input_model={"type": "object", "properties": {"key": {"type": "string"}}},
            )
        ]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(agent_module, "mcp_tools", lambda *args, **kwargs: [Server()])
    gateway.call("lookup", {"key": "answer"})
    gateway.text("It is 42.")
    response = await _turn("look up answer", str(uuid4()))

    assert response.text == "It is 42."
    assert calls == [{"key": "answer"}]
    offered = {tool["function"]["name"] for tool in gateway.bodies()[0]["tools"]}
    assert "lookup" in offered


async def test_unavailable_mcp_server_is_omitted(gateway, monkeypatch):
    import agent.agent as agent_module

    class Broken:
        name = "broken"
        request_user = False

        async def __aenter__(self):
            raise ConnectionError("down")

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(agent_module, "mcp_tools", lambda *args, **kwargs: [Broken()])
    gateway.text("Still here.")
    response = await _turn("hi", str(uuid4()))
    assert response.text == "Still here."


async def test_request_user_mcp_failure_propagates(gateway, monkeypatch):
    import agent.agent as agent_module

    from databricks_agentkit.runtime.auth import AuthError

    class Denied:
        name = "private"
        request_user = True

        async def __aenter__(self):
            raise AuthError("MCP_PERMISSION_DENIED", "MCP permission denied.", 403, "private")

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(agent_module, "mcp_tools", lambda *args, **kwargs: [Denied()])
    with pytest.raises(AuthError, match="permission denied"):
        await _turn("hi", str(uuid4()))


def _has_workspace_auth() -> bool:
    return bool(os.getenv("DATABRICKS_CONFIG_PROFILE") or os.getenv("DATABRICKS_HOST"))


@pytest.mark.skipif(not _has_workspace_auth(), reason="needs Databricks auth")
async def test_agent_responds_end_to_end():
    response = await _turn("Reply with the word pong.", str(uuid4()))
    assert response.text
