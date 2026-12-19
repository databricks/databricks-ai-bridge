"""The Microsoft Agent Framework adapter: gateway client, history, messages, MCP, and tracing."""

import json
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest

pytest.importorskip(
    "agent_framework", reason="Requires databricks-agentbricks[microsoft-agent-framework]"
)

from agent_framework import Agent, AgentSession, Content, Message  # noqa: E402
from template_history_fixtures import SessionStoreTransport  # noqa: E402

from databricks_agentkit.microsoft_agent_framework import (  # noqa: E402
    mcp,
    messages,
    models,
    sessions,
)
from databricks_agentkit.runtime.auth import AuthError  # noqa: E402

HOST = "https://example.cloud.databricks.com"
SIGNATURE = "CAQSqwUKDAgBEAEYAiIEdGVzdA=="
REASONING = "The user greets me, so I greet them back."


def _reasoning(text: str, signature: str) -> dict[str, Any]:
    return {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": text, "signature": signature}],
    }


class Gateway:
    """Streams queued chat-completion deltas and records each request body."""

    def __init__(self) -> None:
        self.replies: list[list[dict[str, Any]]] = []
        self.requests: list[httpx.Request] = []

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        deltas = self.replies.pop(0)
        finish = "tool_calls" if any("tool_calls" in delta for delta in deltas) else "stop"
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
                        "finish_reason": finish if index == len(deltas) - 1 else None,
                    }
                ],
            }
            for index, delta in enumerate(deltas)
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


@pytest.fixture
def workspace():
    return SimpleNamespace(
        config=SimpleNamespace(host=HOST, authenticate=lambda: {"Authorization": "Bearer t0k"})
    )


@pytest.fixture
def gateway(monkeypatch, workspace):
    gateway = Gateway()

    class Client(httpx.AsyncClient):
        def __init__(self, **kwargs):
            super().__init__(transport=httpx.MockTransport(gateway), **kwargs)

    monkeypatch.setattr(models.httpx, "AsyncClient", Client)
    monkeypatch.setattr(models, "workspace_client", lambda: workspace)
    monkeypatch.delenv("AGENT_SESSION_STORE", raising=False)
    sessions._local_transcripts.clear()
    return gateway


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))

    def write(tools: str = "") -> None:
        (tmp_path / "agent.toml").write_text(
            'schema_version = 1\n\n[agent]\nframework = "microsoft-agent-framework"\n'
            f'server = "agentbricks"\n{tools}',
            encoding="utf-8",
        )

    write()
    return write


def _agent(model: str, session_id: str, *, tools=()) -> Any:
    return Agent(
        models.chat_client(model),
        "Be brief.",
        tools=list(tools),
        context_providers=[sessions.history_provider(session_id)],
    )


async def _drain(stream):
    async for _ in stream:
        pass
    return await stream.get_final_response()


async def _turn(agent: Agent, prompt: str, session_id: str):
    stream = agent.run(prompt, stream=True, session=AgentSession(session_id=session_id))
    updates = [update async for update in stream]
    return updates, await stream.get_final_response()


# ---- FR-2: gateway chat client and multi-turn history ------------------------------------------


@pytest.mark.asyncio
async def test_chat_client_calls_ai_gateway_with_workspace_auth(gateway, workspace):
    gateway.replies += [[{"role": "assistant", "content": "Hi Ada."}]]
    gateway.replies += [[{"role": "assistant", "content": "You are Ada."}]]
    agent = _agent("system.ai.gpt-5-4-mini", "s1")

    await _turn(agent, "I am Ada.", "s1")
    _, second = await _turn(agent, "Who am I?", "s1")

    assert second.text == "You are Ada."
    request = gateway.requests[0]
    assert str(request.url) == f"{HOST}/ai-gateway/mlflow/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer t0k"
    assert gateway.bodies()[0]["model"] == "system.ai.gpt-5-4-mini"
    # Turn 2 sends turn 1's exchange; other models' messages go out unchanged.
    sent = gateway.bodies()[1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[2]["content"] == "Hi Ada."


@pytest.mark.asyncio
async def test_claude_reasoning_stays_out_of_reply_and_goes_back_signed(gateway):
    gateway.replies.append(
        [
            {"role": "assistant", "content": [_reasoning("The user ", "")]},
            {"content": [_reasoning("greets me, so I greet them back.", "")]},
            {"content": [_reasoning("", SIGNATURE)]},
            {"content": [{"type": "text", "text": "Hello! "}]},
            {"content": "How can I help?"},
        ]
    )
    gateway.replies.append([{"role": "assistant", "content": "Fine."}])
    agent = _agent("system.ai.claude-sonnet-5-5", "claude")

    updates, response = await _turn(agent, "hi", "claude")

    assert response.text == "Hello! How can I help?"
    assert SIGNATURE not in "".join(update.text for update in updates)
    [reasoning] = [c for c in response.messages[-1].contents if c.type == "text_reasoning"]
    assert messages.reasoning_parts(reasoning) == [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": REASONING}]}
    ]

    await _turn(agent, "and you?", "claude")
    assistant = gateway.bodies()[1]["messages"][2]
    assert assistant["content"] == [
        _reasoning(REASONING, SIGNATURE),
        {"type": "text", "text": "Hello! How can I help?"},
    ]
    assert "reasoning_details" not in assistant


@pytest.mark.asyncio
async def test_claude_tool_call_turn_sends_reasoning_and_nonempty_content(gateway):
    from agent_framework import tool

    @tool
    def get_current_time() -> str:
        """Get the time."""
        return "12:00"

    call = {
        "index": 0,
        "id": "toolu_1",
        "type": "function",
        "function": {"name": "get_current_time", "arguments": "{}"},
    }
    gateway.replies.append(
        [
            {"role": "assistant", "content": [_reasoning("Look it up.", SIGNATURE)]},
            {"tool_calls": [call]},
        ]
    )
    gateway.replies.append([{"role": "assistant", "content": "It is noon."}])
    agent = _agent("system.ai.claude-opus-5-5", "tools", tools=[get_current_time])

    _, response = await _turn(agent, "time?", "tools")

    assert response.text == "It is noon."
    follow_up = gateway.bodies()[1]["messages"]
    assistant = next(m for m in follow_up if m.get("tool_calls"))
    assert assistant["content"] == [_reasoning("Look it up.", SIGNATURE)]
    assert assistant["tool_calls"][0]["id"] == "toolu_1"
    assert next(m for m in follow_up if m["role"] == "tool")["content"] == "12:00"


@pytest.mark.asyncio
async def test_gemini_signatures_and_repeated_call_ids_round_trip(gateway):
    from agent_framework import tool

    @tool
    def get_current_time() -> str:
        """Get the time."""
        return "12:00"

    def call(index: int, signature: str) -> dict[str, Any]:
        return {
            "index": index,
            "id": "get_current_time",
            "type": "function",
            "function": {"name": "get_current_time", "arguments": "{}"},
            "thoughtSignature": signature,
        }

    gateway.replies.append(
        [{"role": "assistant", "tool_calls": [call(0, "SIG_1"), call(1, "SIG_2")]}]
    )
    gateway.replies.append(
        [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Noon.", "thoughtSignature": "X"}],
            }
        ]
    )
    agent = _agent("system.ai.gemini-3-5-flash", "gemini", tools=[get_current_time])

    _, response = await _turn(agent, "time twice?", "gemini")

    assert response.text == "Noon."
    follow_up = gateway.bodies()[1]["messages"]
    assistant = next(m for m in follow_up if m.get("tool_calls"))
    assert [(c["id"], c["thoughtSignature"]) for c in assistant["tool_calls"]] == [
        ("get_current_time", "SIG_1"),
        ("get_current_time", "SIG_2"),
    ]
    assert [m["tool_call_id"] for m in follow_up if m["role"] == "tool"] == [
        "get_current_time",
        "get_current_time",
    ]


# ---- FR-3: Session Store history, read back for the chat app -----------------------------------


def test_history_provider_defaults_to_in_process(monkeypatch, manifest):
    monkeypatch.delenv("AGENT_SESSION_STORE", raising=False)
    assert isinstance(sessions.history_provider("s"), sessions.LocalHistoryProvider)


def test_history_provider_selects_bound_session_store(monkeypatch, manifest):
    monkeypatch.setenv("AGENT_SESSION_STORE", "my-sessions")
    monkeypatch.setattr(sessions, "SessionStoreClient", lambda *_: SessionStoreTransport())
    provider = sessions.history_provider("s", "alice")
    assert isinstance(provider, sessions.DatabricksHistoryProvider)


@pytest.mark.asyncio
async def test_databricks_history_provider_round_trips_messages():
    store = SessionStoreTransport()
    provider = sessions.DatabricksHistoryProvider("s1", "sessions", actor_id="alice", client=store)

    assert await provider.get_messages("s1") == []
    await provider.save_messages(
        "s1",
        [
            Message(role="user", contents=["hello"]),
            Message(role="assistant", contents=["hi"]),
        ],
    )
    # UI rows in the same session are not Agent Framework messages and are skipped.
    store.items["s1"].append({"role": "human_decision", "content": "Approved"})

    restored = await sessions.DatabricksHistoryProvider(
        "s1", "sessions", actor_id="alice", client=store
    ).get_messages("s1")
    assert [(m.role, m.text) for m in restored] == [("user", "hello"), ("assistant", "hi")]
    assert store.sessions["s1"].actor_id == "alice"


@pytest.mark.asyncio
async def test_read_history_lists_client_items(monkeypatch, manifest):
    from databricks_agentkit.microsoft_agent_framework import read_history

    monkeypatch.delenv("AGENT_SESSION_STORE", raising=False)
    sessions._local_transcripts["h"] = [
        Message(role="user", contents=["time?"]).to_dict(),
        Message(
            role="assistant",
            contents=[
                Content.from_function_call(call_id="c1", name="clock", arguments="{}"),
                Content.from_function_approval_request(
                    id="r1",
                    function_call=Content.from_function_call(call_id="c1", name="clock"),
                ),
            ],
        ).to_dict(),
        Message(
            role="tool", contents=[Content.from_function_result(call_id="c1", result="12")]
        ).to_dict(),
        Message(
            role="assistant",
            contents=[
                Content.from_text_reasoning(
                    protected_data=json.dumps([_reasoning("Hm.", SIGNATURE)])
                ),
                "Noon.",
            ],
        ).to_dict(),
    ]

    history = await read_history("h")

    assert [item["data"] for item in history["session_items"]] == [
        {"role": "user", "content": "time?"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "clock", "args": {}}]},
        {"role": "tool", "name": "clock", "content": "12"},
        {
            "role": "assistant",
            "content": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Hm."}]}
            ],
        },
        {"role": "assistant", "content": "Noon."},
    ]
    assert SIGNATURE not in json.dumps(history)
    assert history["interrupts"] == []


# ---- FR-4: agent.toml tools ---------------------------------------------------------------------


def test_mcp_tools_build_databricks_urls_auth_and_approval(manifest, monkeypatch, workspace):
    monkeypatch.setattr(mcp, "workspace_client", lambda: workspace)
    manifest(
        '\n[[tools]]\nid = "search"\nauth = "app"\nsource = { kind = "mcp", service = "you-com" }\n'
        '\n[[tools]]\nid = "fn"\nauth = "app"\n'
        'source = { kind = "uc_function", function = "main.tools.lookup" }\n'
        '\n[[tools]]\nid = "genie"\nauth = "app"\nsource = { kind = "genie_one" }\n'
    )

    tools: dict[str, Any] = {
        tool.name: tool for tool in mcp.mcp_tools(require_approval={"web_search"})
    }

    assert tools["search"].url == f"{HOST}/ai-gateway/mcp-services/you-com"
    assert tools["fn"].url == f"{HOST}/api/2.0/mcp/functions/main/tools/lookup"
    assert tools["genie"].url == f"{HOST}/api/2.0/mcp/genie"
    assert tools["search"].approval_mode == {
        "default": "never_require",
        "always_require_approval": ["web_search"],
    }
    assert tools["search"]._header_provider({})["Authorization"] == "Bearer t0k"
    assert not tools["search"].request_user


def test_mcp_tools_keep_extra_tools_and_skip_non_mcp_records(manifest, monkeypatch, workspace):
    monkeypatch.setattr(mcp, "workspace_client", lambda: workspace)
    manifest(
        '\n[[tools]]\nid = "sales"\nsource = { kind = "genie_agent", space_id = "'
        + "a" * 32
        + '" }\n'
    )
    extra = object()
    assert mcp.mcp_tools([extra]) == [extra]


@pytest.mark.asyncio
async def test_sandbox_tool_injects_protected_meta(manifest, monkeypatch, workspace):
    from agent_framework import MCPStreamableHTTPTool

    monkeypatch.setattr(mcp, "workspace_client", lambda: workspace)
    manifest(
        '\n[[tools]]\nid = "sandbox"\nauth = "app"\n'
        'source = { kind = "sandbox", service = "system.ai.sandbox" }\n'
    )
    [tool] = cast(list[Any], mcp.mcp_tools())
    assert tool.url == f"{HOST}/ai-gateway/mcp-services/system.ai.sandbox"
    calls = []

    async def fake_call(self, name, **kwargs):
        calls.append((name, kwargs))
        return []

    monkeypatch.setattr(MCPStreamableHTTPTool, "call_tool", fake_call)
    await tool.call_tool("run_python", code="1+1", _meta={"downscope": "caller"})

    [(name, kwargs)] = calls
    assert name == "run_python"
    assert kwargs["code"] == "1+1"
    assert kwargs["_meta"] == tool._protected_meta
    assert kwargs["_meta"]["downscope"] != "caller"


@pytest.mark.asyncio
async def test_request_user_mcp_failures_become_auth_errors(manifest, monkeypatch, workspace):
    from agent_framework import MCPStreamableHTTPTool
    from databricks.sdk.errors import PermissionDenied

    manifest(
        '\n[[tools]]\nid = "private"\nauth = "user"\nsource = { kind = "mcp", service = "x" }\n'
    )
    [tool] = cast(list[Any], mcp.mcp_tools(workspace_client_for=lambda mode: workspace))
    assert tool.request_user

    async def denied(self, *args, **kwargs):
        raise PermissionDenied("no")

    monkeypatch.setattr(MCPStreamableHTTPTool, "connect", denied)
    with pytest.raises(AuthError, match="permission denied") as connect_error:
        await tool.connect()
    assert connect_error.value.integration_id == "private"

    monkeypatch.setattr(MCPStreamableHTTPTool, "call_tool", denied)
    with pytest.raises(mcp.RequestUserFailure) as call_error:
        await tool.call_tool("search")
    assert call_error.value.auth_error.code == "MCP_PERMISSION_DENIED"

    structured = SimpleNamespace(isError=True, structuredContent={"error": {"code": 401}})
    with pytest.raises(mcp.RequestUserFailure) as result_error:
        tool._parse_request_user_result(structured)
    assert result_error.value.auth_error.code == "MCP_USER_AUTHORIZATION_INVALID"


def test_deployed_user_binding_without_resolver_fails_closed(manifest, monkeypatch):
    monkeypatch.setenv("DATABRICKS_APP_NAME", "agent-bricks-x")
    manifest(
        '\n[[tools]]\nid = "private"\nauth = "user"\nsource = { kind = "mcp", service = "x" }\n'
    )
    with pytest.raises(AuthError, match="request-user authorization"):
        mcp.mcp_tools()


# ---- FR-3: tracing ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tool_span_middleware_records_tool_span_under_active_trace(gateway, monkeypatch):
    import mlflow
    from agent_framework import tool

    from databricks_agentkit.microsoft_agent_framework import ToolSpanMiddleware

    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    from contextlib import contextmanager

    spans: dict[str, Any] = {}

    class Span:
        span_type: Any = None
        inputs: Any = None
        outputs: Any = None

        def set_inputs(self, value):
            self.inputs = value

        def set_outputs(self, value):
            self.outputs = value

    @contextmanager
    def start_span(name, span_type=None):
        span = spans[name] = Span()
        span.span_type = span_type
        yield span

    monkeypatch.setattr(mlflow, "get_current_active_span", lambda: object())
    monkeypatch.setattr(mlflow, "start_span", start_span)
    gateway.replies.append(
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
                    }
                ],
            }
        ]
    )
    gateway.replies.append([{"role": "assistant", "content": "3"}])
    agent = Agent(
        models.chat_client("system.ai.gpt-5-4-mini"), tools=[add], middleware=[ToolSpanMiddleware()]
    )

    assert (await _drain(agent.run("1+2?", stream=True))).text == "3"

    assert spans["add"].span_type == "TOOL"
    assert spans["add"].inputs == {"a": 1, "b": 2}
    assert "3" in json.dumps(spans["add"].outputs)


@pytest.mark.asyncio
async def test_tool_span_middleware_is_a_no_op_without_a_trace(gateway):
    from agent_framework import tool

    from databricks_agentkit.microsoft_agent_framework import ToolSpanMiddleware

    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    call = {
        "index": 0,
        "id": "c1",
        "type": "function",
        "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
    }
    gateway.replies += [[{"role": "assistant", "tool_calls": [call]}], [{"content": "3"}]]
    agent = Agent(
        models.chat_client("system.ai.gpt-5-4-mini"), tools=[add], middleware=[ToolSpanMiddleware()]
    )

    assert (await _drain(agent.run("1+2?", stream=True))).text == "3"


def test_configure_tracing_binds_openai_autolog(monkeypatch):
    import mlflow

    from databricks_agentkit.microsoft_agent_framework import configure_tracing

    bound = []
    monkeypatch.setattr(
        "databricks_agentkit.runtime.configure_tracing", lambda autolog: bound.append(autolog)
    )
    configure_tracing()
    assert bound == [mlflow.openai.autolog]


def test_public_surface_resolves_lazily():
    import databricks_agentkit.microsoft_agent_framework as adapter

    for name in adapter.__all__:
        assert getattr(adapter, name) is not None
    with pytest.raises(AttributeError):
        adapter.does_not_exist  # noqa: B018
