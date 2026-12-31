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
# The gateway fixture patches httpx.AsyncClient; the MCP test server keeps the real one.
_AsyncClient = httpx.AsyncClient


def _reasoning(text: str, signature: str) -> dict[str, Any]:
    return {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": text, "signature": signature}],
    }


def _gateway_error(messages: list[dict[str, Any]]) -> str | None:
    """What AI Gateway (and Claude behind it) rejects in a chat-completions request.

    The gateway builds Claude's content blocks in the message's key order, so ``tool_calls`` before
    ``content`` puts the tool use first: reasoning then ends the message, and text after it makes
    Claude read the request as a prefill (both recorded against the real gateway).
    """
    turns = [message for message in messages if message["role"] != "system"]
    prefill = "This model does not support assistant message prefill."
    for index, message in enumerate(turns):
        if "name" in message:
            return f"messages.{index}.name: Extra inputs are not permitted"
        for call in message.get("tool_calls") or []:
            try:
                json.loads(call["function"]["arguments"])
            except (TypeError, ValueError):
                return "Param 'arguments' in the tool_calls function is not a valid JSON string."
        if message["role"] != "assistant":
            continue
        blocks: list[str | None] = []
        for key, value in message.items():
            if key == "content" and isinstance(value, list):
                blocks += [part.get("type") for part in value]
            elif key == "content" and isinstance(value, str) and value:
                blocks.append("text")
            elif key == "tool_calls":
                blocks += ["tool_use"] * len(value or [])
        if blocks and blocks[-1] == "reasoning":
            return (
                f"messages.{index}: The final block in an assistant message cannot be `thinking`."
            )
        if "tool_use" in blocks and blocks[-1] != "tool_use":
            return prefill
    if turns and turns[-1]["role"] == "assistant":
        return prefill
    return None


class Gateway:
    """Streams queued chat-completion deltas and records each request body.

    Rejects requests the way AI Gateway does (400). With ``finish_id``, each reply ends with a
    separate finishing chunk under a new id, as the gateway can send.
    """

    def __init__(self) -> None:
        self.replies: list[list[dict[str, Any]]] = []
        self.requests: list[httpx.Request] = []
        self.finish_id = False

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if error := _gateway_error(json.loads(request.content)["messages"]):
            return httpx.Response(400, json={"message": error})
        deltas = self.replies.pop(0)
        finish = "tool_calls" if any("tool_calls" in delta for delta in deltas) else "stop"
        reply_id = f"chunk-{len(self.requests)}"
        if not json.loads(request.content).get("stream"):
            # A complete reply: one message, its calls without streaming indexes.
            message = {k: v for delta in deltas for k, v in delta.items()}
            if "tool_calls" in message:
                message["tool_calls"] = [
                    {k: v for k, v in call.items() if k != "index"}
                    for call in message["tool_calls"]
                ]
            completion = {
                "id": reply_id,
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            }
            return httpx.Response(200, json=completion)
        finishes = [None] * len(deltas)
        if self.finish_id:
            deltas, finishes = [*deltas, {}], [*finishes, finish]
        else:
            finishes[-1] = finish
        chunks = [
            {
                "id": f"{reply_id}-end" if self.finish_id and finish_reason else reply_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
            for delta, finish_reason in zip(deltas, finishes, strict=True)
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
        name="Agent",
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
    # The gateway rejects the agent-name label Agent Framework adds to history messages.
    assert not [m for m in sent if "name" in m]


def test_llm_spans_keep_the_openai_completions_name(workspace):
    from databricks_agentkit.microsoft_agent_framework.models import gateway_client

    # MLflow's OpenAI autolog names LLM spans after the completions class.
    assert type(gateway_client(workspace).chat.completions).__name__ == "AsyncCompletions"


@pytest.mark.asyncio
async def test_no_argument_tool_call_goes_back_as_json_without_names(gateway):
    from agent_framework import tool

    @tool
    def get_current_time() -> str:
        """Get the time."""
        return "12:00"

    # Streamed no-argument calls arrive with empty arguments; the gateway needs a JSON string.
    call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_current_time", "arguments": ""},
    }
    gateway.replies.append([{"role": "assistant", "tool_calls": [call]}])
    gateway.replies.append([{"role": "assistant", "content": "It is noon."}])
    gateway.replies.append([{"role": "assistant", "content": "Noon."}])
    agent = _agent("system.ai.claude-sonnet-5-5", "no-args", tools=[get_current_time])

    _, response = await _turn(agent, "time?", "no-args")
    await _turn(agent, "again?", "no-args")

    assert response.text == "It is noon."
    for body in gateway.bodies()[1:]:
        assistant = next(m for m in body["messages"] if m.get("tool_calls"))
        assert assistant["tool_calls"][0]["function"]["arguments"] == "{}"
        assert not [m for m in body["messages"] if "name" in m]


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
async def test_claude_turn_with_two_tool_calls_keeps_each_reply_whole(gateway):
    from agent_framework import tool

    @tool
    def run_code(code: str) -> str:
        """Run code."""
        return "1267650600228229401496703205376"

    @tool
    def get_current_time() -> str:
        """Get the time."""
        return "12:00"

    def call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
        function = {"name": name, "arguments": arguments}
        return {"index": 1, "id": call_id, "type": "function", "function": function}

    # The finishing chunk (where the reply's reasoning is attached) arrives under a new id.
    gateway.finish_id = True
    gateway.replies += [
        [
            {"role": "assistant", "content": [_reasoning("Run it.", SIGNATURE)]},
            {"tool_calls": [call("toolu_1", "run_code", '{"code": "print(2**100)"}')]},
        ],
        [
            {"role": "assistant", "content": [_reasoning("Check the time.", SIGNATURE)]},
            {"tool_calls": [call("toolu_2", "get_current_time", "")]},
        ],
        [{"role": "assistant", "content": "1267650600228229401496703205376"}],
    ]
    agent = _agent("system.ai.claude-sonnet-5-5", "two-calls", tools=[run_code, get_current_time])

    _, response = await _turn(agent, "2**100?", "two-calls")

    assert response.text == "1267650600228229401496703205376"
    last = gateway.bodies()[-1]["messages"]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert [m["content"][0]["summary"][0]["text"] for m in last if m["role"] == "assistant"] == [
        "Run it.",
        "Check the time.",
    ]
    assert [m["tool_calls"][0]["id"] for m in last if m["role"] == "assistant"] == [
        "toolu_1",
        "toolu_2",
    ]


@pytest.mark.asyncio
async def test_claude_tool_rounds_send_content_before_tool_calls(gateway):
    """The walkthrough's failing turn: a web search, then a reasoning reply with a no-arg call."""
    from agent_framework import tool

    @tool
    def web_search(query: str) -> str:
        """Search the web."""
        return "Python 3.15.3"

    @tool
    def get_current_time() -> str:
        """Get the time."""
        return "2026-12-19T21:56:56"

    def call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
        function = {"name": name, "arguments": arguments}
        return {"index": 0, "id": call_id, "type": "function", "function": function}

    gateway.replies += [
        [{"role": "assistant", "tool_calls": [call("toolu_1", "web_search", '{"query": "py"}')]}],
        [
            {"role": "assistant", "content": [_reasoning("", SIGNATURE)]},
            {"tool_calls": [call("toolu_2", "get_current_time", "")]},
        ],
        [{"role": "assistant", "content": "Python 3.15.3 is the latest."}],
        [{"role": "assistant", "content": "Twice."}],
    ]
    agent = _agent("system.ai.claude-sonnet-5-5", "rounds", tools=[web_search, get_current_time])

    _, response = await _turn(agent, "Latest Python?", "rounds")
    # The next turn replays the saved transcript, tool rounds included.
    _, again = await _turn(agent, "How many tools did you call?", "rounds")

    assert (response.text, again.text) == ("Python 3.15.3 is the latest.", "Twice.")
    for body in gateway.bodies()[1:]:
        for message in body["messages"]:
            if message.get("tool_calls"):
                assert list(message)[:2] == ["role", "content"]
    replayed = gateway.bodies()[-1]["messages"]
    assert [m["role"] for m in replayed] == [
        *("system", "user", "assistant", "tool", "assistant", "tool", "assistant", "user")
    ]
    assert replayed[4]["content"] == [_reasoning("", SIGNATURE)]


@pytest.mark.asyncio
async def test_saved_split_replies_replay_as_one_message(gateway):
    call = Content.from_function_call(call_id="toolu_1", name="get_current_time", arguments={})
    reasoning = json.dumps([_reasoning("Look it up.", SIGNATURE)])
    sessions._local_transcripts["split"] = [
        message.to_dict()
        for message in [
            Message(role="user", contents=["time?"]),
            Message(role="assistant", contents=[call]),
            # A reply saved in two parts, and a reasoning-only reply with no answer.
            Message(
                role="assistant", contents=[Content.from_text_reasoning(protected_data=reasoning)]
            ),
            Message(
                role="tool", contents=[Content.from_function_result("toolu_1", result="12:00")]
            ),
            Message(
                role="assistant", contents=[Content.from_text_reasoning(protected_data=reasoning)]
            ),
            Message(role="user", contents=["and now?"]),
        ]
    ]
    gateway.replies.append([{"role": "assistant", "content": "Still noon."}])
    agent = _agent("system.ai.claude-sonnet-5-5", "split")

    _, response = await _turn(agent, "thanks", "split")

    assert response.text == "Still noon."
    sent = gateway.bodies()[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "user", "user"]
    assert sent[2]["content"] == [_reasoning("Look it up.", SIGNATURE)]
    assert sent[2]["tool_calls"][0]["id"] == "toolu_1"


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


@pytest.mark.asyncio
async def test_gemini_non_streamed_parallel_calls_keep_their_own_ids_and_signatures(gateway):
    from agent_framework import tool

    @tool
    def get_current_time() -> str:
        """Get the time."""
        return "12:00"

    def call(signature: str) -> dict[str, Any]:
        return {
            "id": "get_current_time",
            "type": "function",
            "function": {"name": "get_current_time", "arguments": "{}"},
            "thoughtSignature": signature,
        }

    gateway.replies.append([{"role": "assistant", "tool_calls": [call("SIG_A"), call("SIG_B")]}])
    gateway.replies.append([{"role": "assistant", "content": "Noon."}])
    agent = _agent("system.ai.gemini-3-5-flash", "gemini-complete", tools=[get_current_time])

    response = await agent.run("time twice?", session=AgentSession(session_id="gemini-complete"))

    assert response.text == "Noon."
    assert not gateway.bodies()[0].get("stream")
    follow_up = gateway.bodies()[1]["messages"]
    assistant = next(m for m in follow_up if m.get("tool_calls"))
    # Each call keeps its own signature (not both concatenated onto each).
    assert [c["thoughtSignature"] for c in assistant["tool_calls"]] == ["SIG_A", "SIG_B"]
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


def test_streamed_reply_items_put_reasoning_and_text_before_the_tool_call():
    # A streamed reply stores text, then the tool call, then the reasoning from the final chunk.
    reply = Message(
        role="assistant",
        contents=[
            "Let me check.",
            Content.from_function_call(call_id="c1", name="clock", arguments="{}"),
            Content.from_text_reasoning(protected_data=json.dumps([_reasoning("Hm.", SIGNATURE)])),
        ],
    )

    assert messages.message_items(reply) == [
        {
            "role": "assistant",
            "content": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Hm."}]}
            ],
        },
        {"role": "assistant", "content": "Let me check."},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "clock", "args": {}}]},
    ]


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


@pytest.fixture
def mcp_server(monkeypatch):
    """An in-process mcp 1.x streamable-HTTP server; records each call's arguments and _meta.

    Tests serve it with ``async with mcp_server.session_manager.run():``.
    """
    from mcp.server.fastmcp import Context, FastMCP
    from mcp.server.transport_security import TransportSecuritySettings

    server = FastMCP(
        "test",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    server.calls = []  # type: ignore[attr-defined]
    server.headers = []  # type: ignore[attr-defined]

    def record(name: str, arguments: dict[str, Any], ctx: Context) -> None:
        meta = ctx.request_context.meta
        server.calls.append(  # type: ignore[attr-defined]
            (name, arguments, meta.model_dump(exclude_none=True) if meta else None)
        )

    @server.tool(name="run_python", description="Run Python code.")
    def run_python(code: str, ctx: Context) -> str:
        record("run_python", {"code": code}, ctx)
        return "2"

    @server.tool(name="send_message", description="Send a message.")
    def send_message(text: str, ctx: Context) -> str:
        record("send_message", {"text": text}, ctx)
        return "sent"

    mcp_app = server.streamable_http_app()

    async def app(scope, receive, send):
        # Serve every Databricks MCP URL from the one test server.
        if scope["type"] == "http":
            scope = {**scope, "path": "/mcp", "raw_path": b"/mcp"}
        await mcp_app(scope, receive, send)

    def http_client(auth: httpx.Auth) -> httpx.AsyncClient:
        async def capture(request: httpx.Request) -> None:
            server.headers.append(dict(request.headers))  # type: ignore[attr-defined]

        return _AsyncClient(
            transport=httpx.ASGITransport(app=app),
            auth=auth,
            event_hooks={"request": [capture]},
        )

    monkeypatch.setattr(mcp, "_http_client", http_client)
    return server


def _sandbox_manifest(manifest, auth: str = "app") -> None:
    manifest(
        f'\n[[tools]]\nid = "sandbox"\nauth = "{auth}"\n'
        'source = { kind = "sandbox", service = "system.ai.sandbox" }\n'
    )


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
    assert tools["search"].require_approval == {"web_search"}
    signed = next(tools["search"]._auth.auth_flow(httpx.Request("POST", tools["search"].url)))
    assert signed.headers["Authorization"] == "Bearer t0k"
    assert not tools["search"].request_user
    assert tools["search"]._protected_meta is None


def test_mcp_tools_keep_extra_tools_and_skip_non_mcp_records(manifest, monkeypatch, workspace):
    monkeypatch.setattr(mcp, "workspace_client", lambda: workspace)
    manifest(
        '\n[[tools]]\nid = "sales"\nsource = { kind = "genie_agent", space_id = "'
        + "a" * 32
        + '" }\n'
    )
    extra = cast(Any, object())
    assert mcp.mcp_tools([extra]) == [extra]


@pytest.mark.asyncio
async def test_mcp_tool_lists_server_tools_as_signed_function_tools(
    manifest, monkeypatch, workspace, mcp_server
):
    from agent_framework import FunctionTool

    monkeypatch.setattr(mcp, "workspace_client", lambda: workspace)
    manifest('\n[[tools]]\nid = "svc"\nauth = "app"\nsource = { kind = "mcp", service = "svc" }\n')
    [server] = mcp.mcp_tools()

    async with mcp_server.session_manager.run(), server:
        functions = {function.name: function for function in server.functions}
        assert set(functions) == {"run_python", "send_message"}
        assert all(isinstance(function, FunctionTool) for function in functions.values())
        assert functions["run_python"].description == "Run Python code."
        assert "code" in functions["run_python"].parameters()["properties"]
        [result] = await functions["run_python"].invoke(arguments={"code": "1+1"})
        assert result.text == "2"

    assert mcp_server.calls == [("run_python", {"code": "1+1"}, None)]
    assert all(headers["authorization"] == "Bearer t0k" for headers in mcp_server.headers)
    assert server._session is None


@pytest.mark.asyncio
async def test_sandbox_tool_merges_protected_meta_into_every_call(
    manifest, monkeypatch, workspace, mcp_server
):
    monkeypatch.setattr(mcp, "workspace_client", lambda: workspace)
    _sandbox_manifest(manifest)
    [tool] = mcp.mcp_tools()
    assert tool.url == f"{HOST}/ai-gateway/mcp-services/system.ai.sandbox"
    protected = cast(dict[str, Any], tool._protected_meta)
    assert set(protected) == {"downscope", "databricks_access_token_included"}

    async with mcp_server.session_manager.run(), tool:
        [run_python] = [f for f in tool.functions if f.name == "run_python"]
        await run_python.invoke(arguments={"code": "1+1"})
        await tool.call_tool("run_python", {"code": "2+2"}, meta={"downscope": "x", "trace": "t"})

    [(_, _, first), (_, _, second)] = mcp_server.calls
    assert first == protected
    # Caller _meta is kept, but the manifest's policy wins over it.
    assert second == {**protected, "trace": "t"}
    assert second["downscope"] != "x"


@pytest.mark.asyncio
async def test_require_approval_gates_only_named_mcp_tools(
    gateway, manifest, monkeypatch, workspace, mcp_server
):
    monkeypatch.setattr(mcp, "workspace_client", lambda: workspace)
    _sandbox_manifest(manifest)
    [tool] = mcp.mcp_tools(require_approval={"send_message"})

    def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "tool_calls": [
                {
                    "index": 0,
                    "id": f"call_{name}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ]
        }

    async with mcp_server.session_manager.run(), tool:
        modes = {function.name: function.approval_mode for function in tool.functions}
        assert modes == {"run_python": "never_require", "send_message": "always_require"}

        gateway.replies.append([{"role": "assistant"}, call("run_python", {"code": "1+1"})])
        gateway.replies.append([{"role": "assistant", "content": "It is 2."}])
        agent = _agent("system.ai.gpt-5-5", "ungated", tools=tool.functions)
        _, response = await _turn(agent, "1+1?", "ungated")
        assert response.text == "It is 2."
        assert not response.user_input_requests

        gateway.replies.append([{"role": "assistant"}, call("send_message", {"text": "hi"})])
        agent = _agent("system.ai.gpt-5-5", "gated", tools=tool.functions)
        _, response = await _turn(agent, "say hi", "gated")

    [request] = response.user_input_requests
    assert request.function_call.name == "send_message"
    # The gated call paused before reaching the server.
    assert [name for name, _, _ in mcp_server.calls] == ["run_python"]


class _FailingSession:
    def __init__(self, result: Any = None, error: BaseException | None = None) -> None:
        self.result, self.error = result, error

    async def call_tool(self, *args: Any, **kwargs: Any) -> Any:
        if self.error is not None:
            raise self.error
        return self.result


@pytest.mark.asyncio
async def test_request_user_mcp_failures_become_auth_errors(manifest, monkeypatch, workspace):
    from contextlib import asynccontextmanager

    from databricks.sdk.errors import PermissionDenied

    manifest(
        '\n[[tools]]\nid = "private"\nauth = "user"\nsource = { kind = "mcp", service = "x" }\n'
    )
    [tool] = mcp.mcp_tools(workspace_client_for=lambda mode: workspace)
    assert tool.request_user

    @asynccontextmanager
    async def denied(*args, **kwargs):
        raise PermissionDenied("no")
        yield

    monkeypatch.setattr(mcp, "streamable_http_client", denied)
    with pytest.raises(AuthError, match="permission denied") as connect_error:
        await tool.connect()
    assert connect_error.value.integration_id == "private"

    tool._session = cast(Any, _FailingSession(error=PermissionDenied("no")))
    with pytest.raises(mcp.RequestUserFailure) as call_error:
        await tool.call_tool("search", {})
    assert call_error.value.auth_error.code == "MCP_PERMISSION_DENIED"

    structured = SimpleNamespace(
        isError=True, content=[], structuredContent={"error": {"code": 401}}
    )
    tool._session = cast(Any, _FailingSession(result=structured))
    with pytest.raises(mcp.RequestUserFailure) as result_error:
        await tool.call_tool("search", {})
    assert result_error.value.auth_error.code == "MCP_USER_AUTHORIZATION_INVALID"


@pytest.mark.asyncio
async def test_app_mcp_tool_errors_reach_the_model_as_text(manifest, monkeypatch, workspace):
    from mcp.types import CallToolResult, TextContent

    monkeypatch.setattr(mcp, "workspace_client", lambda: workspace)
    manifest('\n[[tools]]\nid = "svc"\nauth = "app"\nsource = { kind = "mcp", service = "svc" }\n')
    [tool] = mcp.mcp_tools()
    failed = CallToolResult(isError=True, content=[TextContent(type="text", text="bad input")])
    tool._session = cast(Any, _FailingSession(result=failed))

    assert await tool.call_tool("search", {}) == "Error: bad input"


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
