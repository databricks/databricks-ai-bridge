"""DatabricksSessionService (an ADK session service) over a fake Session Store REST API."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("google.adk", reason="Requires databricks-agentbricks[google-adk]")

from databricks.sdk.errors import NotFound  # noqa: E402
from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.events import Event, EventActions  # noqa: E402
from google.adk.models.base_llm import BaseLlm  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.adk.tools import FunctionTool  # noqa: E402
from google.genai import types  # noqa: E402
from google_adk_fixtures import (  # noqa: E402, F401
    CLAUDE_SIGNATURE,
    claude5_gateway,
    claude_reasoning,
    gateway,
)

import databricks_agentkit.google_adk.sessions as sessions  # noqa: E402
from databricks_agentkit.google_adk import chat_model  # noqa: E402
from databricks_agentkit.google_adk.events import (  # noqa: E402
    approval_message,
    pending_approvals,
)
from databricks_agentkit.google_adk.sessions import DatabricksSessionService  # noqa: E402
from databricks_agentkit.runtime.session_store_client import SessionStoreClient  # noqa: E402

_SESSIONS = "/api/2.0/agents/session-stores/store-a/sessions"


class _FakeSessionStoreApi:
    """Keeps sessions and their items in memory and answers the Session Store calls."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}

    def do(self, method: str, path: str, query: Any = None, body: Any = None) -> Any:
        if method == "POST" and path == _SESSIONS:
            session_id = query["session_id"]
            self.sessions[session_id] = {"actor_id": body["actor_id"], "items": []}
            return {"session_id": session_id, "actor_id": body["actor_id"]}
        session_id = path.removeprefix(f"{_SESSIONS}/").split("/")[0]
        session = self.sessions.get(session_id)
        if session is None:
            raise NotFound("no such session")
        if path.endswith(":append"):
            session["items"].extend(item["data"] for item in body["items"])
            return {}
        if path.endswith("/items"):
            return {
                "session_items": [
                    {"item_id": str(i), "data": data} for i, data in enumerate(session["items"])
                ]
            }
        return {"session_id": session_id, "actor_id": session["actor_id"]}


def _parts(event: Event) -> list[types.Part]:
    return (event.content.parts if event.content else None) or []


def _service(api: _FakeSessionStoreApi) -> DatabricksSessionService:
    """A fresh service over the same store, as a restarted process would build it."""
    client = SessionStoreClient(cast(Any, SimpleNamespace(api_client=api)))
    return DatabricksSessionService("store-a", client=client)


class _ScriptedModel(BaseLlm):
    model: str = "scripted"
    turns: list = []

    async def generate_content_async(self, llm_request, stream=False):
        yield LlmResponse(content=types.ModelContent(self.turns.pop(0)))


def _send_message(recipient: str) -> str:
    """Send a message."""
    return f"sent to {recipient}"


def _runner(service, model):
    agent = LlmAgent(
        name="agent",
        model=model,
        tools=[FunctionTool(_send_message, require_confirmation=True)],
        output_key="last_reply",
    )
    return Runner(app_name="agent", agent=agent, session_service=service, auto_create_session=True)


async def _turn(runner, message):
    return [
        event
        async for event in runner.run_async(user_id="alice", session_id="s-1", new_message=message)
    ]


@pytest.mark.asyncio
async def test_events_and_state_survive_a_new_service_instance():
    api = _FakeSessionStoreApi()
    model = _ScriptedModel(turns=[["Hi Ada."], ["You are Ada."]])

    await _turn(_runner(_service(api), model), types.UserContent("I am Ada."))
    await _turn(_runner(_service(api), model), types.UserContent("Who am I?"))

    assert api.sessions["s-1"]["actor_id"] == "alice"
    session = await _service(api).get_session(app_name="agent", user_id="alice", session_id="s-1")
    assert session is not None
    texts = [part.text for event in session.events for part in _parts(event)]
    assert texts == ["I am Ada.", "Hi Ada.", "Who am I?", "You are Ada."]
    # output_key state is rebuilt by replaying each event's state_delta.
    assert session.state == {"last_reply": "You are Ada."}


@pytest.mark.asyncio
async def test_a_paused_tool_call_survives_a_new_service_instance():
    api = _FakeSessionStoreApi()
    call = types.FunctionCall(id="call-1", name="_send_message", args={"recipient": "bob"})
    model = _ScriptedModel(turns=[[types.Part(function_call=call)], ["Sent."]])

    await _turn(_runner(_service(api), model), types.UserContent("Message bob"))

    restored = await _service(api).get_session(app_name="agent", user_id="alice", session_id="s-1")
    assert restored is not None
    pending = pending_approvals(restored.events)
    assert [(item["name"], item["call_id"]) for item in pending] == [("_send_message", "call-1")]

    events = await _turn(
        _runner(_service(api), model),
        approval_message(pending, {"decisions": [{"type": "approve", "call_id": "call-1"}]}),
    )

    responses = [
        response.response for event in events for response in event.get_function_responses()
    ]
    assert {"result": "sent to bob"} in responses
    done = await _service(api).get_session(app_name="agent", user_id="alice", session_id="s-1")
    assert done is not None
    assert pending_approvals(done.events) == []


def _get_current_time() -> str:
    """Return the current time."""
    return "12:00"


@pytest.mark.asyncio
async def test_replayed_tool_history_reaches_the_gateway_in_a_shape_it_accepts(gateway):
    # The gateway rejects a `name` on messages and tool_call arguments that aren't a JSON string.
    url, requests = gateway
    client = SimpleNamespace(
        config=SimpleNamespace(host=url, authenticate=lambda: {"Authorization": "Bearer t"})
    )
    api = _FakeSessionStoreApi()

    def runner():
        agent = LlmAgent(
            name="agent",
            model=chat_model("system.ai.claude-sonnet-5-5", workspace_client=cast(Any, client)),
            tools=[FunctionTool(_get_current_time)],
        )
        return Runner(
            app_name="agent", agent=agent, session_service=_service(api), auto_create_session=True
        )

    await _turn(runner(), types.UserContent("What time is it?"))
    await _turn(runner(), types.UserContent("And again?"))

    # Turn 1 calls the tool, then answers; turn 2 is rebuilt from the Session Store.
    assert len(requests) == 3
    replayed = requests[-1]["body"]["messages"]
    assert [m["role"] for m in replayed if m["role"] != "system"] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    for request in requests:
        for message in request["body"]["messages"]:
            assert "name" not in message, message
            for call in message.get("tool_calls") or []:
                assert isinstance(call["function"]["arguments"], str), call


@pytest.mark.asyncio
async def test_replayed_claude5_tool_turn_keeps_its_signed_reasoning(claude5_gateway):
    url, requests = claude5_gateway
    client = SimpleNamespace(
        config=SimpleNamespace(host=url, authenticate=lambda: {"Authorization": "Bearer t"})
    )
    api = _FakeSessionStoreApi()

    def runner():
        agent = LlmAgent(
            name="agent",
            model=chat_model("system.ai.claude-sonnet-5-5", workspace_client=cast(Any, client)),
            tools=[FunctionTool(_get_current_time)],
        )
        return Runner(
            app_name="agent", agent=agent, session_service=_service(api), auto_create_session=True
        )

    await _turn(runner(), types.UserContent("What time is it?"))
    await _turn(runner(), types.UserContent("And again?"))

    # Turn 2 is rebuilt from the Session Store: the signature survived storage.
    replayed = [m for m in requests[-1]["body"]["messages"] if m["role"] == "assistant"]
    assert [m["content"] for m in replayed] == [
        claude_reasoning("Check the clock.", CLAUDE_SIGNATURE),
        "It is noon.",
    ]
    assert all("reasoning_content" not in m for m in replayed)


@pytest.mark.asyncio
async def test_partial_events_and_temp_state_are_not_stored():
    api = _FakeSessionStoreApi()
    service = _service(api)
    session = await service.create_session(app_name="agent", user_id="alice", session_id="s-1")

    await service.append_event(
        session, Event(author="agent", partial=True, content=types.ModelContent("Hel"))
    )
    await service.append_event(
        session,
        Event(author="agent", actions=EventActions(state_delta={"temp:scratch": 1, "kept": 2})),
    )

    (stored,) = api.sessions["s-1"]["items"]
    assert stored["actions"]["stateDelta"] == {"kept": 2}
    # The live session still sees temp: state for the rest of the invocation.
    assert session.state == {"temp:scratch": 1, "kept": 2}


@pytest.mark.asyncio
async def test_initial_state_is_restored_and_foreign_items_are_skipped():
    api = _FakeSessionStoreApi()
    await _service(api).create_session(
        app_name="agent", user_id="alice", session_id="s-1", state={"plan": "pro"}
    )
    api.sessions["s-1"]["items"].append({"role": "user", "content": "written by another client"})
    api.sessions["s-1"]["items"].append("not an object")

    session = await _service(api).get_session(app_name="agent", user_id="alice", session_id="s-1")
    assert session is not None

    assert session.state == {"plan": "pro"}
    assert len(session.events) == 1


@pytest.mark.asyncio
async def test_missing_session_is_none_and_recent_events_are_limited():
    from google.adk.sessions.base_session_service import GetSessionConfig

    api = _FakeSessionStoreApi()
    service = _service(api)
    assert await service.get_session(app_name="agent", user_id="alice", session_id="s-1") is None

    session = await service.create_session(app_name="agent", user_id="alice", session_id="s-1")
    for text in ("one", "two", "three"):
        await service.append_event(session, Event(author="user", content=types.UserContent(text)))

    limited = await service.get_session(
        app_name="agent",
        user_id="alice",
        session_id="s-1",
        config=GetSessionConfig(num_recent_events=2),
    )
    assert limited is not None
    assert [_parts(event)[0].text for event in limited.events] == ["two", "three"]


def test_session_service_defaults_to_one_in_memory_service(monkeypatch):
    monkeypatch.delenv("AGENT_SESSION_STORE", raising=False)
    monkeypatch.setattr(sessions, "_local_service", None)

    first = sessions.session_service()

    assert isinstance(first, InMemorySessionService)
    assert sessions.session_service() is first


def test_session_service_uses_the_bound_store(monkeypatch):
    monkeypatch.setenv("AGENT_SESSION_STORE", "store-a")
    monkeypatch.setattr(
        sessions,
        "SessionStoreClient",
        lambda _client=None: SessionStoreClient(cast(Any, SimpleNamespace(api_client=None))),
    )

    service = sessions.session_service()

    assert isinstance(service, DatabricksSessionService)
    assert service._store_name == "store-a"
