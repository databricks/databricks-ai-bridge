"""Read template history through real checkpoints, without live tool discovery."""

import asyncio
import importlib
import importlib.util
from contextlib import nullcontext
from typing import Any, cast
from uuid import uuid4

import httpx
import pytest
from template_fixtures import TEMPLATES, forget_template, import_template
from template_history_fixtures import SessionStoreTransport


@pytest.fixture(params=["memory", "managed"])
def template(request, monkeypatch):
    for dependency in ("databricks_langchain", "langgraph", "langchain", "langchain_mcp_adapters"):
        pytest.importorskip(dependency, reason="Requires databricks-agentbricks[langgraph]")
    from langgraph.checkpoint.memory import InMemorySaver

    from databricks_agentkit.langgraph import session_store

    adapter, agent = import_template(monkeypatch, TEMPLATES / "agent-langgraph")
    spec = importlib.util.spec_from_file_location(
        "history_ui", TEMPLATES / "ui/agent-langgraph/runtime/ui.py"
    )
    assert spec and spec.loader
    ui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    saver = (
        InMemorySaver()
        if request.param == "memory"
        else session_store.DatabricksSessionStoreSaver("test", client=SessionStoreTransport())
    )
    monkeypatch.setattr(session_store, "checkpointer", lambda: saver)
    monkeypatch.setattr(agent, "checkpointer", lambda: saver)
    monkeypatch.setattr(agent, "start_trace", lambda **_kwargs: nullcontext())

    async def unavailable(*_args, **_kwargs):
        from databricks_agentkit.runtime.auth import AuthError

        raise AuthError(
            "MCP_USER_AUTHORIZATION_MISSING", "Live tools must not initialize for history"
        )

    monkeypatch.setattr(agent, "create_agent_graph", unavailable)
    yield ui, agent, adapter, saver
    forget_template()


def graph_builder():
    from langgraph.graph import MessagesState, StateGraph

    return StateGraph(cast(Any, MessagesState))


@pytest.mark.asyncio
async def test_history_reads_completed_messages_without_live_tools(template):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langgraph.graph import END, START

    from databricks_agentkit.langgraph import read_history, thread_config

    ui, _agent, _adapter, saver = template

    def answer(_state):
        return {
            "messages": [
                AIMessage(
                    content="", id="call", tool_calls=[{"name": "lookup", "args": {}, "id": "t"}]
                ),
                ToolMessage(content="71", tool_call_id="t", id="result"),
                AIMessage(content="The total is 71.", id="answer"),
            ]
        }

    builder = graph_builder()
    builder.add_node("answer", answer)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    graph = builder.compile(checkpointer=saver)
    config = thread_config("conversation", "alice")
    await graph.ainvoke(
        {"messages": [HumanMessage(content="Find the total.", id="prompt")]}, config
    )
    expected = await graph.aget_state(config)
    result = await read_history("conversation", "alice")
    assert [item["data"] for item in result["session_items"]] == [
        message.model_dump() for message in expected.values["messages"]
    ]
    assert result["interrupts"] == []
    assert (await read_history("unused", "alice"))["session_items"] == []


@pytest.mark.asyncio
async def test_history_reduces_pending_writes_and_preserves_interrupts(template):
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.graph import END, START
    from langgraph.types import interrupt

    from databricks_agentkit.langgraph import read_history, thread_config

    ui, _agent, _adapter, saver = template
    executions = []

    def revise(_state):
        executions.append("revise")
        return {"messages": [AIMessage(content="revised answer", id="answer")]}

    def approve(_state):
        executions.append("approve")
        interrupt({"action_requests": [{"name": "send_message", "args": {"text": "hello"}}]})
        raise AssertionError("History must not resume approvals")

    builder = graph_builder()
    builder.add_node("revise", revise)
    builder.add_node("approve", approve)
    builder.add_edge(START, "revise")
    builder.add_edge(START, "approve")
    builder.add_edge("revise", END)
    builder.add_edge("approve", END)
    graph = builder.compile(checkpointer=saver)
    config = thread_config("conversation", "alice")
    await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content="hello", id="prompt"),
                AIMessage(content="draft", id="answer"),
            ]
        },
        config,
    )
    saved = await saver.aget_tuple(config)
    assert saved and any(channel == "messages" for _, channel, _ in saved.pending_writes)
    expected = await graph.aget_state(config)
    before = list(executions)
    for _attempt in range(2):
        result = await read_history("conversation", "alice")
        assert [item["data"] for item in result["session_items"]] == [
            message.model_dump() for message in expected.values["messages"]
        ]
        assert result["interrupts"] == [
            {"id": item.id, "value": item.value} for item in expected.interrupts
        ]
    assert [item["data"]["content"] for item in result["session_items"]] == [
        "hello",
        "revised answer",
    ]
    assert executions == before


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["append", "replace", "remove"])
@pytest.mark.parametrize("scheduling", ["pull", "send"])
async def test_history_orders_parallel_pending_messages(
    template, monkeypatch, operation, scheduling
):
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage
    from langgraph.graph import END, START
    from langgraph.types import Send, interrupt

    from databricks_agentkit.langgraph import read_history, thread_config

    ui, _agent, _adapter, saver = template
    last_written = asyncio.Event()
    put_writes = saver.aput_writes

    async def persist(config, writes, task_id, task_path=""):
        await put_writes(config, writes, task_id, task_path)
        if any(
            channel == "messages" and any(message.id == "last" for message in value)
            for channel, value in writes
        ):
            last_written.set()

    monkeypatch.setattr(saver, "aput_writes", persist)

    async def first(_state):
        await last_written.wait()
        messages = [AIMessage(content="first", id="first")]
        if operation != "append":
            messages.append(AIMessage(content="first revision", id="shared"))
        return {"messages": messages}

    async def last(_state):
        messages: list[BaseMessage] = [AIMessage(content="last", id="last")]
        if operation == "replace":
            messages.append(AIMessage(content="last revision", id="shared"))
        elif operation == "remove":
            messages.append(RemoveMessage(id="shared"))
        return {"messages": messages}

    def approve(_state):
        interrupt("approval required")
        raise AssertionError("Reading history must not resume the graph")

    builder = graph_builder()
    if scheduling == "pull":
        builder.add_node("a_first", first)
        builder.add_node("z_last", last)
        builder.add_edge(START, "a_first")
        builder.add_edge(START, "z_last")
        builder.add_edge("a_first", END)
        builder.add_edge("z_last", END)
        builder.add_edge(START, "approve")
    else:

        async def writer(state):
            return await (first(state) if state["position"] == "first" else last(state))

        builder.add_node("writer", writer)
        builder.add_conditional_edges(
            START,
            lambda _: [
                Send("writer", {"position": "first"}),
                Send("writer", {"position": "last"}),
                Send("approve", {}),
            ],
        )
        builder.add_edge("writer", END)
    builder.add_node("approve", approve)
    builder.add_edge("approve", END)
    graph = builder.compile(checkpointer=saver)
    config = thread_config("parallel", "alice")
    await graph.ainvoke({"messages": [HumanMessage(content="hello", id="prompt")]}, config)
    saved = await saver.aget_tuple(config)
    assert saved is not None
    pending = [value for _, channel, value in saved.pending_writes if channel == "messages"]
    # The checkpointer's own order for pending writes varies across langgraph-checkpoint releases
    # (save order vs task order); read_history must match aget_state either way.
    assert sorted(value[0].id for value in pending) == ["first", "last"]
    expected = await graph.aget_state(config)
    result = await read_history("parallel", "alice")
    assert [item["data"] for item in result["session_items"]] == [
        message.model_dump() for message in expected.values["messages"]
    ]
    assert result["interrupts"] == [
        {"id": item.id, "value": item.value} for item in expected.interrupts
    ]


@pytest.mark.asyncio
async def test_ui_history_delegates_storage_errors_to_framework_adapter(template, monkeypatch):
    from databricks_agentkit.langgraph import history

    ui, _agent, _adapter, _saver = template

    async def unavailable(session_id, actor):
        assert (session_id, actor) == ("conversation", "alice")
        raise RuntimeError("History storage unavailable")

    monkeypatch.setattr(history, "read_history", unavailable)
    with pytest.raises(RuntimeError, match="History storage unavailable"):
        await ui._checkpoint_history("conversation", "alice")


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_auth", ["user", "app"])
async def test_obo_history_matches_invocation_namespace_and_isolates_users(
    template, monkeypatch, tmp_path, tool_auth
):
    from langchain_core.messages import AIMessage
    from langgraph.graph import END, START

    from databricks_agentkit import DurableAgentServer
    from databricks_agentkit.runtime.auth import RequestAuthContext
    from databricks_agentkit.runtime.store import InMemoryRuntimeStore

    ui, agent, adapter, saver = template
    monkeypatch.setenv("DATABRICKS_APP_NAME", "history-test")
    monkeypatch.setenv("DATABRICKS_HOST", "https://workspace.example")
    builder = graph_builder()
    builder.add_node(
        "answer", lambda _: {"messages": [AIMessage(content="saved answer", id="answer")]}
    )
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    graph = builder.compile(checkpointer=saver)

    manifest = f"""schema_version = 1
[agent]
framework = "langgraph"
server = "agentbricks"

[[tools]]
id = "web"
auth = "{tool_auth}"
source = {{ kind = "mcp", service = "system.ai.web_search" }}
"""
    if tool_auth == "app":
        manifest += "\n[auth.user]\nrequired = true\n"
    (tmp_path / "agent.toml").write_text(manifest)
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    app = DurableAgentServer(runtime_store=InMemoryRuntimeStore())
    app.invoke(adapter.invoke)
    ui.install_ui(app)
    headers = {
        "x-forwarded-user": "alice-id",
        "x-forwarded-email": "alice@example.com",
        "x-forwarded-access-token": "test-token",
    }
    owner = RequestAuthContext.from_headers(headers)
    expected_actor = owner.namespace("actor", "alice@example.com")
    owner.close()

    async def create_graph(actor, *_args, **_kwargs):
        assert actor == expected_actor
        return graph

    invocation_id = str(uuid4())
    await app._runtime.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="https://test"
        ) as client:
            with monkeypatch.context() as turn:
                turn.setattr(agent, "create_agent_graph", create_graph)
                invocation = await client.post(
                    "/api/invocations",
                    headers=headers,
                    json={
                        "id": invocation_id,
                        "session_id": "public",
                        "input": {
                            "actor": "alice@example.com",
                            "messages": [{"role": "user", "content": "saved prompt"}],
                        },
                    },
                )
            assert invocation.status_code == 200, invocation.text
            other_headers = {**headers, "x-forwarded-user": "bob-id"}
            path = f"/api/invocations/{invocation_id}"
            status = await client.get(path, headers=headers)
            events = await client.get(f"{path}/events", headers=headers)
            assert status.status_code == events.status_code == 200
            assert status.json() == invocation.json()
            assert "event: run.completed" in events.text
            for url in (path, f"{path}/events"):
                assert (await client.get(url, headers=other_headers)).status_code == 404

            result = await client.get("/api/demo/session/items?session_id=public", headers=headers)
            assert result.status_code == 200, result.text
            assert result.json()["session_id"] == "public"
            assert [item["data"]["content"] for item in result.json()["session_items"]] == [
                "saved prompt",
                "saved answer",
            ]
            other = await client.get(
                "/api/demo/session/items?session_id=public",
                headers=other_headers,
            )
            assert other.status_code == 200, other.text
            assert other.json()["session_items"] == []
            missing = await client.get("/api/demo/session/items?session_id=public")
            assert missing.status_code == 401
    finally:
        await app._runtime.stop()
