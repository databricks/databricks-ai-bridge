"""DatabricksSessionStoreSaver.delete_thread removes a thread from every namespace, like InMemorySaver."""

import asyncio
import logging
import re
from types import SimpleNamespace
from typing import Any, cast

import pytest

# The unit job installs only the `tests` group; langgraph comes with the `langgraph` extra, which the
# framework job installs.
pytest.importorskip("langgraph", reason="Requires databricks-agentbricks[langgraph]")

from databricks.sdk.errors import InvalidParameterValue, NotFound, PermissionDenied
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver

from databricks_agentkit.langgraph.session_store import DatabricksSessionStoreSaver
from databricks_agentkit.runtime.session_store_client import SessionStoreClient

_SESSIONS = "/api/2.0/agents/session-stores/store-a/sessions"

# The store's ListSessions filter grammar: the quoted value is taken verbatim, with no escapes.
_ACTOR_FILTER = re.compile(r"""^actor_id\s*=\s*("([^"]*)"|'([^']*)')$""")


class _SessionStoreApi:
    """The Session Store REST API in memory, returning at most two sessions per list page."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}
        self.items: dict[str, list[Any]] = {}
        self.calls: list[tuple[str, str, Any]] = []
        self.get_error: Exception | None = None

    def do(self, method: str, path: str, query: Any = None, body: Any = None) -> Any:
        self.calls.append((method, path, query))
        if path == _SESSIONS and method == "POST":
            session = {"session_id": query["session_id"], **body}
            self.sessions[session["session_id"]] = session
            return session
        if path == _SESSIONS and method == "GET":
            match = _ACTOR_FILTER.match(query["filter"].strip())
            if match is None:
                raise InvalidParameterValue(f"invalid filter: {query['filter']}")
            actor = match.group(2) if match.group(2) is not None else match.group(3)
            assert query["order_by"] == "create_time asc"
            matching = [s for s in self.sessions.values() if s["actor_id"] == actor]
            start = int(query.get("page_token") or 0)
            page: dict[str, Any] = {"sessions": matching[start : start + 2]}
            if start + 2 < len(matching):
                page["next_page_token"] = str(start + 2)
            return page
        session_id, _, action = path.removeprefix(_SESSIONS + "/").partition("/items")
        if not action and not path.endswith("/items") and method == "GET":
            if self.get_error is not None:
                raise self.get_error
            if session_id not in self.sessions:
                raise NotFound("Session does not exist")
            return self.sessions[session_id]
        if action == ":append":
            self.items.setdefault(session_id, []).extend(item["data"] for item in body["items"])
            return {}
        if action == ":clear":
            self.items[session_id] = []
            return {}
        if path.endswith("/items") and method == "GET":
            return {"session_items": [{"data": data} for data in self.items.get(session_id, [])]}
        raise AssertionError(f"unexpected call {method} {path}")

    def created(self) -> list[str]:
        return [
            query["session_id"]
            for method, path, query in self.calls
            if method == "POST" and path == _SESSIONS
        ]


def _saver(api: _SessionStoreApi) -> DatabricksSessionStoreSaver:
    client = SessionStoreClient(SimpleNamespace(api_client=api))  # type: ignore[arg-type]
    return DatabricksSessionStoreSaver("store-a", client=client)


def _put(
    saver: BaseCheckpointSaver, thread_id: str, checkpoint_ns: str, actor_id: str = "user-1"
) -> Any:
    checkpoint = empty_checkpoint()
    config: Any = {
        "configurable": {
            "thread_id": thread_id,
            "actor_id": actor_id,
            "checkpoint_ns": checkpoint_ns,
        }
    }
    saved = saver.put(config, checkpoint, {"source": "loop", "step": 0}, {})  # type: ignore[arg-type]
    saved["configurable"]["actor_id"] = actor_id
    return saved


def _saved(saver: BaseCheckpointSaver, config: Any) -> bool:
    configurable = {k: v for k, v in config["configurable"].items() if k != "checkpoint_id"}
    return saver.get_tuple(cast(RunnableConfig, {"configurable": configurable})) is not None


@pytest.mark.parametrize(
    "make_saver",
    [InMemorySaver, lambda: _saver(_SessionStoreApi())],
    ids=["in-memory", "session-store"],
)
def test_delete_thread_clears_every_namespace_and_keeps_other_threads(make_saver: Any) -> None:
    saver = make_saver()
    namespaces = ["", "child:task-1", "child:task-2", "child:task-3|grandchild:task-4"]
    deleted = [_put(saver, "thread-1", ns) for ns in namespaces]
    kept = [_put(saver, "thread-2", ns) for ns in ["", "child:task-5"]]

    saver.delete_thread("thread-1")

    assert [_saved(saver, config) for config in deleted] == [False] * len(namespaces)
    assert [_saved(saver, config) for config in kept] == [True, True]


def test_delete_thread_with_a_fresh_saver_finds_namespaces_through_the_actor() -> None:
    api = _SessionStoreApi()
    writer = _saver(api)
    deleted = [_put(writer, "thread-1", ns) for ns in ["", "child:task-1", "child:task-2"]]
    kept = _put(writer, "thread-2", "child:task-1")

    _saver(api).delete_thread("thread-1")

    assert [_saved(writer, config) for config in deleted] == [False, False, False]
    assert _saved(writer, kept)


def test_delete_thread_lists_the_passed_actor() -> None:
    api = _SessionStoreApi()
    saver = _saver(api)
    child = _put(saver, "thread-1", "child:task-1", actor_id="user-2")

    _saver(api).delete_thread("thread-1", "user-2")

    assert not _saved(saver, child)


@pytest.mark.parametrize(
    "actor_id",
    ["user-é", "domain\\user", 'user "quoted"', "user's"],
    ids=["non-ascii", "backslash", "double-quote", "single-quote"],
)
def test_delete_thread_lists_an_actor_id_the_store_reads_verbatim(actor_id: str) -> None:
    api = _SessionStoreApi()
    writer = _saver(api)
    deleted = [_put(writer, "thread-1", ns, actor_id=actor_id) for ns in ["", "child:task-1"]]
    kept = _put(writer, "thread-2", "child:task-1", actor_id=actor_id)

    _saver(api).delete_thread("thread-1")

    assert [_saved(writer, config) for config in deleted] == [False, False]
    assert _saved(writer, kept)


def test_delete_thread_of_an_actor_the_store_cannot_list_clears_the_default_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    api = _SessionStoreApi()
    writer = _saver(api)
    default, child = [
        _put(writer, "thread-1", ns, actor_id='it\'s "me"') for ns in ["", "child:task-1"]
    ]

    with caplog.at_level(logging.WARNING):
        _saver(api).delete_thread("thread-1")

    assert not _saved(writer, default)
    assert _saved(writer, child)
    assert [
        query for method, path, query in api.calls if method == "GET" and path == _SESSIONS
    ] == []
    assert "other namespaces are kept" in caplog.text


def test_delete_thread_of_a_namespace_only_thread_needs_the_actor() -> None:
    api = _SessionStoreApi()
    writer = _saver(api)
    child = _put(writer, "thread-1", "child:task-1")
    sessions = dict(api.sessions)

    _saver(api).delete_thread("thread-1")

    assert _saved(writer, child)
    assert api.sessions == sessions
    assert [path for _, path, _ in api.calls if path.endswith(":clear")] == []

    _saver(api).delete_thread("thread-1", "user-1")

    assert not _saved(writer, child)
    assert api.sessions == sessions


def test_delete_of_an_unknown_thread_creates_nothing() -> None:
    api = _SessionStoreApi()

    _saver(api).delete_thread("never-written")

    assert api.created() == []
    assert api.sessions == {}


def test_delete_thread_raises_a_failed_read_and_clears_nothing() -> None:
    api = _SessionStoreApi()
    saver = _saver(api)
    configs = [_put(saver, "thread-1", ns) for ns in ["", "child:task-1"]]
    api.get_error = PermissionDenied("denied")

    with pytest.raises(PermissionDenied):
        _saver(api).delete_thread("thread-1")

    api.get_error = None
    assert [_saved(saver, config) for config in configs] == [True, True]
    assert [path for _, path, _ in api.calls if path.endswith(":clear")] == []


def test_adelete_thread_clears_every_namespace() -> None:
    api = _SessionStoreApi()
    saver = _saver(api)
    configs = [_put(saver, "thread-1", ns) for ns in ["", "child:task-1"]]

    asyncio.run(_saver(api).adelete_thread("thread-1"))

    assert [_saved(saver, config) for config in configs] == [False, False]
    assert len(api.created()) == 2
