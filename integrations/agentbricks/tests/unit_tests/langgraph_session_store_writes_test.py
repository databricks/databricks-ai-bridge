"""DatabricksSessionStoreSaver keeps pending writes the way LangGraph's InMemorySaver does."""

from typing import Any, cast

import pytest

# The unit job installs only the `tests` group; langgraph comes with the `langgraph` extra, which the
# framework job installs.
pytest.importorskip("langgraph", reason="Requires databricks-agentbricks[langgraph]")

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from template_history_fixtures import SessionStoreTransport
from typing_extensions import TypedDict

from databricks_agentkit.langgraph.session_store import DatabricksSessionStoreSaver

_SAVER_IDS = ["in-memory", "session-store"]


def _savers() -> list[BaseCheckpointSaver]:
    return [InMemorySaver(), DatabricksSessionStoreSaver("store-a", client=SessionStoreTransport())]


class _AnswersState(TypedDict):
    answers: str


def _ask_three(state: _AnswersState) -> dict[str, str]:
    return {"answers": interrupt("q1") + interrupt("q2") + interrupt("q3")}


def _pending_questions(graph: Any, config: RunnableConfig) -> list[str]:
    return [pending.value for pending in graph.get_state(config).interrupts]


@pytest.mark.parametrize("saver", _savers(), ids=_SAVER_IDS)
def test_node_with_several_interrupts_resumes_one_answer_at_a_time(
    saver: BaseCheckpointSaver,
) -> None:
    builder = StateGraph(cast(Any, _AnswersState))
    builder.add_node("ask", _ask_three)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    graph = builder.compile(checkpointer=saver)
    config: RunnableConfig = {"configurable": {"thread_id": "thread-1", "actor_id": "user-1"}}

    graph.invoke({"answers": ""}, config)
    assert _pending_questions(graph, config) == ["q1"]
    graph.invoke(Command(resume="A"), config)
    assert _pending_questions(graph, config) == ["q2"]
    graph.invoke(Command(resume="B"), config)
    assert _pending_questions(graph, config) == ["q3"]
    result = graph.invoke(Command(resume="C"), config)

    assert result == {"answers": "ABC"}
    assert _pending_questions(graph, config) == []


def _write_config(saver: BaseCheckpointSaver) -> Any:
    checkpoint = empty_checkpoint()
    checkpoint["id"] = "00000000-0000-0000-0000-000000000001"
    config: Any = {
        "configurable": {"thread_id": "thread-1", "actor_id": "user-1", "checkpoint_ns": ""}
    }
    saved = saver.put(config, checkpoint, {"source": "input", "step": -1}, {})  # type: ignore[arg-type]
    saved["configurable"]["actor_id"] = "user-1"
    return saved


@pytest.mark.parametrize("saver", _savers(), ids=_SAVER_IDS)
def test_resent_regular_write_keeps_the_first_copy(saver: BaseCheckpointSaver) -> None:
    config = _write_config(saver)

    saver.put_writes(config, [("answers", "first"), ("notes", "n")], "task-1")
    saver.put_writes(config, [("answers", "resent")], "task-1")
    saver.put_writes(config, [("answers", "other task")], "task-2")

    saved = saver.get_tuple(config)
    assert saved is not None
    assert saved.pending_writes == [
        ("task-1", "answers", "first"),
        ("task-1", "notes", "n"),
        ("task-2", "answers", "other task"),
    ]


@pytest.mark.parametrize("saver", _savers(), ids=_SAVER_IDS)
def test_special_channel_write_is_replaced_by_the_latest(saver: BaseCheckpointSaver) -> None:
    config = _write_config(saver)

    saver.put_writes(config, [("__error__", "old error")], "task-1")
    saver.put_writes(config, [("answers", "a")], "task-2")
    saver.put_writes(config, [("__error__", "new error")], "task-1")

    listed = next(iter(saver.list(config)))
    assert listed.pending_writes == [
        ("task-1", "__error__", "new error"),
        ("task-2", "answers", "a"),
    ]
