"""DatabricksSessionStoreSaver.list narrows checkpoints the way LangGraph's InMemorySaver does."""

from typing import Any

import pytest

# The unit job installs only the `tests` group; langgraph comes with the `langgraph` extra, which the
# framework job installs.
pytest.importorskip("langgraph", reason="Requires databricks-agentbricks[langgraph]")

from langgraph.checkpoint.base import BaseCheckpointSaver, empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver
from template_history_fixtures import SessionStoreTransport

from databricks_agentkit.langgraph.session_store import DatabricksSessionStoreSaver

_CONFIG: Any = {
    "configurable": {"thread_id": "thread-1", "actor_id": "user-1", "checkpoint_ns": ""}
}
_STEPS = [
    ("00000000-0000-0000-0000-000000000001", {"source": "input", "step": -1}),
    ("00000000-0000-0000-0000-000000000002", {"source": "loop", "step": 0}),
    ("00000000-0000-0000-0000-000000000003", {"source": "loop", "step": 1}),
]


def _saved(saver: BaseCheckpointSaver) -> BaseCheckpointSaver:
    config = _CONFIG
    for checkpoint_id, metadata in _STEPS:
        checkpoint = empty_checkpoint()
        checkpoint["id"] = checkpoint_id
        config = saver.put(config, checkpoint, metadata, {})  # type: ignore[arg-type]
        config["configurable"]["actor_id"] = "user-1"
    return saver


def _savers() -> list[BaseCheckpointSaver]:
    return [
        _saved(InMemorySaver()),
        _saved(DatabricksSessionStoreSaver("store-a", client=SessionStoreTransport())),
    ]


def _listed_ids(saver: BaseCheckpointSaver, config: Any, **kwargs: Any) -> list[str]:
    return [saved.config["configurable"]["checkpoint_id"] for saved in saver.list(config, **kwargs)]


@pytest.mark.parametrize("saver", _savers(), ids=["in-memory", "session-store"])
def test_list_yields_only_checkpoints_whose_metadata_matches_the_filter(
    saver: BaseCheckpointSaver,
) -> None:
    assert _listed_ids(saver, _CONFIG, filter={"source": "loop"}) == [_STEPS[2][0], _STEPS[1][0]]


@pytest.mark.parametrize("saver", _savers(), ids=["in-memory", "session-store"])
def test_list_applies_the_limit_after_the_filter(saver: BaseCheckpointSaver) -> None:
    assert _listed_ids(saver, _CONFIG, filter={"source": "input"}, limit=1) == [_STEPS[0][0]]


@pytest.mark.parametrize("saver", _savers(), ids=["in-memory", "session-store"])
def test_list_yields_only_the_checkpoint_pinned_in_the_config(saver: BaseCheckpointSaver) -> None:
    pinned = {"configurable": {**_CONFIG["configurable"], "checkpoint_id": _STEPS[1][0]}}

    assert _listed_ids(saver, pinned) == [_STEPS[1][0]]


@pytest.mark.parametrize("saver", _savers(), ids=["in-memory", "session-store"])
def test_list_without_filter_yields_every_checkpoint_newest_first(
    saver: BaseCheckpointSaver,
) -> None:
    assert _listed_ids(saver, _CONFIG) == [step[0] for step in reversed(_STEPS)]
