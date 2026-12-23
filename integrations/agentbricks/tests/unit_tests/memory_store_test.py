"""Tests for typed managed-memory resources."""

import warnings
from datetime import datetime, timezone
from typing import Optional

import pytest
from resource_test_fixtures import (
    MEMORY_ID,
    MEMORY_STORE_NAME,
    STORE_ID,
    mem_store_payload,
    memory_payload,
    resource_client,
)

from databricks_agentbricks.errors import AgentCliError
from databricks_agentkit import MemoryStore


def test_create_parses_epoch_millis_timestamps() -> None:
    client, api = resource_client()
    api.create_memory_store.return_value = mem_store_payload()

    store = client.memory_stores.create(display_name="coding_agent_memory", description="d")

    assert isinstance(store, MemoryStore)
    assert store.id == STORE_ID
    assert store.create_time == datetime.fromtimestamp(1770000000, tz=timezone.utc)
    assert store.update_time == datetime.fromtimestamp(1770000600, tz=timezone.utc)
    api.create_memory_store.assert_called_once_with("coding_agent_memory", "d")


def test_list_stores_consumes_pages() -> None:
    client, api = resource_client()
    api.list_memory_stores.side_effect = [
        {
            "managed_memory_stores": [mem_store_payload(display_name="first")],
            "next_page_token": "p2",
        },
        {"managed_memory_stores": [mem_store_payload(display_name="second")]},
    ]

    stores = client.memory_stores.list(page_size=25)

    assert [store.display_name for store in stores] == ["first", "second"]
    assert api.list_memory_stores.call_args_list[1].kwargs == {
        "page_size": 25,
        "page_token": "p2",
    }


def test_get_by_id() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()

    store = client.memory_stores.get(STORE_ID)

    assert store.id == STORE_ID
    api.get_memory_store.assert_called_once_with(STORE_ID)


@pytest.mark.parametrize("store_id", [STORE_ID, MEMORY_STORE_NAME])
def test_handle_addresses_a_store_without_fetching_it(store_id: str) -> None:
    client, api = resource_client()

    store = client.memory_stores._handle(store_id)

    assert store.id == STORE_ID
    assert store.name == MEMORY_STORE_NAME
    api.get_memory_store.assert_not_called()


def test_bound_store_update_and_delete() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.update_memory_store.return_value = mem_store_payload(description="updated")
    store = client.memory_stores.get(STORE_ID)

    updated = store.update(description="updated")
    updated.delete()

    assert updated.description == "updated"
    api.update_memory_store.assert_called_once_with(
        STORE_ID,
        display_name=None,
        description="updated",
    )
    api.delete_memory_store.assert_called_once_with(STORE_ID)


def test_grant_permission() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    store = client.memory_stores.get(STORE_ID)

    store.grant_permission("sp-123", permission="READ")

    api.grant_memory_store_permission.assert_called_once_with(
        STORE_ID, "sp-123", permission="READ", principal_type="SERVICE_PRINCIPAL"
    )


def test_bound_store_add_memory() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.create_memory_entry.return_value = memory_payload()
    store = client.memory_stores.get(STORE_ID)

    memory = store.add(
        actor_id="alice",
        session_id="s1",
        path="/m/p.md",
        content="c",
        description="desc",
    )

    assert memory.id == MEMORY_ID
    api.create_memory_entry.assert_called_once_with(
        STORE_ID,
        "alice",
        "/m/p.md",
        content="c",
        description="desc",
        session_id="s1",
        source_type=None,
    )


def test_add_without_write_mode_does_not_warn() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.create_memory_entry.return_value = memory_payload()
    store = client.memory_stores.get(STORE_ID)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        store.add(actor_id="alice", path="/m/p.md", content="c")


def _already_exists(entry_id: Optional[str] = None) -> AgentCliError:
    """The server's create conflict, naming the existing entry when it still finds one."""
    named = f" (existing entry id: {entry_id})" if entry_id else ""
    return AgentCliError(
        f"A managed memory entry already exists for this actor and path{named}; update the "
        "existing entry instead.",
        error_code="ALREADY_EXISTS",
    )


def _store_with_conflict(*existing: dict, create_side_effect=None):
    """A store whose create conflicts and whose path lookup returns ``existing`` on one page."""
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.create_memory_entry.side_effect = create_side_effect or _already_exists()
    api.list_memory_entries.return_value = {"managed_memory_entries": list(existing)}
    api.update_memory_entry.side_effect = lambda store_id, memory_id, **kwargs: memory_payload(
        name=f"{MEMORY_STORE_NAME}/entries/{memory_id}", content=kwargs["content"] or "unchanged"
    )
    return client.memory_stores.get(STORE_ID), api


def test_put_creates_when_path_is_free() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.create_memory_entry.return_value = memory_payload(content="fact")
    store = client.memory_stores.get(STORE_ID)

    memory = store.put(actor_id="alice", path="/m/p.md", content="fact", session_id="s1")

    assert memory.content == "fact"
    api.create_memory_entry.assert_called_once_with(
        STORE_ID,
        "alice",
        "/m/p.md",
        content="fact",
        description=None,
        session_id="s1",
        source_type=None,
    )
    api.list_memory_entries.assert_not_called()
    api.update_memory_entry.assert_not_called()


def test_put_overwrites_existing_and_keeps_description_when_omitted() -> None:
    store, api = _store_with_conflict(memory_payload(session_id=None, content="old"))

    memory = store.put(actor_id="alice", path="/m/p.md", content="new")

    assert memory.content == "new"
    api.list_memory_entries.assert_called_once_with(
        STORE_ID,
        "alice",
        path_prefix=None,
        session_id=None,
        page_size=None,
        page_token=None,
        read_mask=None,
        path="/m/p.md",
    )
    api.update_memory_entry.assert_called_once_with(
        STORE_ID, MEMORY_ID, content="new", description=None
    )


def test_put_overwrite_replaces_description_when_given() -> None:
    store, api = _store_with_conflict(memory_payload(session_id=None, content="old"))

    store.put(actor_id="alice", path="/m/p.md", content="new", description="fresh")

    api.update_memory_entry.assert_called_once_with(
        STORE_ID, MEMORY_ID, content="new", description="fresh"
    )


@pytest.mark.parametrize(
    ("existing", "expected"),
    [("first", "first\nsecond"), ("", "second")],
    ids=["joins-with-newline", "onto-empty-content"],
)
def test_put_append_matches_server_append(existing: str, expected: str) -> None:
    store, api = _store_with_conflict(memory_payload(session_id=None, content=existing))

    store.put(actor_id="alice", path="/m/p.md", content="second", append=True)

    api.update_memory_entry.assert_called_once_with(
        STORE_ID, MEMORY_ID, content=expected, description=None
    )


@pytest.mark.parametrize("content", ["second", "second\nthird"], ids=["line", "line-run"])
def test_put_append_skips_content_already_present(content: str) -> None:
    store, api = _store_with_conflict(
        memory_payload(session_id=None, content="first\nsecond\nthird")
    )

    memory = store.put(actor_id="alice", path="/m/p.md", content=content, append=True)

    assert memory.id == MEMORY_ID
    assert memory.content == "first\nsecond\nthird"
    api.update_memory_entry.assert_not_called()


def test_put_append_does_not_treat_a_partial_line_as_present() -> None:
    store, api = _store_with_conflict(memory_payload(session_id=None, content="seconds later"))

    store.put(actor_id="alice", path="/m/p.md", content="second", append=True)

    api.update_memory_entry.assert_called_once_with(
        STORE_ID, MEMORY_ID, content="seconds later\nsecond", description=None
    )


@pytest.mark.parametrize("append", [False, True], ids=["overwrite", "append"])
def test_put_with_a_session_updates_the_entry_a_session_less_server_returns(append: bool) -> None:
    # A server that no longer scopes memories to sessions stores them without one and omits
    # session_id from every response, so the conflicting entry comes back session-less.
    store, api = _store_with_conflict(
        memory_payload(
            name=f"{MEMORY_STORE_NAME}/entries/no-session", session_id=None, content="old"
        ),
        create_side_effect=_already_exists("no-session"),
    )

    store.put(actor_id="alice", path="/m/p.md", content="new", session_id="s1", append=append)

    api.update_memory_entry.assert_called_once_with(
        STORE_ID, "no-session", content="old\nnew" if append else "new", description=None
    )
    assert api.create_memory_entry.call_count == 1


def test_put_without_a_session_updates_the_listed_entry_when_the_named_one_is_not_listed() -> None:
    # A session-less server can still hold an older session-less entry and a newer session one at
    # the path. Its conflict names the older entry, but it lists only the newest, without a session.
    store, api = _store_with_conflict(
        memory_payload(name=f"{MEMORY_STORE_NAME}/entries/newest", session_id=None, content="old"),
        create_side_effect=_already_exists("older"),
    )

    store.put(actor_id="alice", path="/m/p.md", content="new")

    api.update_memory_entry.assert_called_once_with(
        STORE_ID, "newest", content="new", description=None
    )
    assert api.create_memory_entry.call_count == 1


def test_put_with_a_session_does_not_take_a_session_less_entry_the_conflict_does_not_name() -> None:
    # Without an entry id in the conflict, only an entry in the requested session is updated.
    session_less = memory_payload(name=f"{MEMORY_STORE_NAME}/entries/no-session", session_id=None)
    store, api = _store_with_conflict(session_less)

    with pytest.raises(AgentCliError, match="/m/p.md") as raised:
        store.put(actor_id="alice", path="/m/p.md", content="new", session_id="s1")

    assert raised.value.error_code == "ABORTED"
    api.update_memory_entry.assert_not_called()


@pytest.mark.parametrize("session_less_first", [True, False], ids=["listed-first", "listed-last"])
def test_put_with_a_session_prefers_the_entry_in_that_session(session_less_first: bool) -> None:
    # A server that still scopes memories to sessions can return a session-less entry next to the
    # requested session's entry: the session's entry is the one to update.
    in_session = memory_payload(name=f"{MEMORY_STORE_NAME}/entries/in-s1", session_id="s1")
    session_less = memory_payload(name=f"{MEMORY_STORE_NAME}/entries/no-session", session_id=None)
    entries = [session_less, in_session] if session_less_first else [in_session, session_less]
    store, api = _store_with_conflict(*entries)

    store.put(actor_id="alice", path="/m/p.md", content="new", session_id="s1")

    api.update_memory_entry.assert_called_once_with(
        STORE_ID, "in-s1", content="new", description=None
    )


@pytest.mark.parametrize(("session_id", "expected_id"), [(None, "no-session"), ("s1", "in-s1")])
def test_put_updates_only_the_entry_in_the_requested_session(
    session_id: Optional[str], expected_id: str
) -> None:
    # The path filter matches across sessions, so the SDK must pick the right one itself.
    store, api = _store_with_conflict(
        memory_payload(name=f"{MEMORY_STORE_NAME}/entries/other", session_id="other"),
        memory_payload(name=f"{MEMORY_STORE_NAME}/entries/in-s1", session_id="s1"),
        memory_payload(name=f"{MEMORY_STORE_NAME}/entries/no-session", session_id=None),
    )

    store.put(actor_id="alice", path="/m/p.md", content="new", session_id=session_id)

    api.update_memory_entry.assert_called_once_with(
        STORE_ID, expected_id, content="new", description=None
    )


def test_put_ignores_entries_at_other_paths() -> None:
    # A server that predates the path filter ignores it and returns all of the actor's entries.
    store, api = _store_with_conflict(
        memory_payload(name=f"{MEMORY_STORE_NAME}/entries/other-path", path="/m/other.md"),
        memory_payload(
            name=f"{MEMORY_STORE_NAME}/entries/other-path-no-session",
            path="/m/other.md",
            session_id=None,
        ),
        memory_payload(name=f"{MEMORY_STORE_NAME}/entries/match", path="/m/p.md"),
    )

    store.put(actor_id="alice", path="/m/p.md", content="new", session_id="s1")

    api.update_memory_entry.assert_called_once_with(
        STORE_ID, "match", content="new", description=None
    )


def test_put_does_not_update_a_same_session_entry_at_another_path() -> None:
    store, api = _store_with_conflict(
        memory_payload(name=f"{MEMORY_STORE_NAME}/entries/other-path", path="/m/other.md"),
        create_side_effect=[_already_exists(), _already_exists()],
    )

    with pytest.raises(AgentCliError, match="/m/p.md"):
        store.put(actor_id="alice", path="/m/p.md", content="new", session_id="s1")

    api.update_memory_entry.assert_not_called()


def test_put_lookup_follows_pages() -> None:
    store, api = _store_with_conflict()
    api.list_memory_entries.side_effect = [
        {"managed_memory_entries": [memory_payload(session_id="other")], "next_page_token": "p2"},
        {
            "managed_memory_entries": [
                memory_payload(name=f"{MEMORY_STORE_NAME}/entries/match", session_id=None)
            ]
        },
    ]

    store.put(actor_id="alice", path="/m/p.md", content="new")

    assert api.list_memory_entries.call_args_list[1].kwargs["page_token"] == "p2"
    api.update_memory_entry.assert_called_once_with(
        STORE_ID, "match", content="new", description=None
    )


def test_put_lookup_stops_at_the_session_match_when_the_conflict_names_no_entry() -> None:
    store, api = _store_with_conflict()
    api.list_memory_entries.side_effect = [
        {
            "managed_memory_entries": [
                memory_payload(name=f"{MEMORY_STORE_NAME}/entries/match", session_id="s1")
            ],
            "next_page_token": "p2",
        },
        {"managed_memory_entries": [memory_payload(session_id="other")]},
    ]

    store.put(actor_id="alice", path="/m/p.md", content="new", session_id="s1")

    assert api.list_memory_entries.call_count == 1
    api.update_memory_entry.assert_called_once_with(
        STORE_ID, "match", content="new", description=None
    )


def test_put_retries_create_once_when_the_conflicting_entry_disappears() -> None:
    store, api = _store_with_conflict(
        create_side_effect=[_already_exists(), memory_payload(content="new")]
    )

    memory = store.put(actor_id="alice", path="/m/p.md", content="new")

    assert memory.content == "new"
    assert api.create_memory_entry.call_count == 2
    api.update_memory_entry.assert_not_called()


@pytest.mark.parametrize("conflict_id", [None, "in-s1"], ids=["unnamed", "named"])
def test_put_with_a_session_recreates_it_when_its_entry_disappears_next_to_a_session_less_one(
    conflict_id: Optional[str],
) -> None:
    # A server that scopes memories to sessions holds a session-less entry and one in s1. Another
    # writer deletes the s1 entry between the conflicting create and the lookup: the write goes to
    # s1 again, not to the session-less entry.
    session_less = memory_payload(name=f"{MEMORY_STORE_NAME}/entries/no-session", session_id=None)
    store, api = _store_with_conflict(
        session_less,
        create_side_effect=[
            _already_exists(conflict_id),
            memory_payload(content="new", session_id="s1"),
        ],
    )

    memory = store.put(actor_id="alice", path="/m/p.md", content="new", session_id="s1")

    assert memory.content == "new"
    assert memory.session_id == "s1"
    assert api.create_memory_entry.call_count == 2
    assert api.create_memory_entry.call_args_list[1].kwargs["session_id"] == "s1"
    api.update_memory_entry.assert_not_called()


def test_put_with_a_session_never_takes_a_session_less_entry_while_its_entry_is_recreated() -> None:
    # A server that scopes memories to sessions names the s1 entry in each conflict, but another
    # writer deletes it before each lookup and recreates it before the second create.
    session_less = memory_payload(
        name=f"{MEMORY_STORE_NAME}/entries/no-session", session_id=None, content="old"
    )
    store, api = _store_with_conflict(
        session_less,
        create_side_effect=[_already_exists("in-s1-a"), _already_exists("in-s1-b")],
    )

    with pytest.raises(AgentCliError, match="/m/p.md") as raised:
        store.put(actor_id="alice", path="/m/p.md", content="new", session_id="s1")

    assert raised.value.error_code == "ABORTED"
    assert api.create_memory_entry.call_count == 2
    api.update_memory_entry.assert_not_called()


def test_put_gives_up_after_one_retry() -> None:
    store, api = _store_with_conflict(create_side_effect=[_already_exists(), _already_exists()])

    with pytest.raises(AgentCliError, match="/m/p.md") as raised:
        store.put(actor_id="alice", path="/m/p.md", content="new")

    assert raised.value.error_code == "ABORTED"
    assert api.create_memory_entry.call_count == 2
    api.update_memory_entry.assert_not_called()


def test_put_propagates_other_create_errors() -> None:
    store, api = _store_with_conflict(
        create_side_effect=AgentCliError("denied", error_code="PERMISSION_DENIED")
    )

    with pytest.raises(AgentCliError, match="denied"):
        store.put(actor_id="alice", path="/m/p.md", content="new")

    api.list_memory_entries.assert_not_called()


@pytest.mark.parametrize(
    "write_mode", ["OVERWRITE", "overwrite", "MANAGED_MEMORY_ENTRY_WRITE_MODE_OVERWRITE"]
)
def test_add_with_overwrite_write_mode_warns_and_puts(write_mode: str) -> None:
    store, api = _store_with_conflict(memory_payload(session_id=None, content="old"))

    with pytest.warns(DeprecationWarning, match="put") as warned:
        store.add(actor_id="alice", path="/m/p.md", content="new", write_mode=write_mode)

    # Attributed to the caller, so the warning points at the code to migrate.
    assert warned[0].filename == __file__
    api.update_memory_entry.assert_called_once_with(
        STORE_ID, MEMORY_ID, content="new", description=None
    )


@pytest.mark.parametrize("write_mode", ["APPEND", "MANAGED_MEMORY_ENTRY_WRITE_MODE_APPEND"])
def test_add_with_append_write_mode_warns_and_appends(write_mode: str) -> None:
    store, api = _store_with_conflict(memory_payload(session_id=None, content="old"))

    with pytest.warns(DeprecationWarning, match="put"):
        store.add(actor_id="alice", path="/m/p.md", content="new", write_mode=write_mode)

    api.update_memory_entry.assert_called_once_with(
        STORE_ID, MEMORY_ID, content="old\nnew", description=None
    )


@pytest.mark.parametrize(
    "write_mode",
    [
        "EXCLUSIVE",
        "MANAGED_MEMORY_ENTRY_WRITE_MODE_EXCLUSIVE",
        "MANAGED_MEMORY_ENTRY_WRITE_MODE_UNSPECIFIED",
    ],
)
def test_add_with_exclusive_write_mode_warns_and_creates(write_mode: str) -> None:
    store, api = _store_with_conflict(memory_payload(session_id=None))

    with pytest.warns(DeprecationWarning, match="put"), pytest.raises(AgentCliError):
        store.add(actor_id="alice", path="/m/p.md", content="new", write_mode=write_mode)

    api.list_memory_entries.assert_not_called()
    api.update_memory_entry.assert_not_called()


def test_add_with_write_mode_creates_with_source_type_and_never_sends_write_mode() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.create_memory_entry.return_value = memory_payload()
    store = client.memory_stores.get(STORE_ID)

    with pytest.warns(DeprecationWarning):
        store.add(
            actor_id="alice",
            path="/m/p.md",
            content="c",
            source_type="MANAGED_MEMORY_ENTRY_SOURCE_TYPE_AGENT",
            write_mode="OVERWRITE",
        )

    api.create_memory_entry.assert_called_once_with(
        STORE_ID,
        "alice",
        "/m/p.md",
        content="c",
        description=None,
        session_id=None,
        source_type="MANAGED_MEMORY_ENTRY_SOURCE_TYPE_AGENT",
    )


def test_add_rejects_unknown_write_mode() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    store = client.memory_stores.get(STORE_ID)

    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="write_mode"):
        store.add(actor_id="alice", path="/m/p.md", content="c", write_mode="UPSERT")

    api.create_memory_entry.assert_not_called()


def test_list_memories_filters_by_exact_path() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.list_memory_entries.return_value = {"managed_memory_entries": [memory_payload()]}
    store = client.memory_stores.get(STORE_ID)

    memories = list(store.list(actor_id="alice", path="/m/p.md"))

    assert [memory.id for memory in memories] == [MEMORY_ID]
    assert api.list_memory_entries.call_args.kwargs["path"] == "/m/p.md"


def test_list_memories_consumes_pages() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.list_memory_entries.side_effect = [
        {"managed_memory_entries": [memory_payload()], "next_page_token": "p2"},
        {"managed_memory_entries": [memory_payload(name=f"{MEMORY_STORE_NAME}/entries/second")]},
    ]
    store = client.memory_stores.get(STORE_ID)

    memories = store.list(actor_id="alice", path_prefix="/m/", page_size=10)

    assert [memory.id for memory in memories] == [MEMORY_ID, "second"]
    assert api.list_memory_entries.call_args_list[1].kwargs["page_token"] == "p2"


def test_get_update_and_delete_memory() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.get_memory_entry.return_value = {
        "name": f"{MEMORY_STORE_NAME}/entries/{MEMORY_ID}",
        "content": "c",
    }
    api.update_memory_entry.return_value = memory_payload(content="updated")
    store = client.memory_stores.get(STORE_ID)

    memory = store.get(MEMORY_ID, read_mask="name,content")
    updated = memory.update(content="updated")
    memory.delete()

    assert memory.id == MEMORY_ID
    assert updated.content == "updated"
    api.get_memory_entry.assert_called_once_with(
        STORE_ID,
        MEMORY_ID,
        read_mask="name,content",
    )
    api.update_memory_entry.assert_called_once_with(
        STORE_ID,
        MEMORY_ID,
        content="updated",
        description=None,
    )
    api.delete_memory_entry.assert_called_once_with(STORE_ID, MEMORY_ID)


@pytest.mark.parametrize(
    ("read_mask", "expected_actor_id", "expected_path"),
    [
        ("name,path,content", None, "/m/p.md"),
        ("name,actor_id,content", "alice", None),
        ("name,content", None, None),
    ],
)
@pytest.mark.parametrize("operation", ["get", "list", "search", "legacy_search"])
def test_read_mask_projects_fields_without_crashing(
    read_mask: str,
    expected_actor_id: Optional[str],
    expected_path: Optional[str],
    operation: str,
) -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    payload = {key: value for key, value in memory_payload().items() if key in read_mask.split(",")}
    store = client.memory_stores.get(STORE_ID)

    if operation == "get":
        api.get_memory_entry.return_value = payload
        memories = [store.get(MEMORY_ID, read_mask=read_mask)]
        assert api.get_memory_entry.call_args.kwargs["read_mask"] == read_mask
    elif operation == "list":
        api.list_memory_entries.side_effect = [
            {"managed_memory_entries": [payload], "next_page_token": "p2"},
            {"managed_memory_entries": [payload]},
        ]
        memories = list(store.list(actor_id="alice", read_mask=read_mask))
        assert len(memories) == 2
        assert api.list_memory_entries.call_args_list[1].kwargs["page_token"] == "p2"
        assert all(
            call.kwargs["read_mask"] == read_mask for call in api.list_memory_entries.call_args_list
        )
    else:
        api.search_memory_entries.return_value = (
            {"results": [{"managed_memory_entry": payload, "score": 0.9}]}
            if operation == "search"
            else {"managed_memory_entries": [payload]}
        )
        results = store.search(actor_id="alice", query="prefs", read_mask=read_mask)
        assert results[0].score == (0.9 if operation == "search" else None)
        memories = [result.memory for result in results]
        assert api.search_memory_entries.call_args.kwargs["read_mask"] == read_mask

    for memory in memories:
        assert memory.id == MEMORY_ID
        assert memory.actor_id == expected_actor_id
        assert memory.path == expected_path
        assert memory.content == "c"
        assert memory.session_id is None
        assert memory.description is None
        assert memory.source_type is None
        assert memory.create_time is None
        assert memory.update_time is None


def test_search_preserves_scores_and_translates_limit() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.search_memory_entries.return_value = {
        "results": [{"managed_memory_entry": memory_payload(), "score": 0.9}]
    }
    store = client.memory_stores.get(STORE_ID)

    results = store.search(actor_id="alice", query="prefs", limit=10)

    assert results[0].memory.id == MEMORY_ID
    assert results[0].score == 0.9
    api.search_memory_entries.assert_called_once_with(
        STORE_ID,
        "alice",
        "prefs",
        page_size=10,
        path_prefix=None,
        session_id=None,
        read_mask=None,
    )


def test_search_supports_legacy_response_shape() -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    api.search_memory_entries.return_value = {"managed_memory_entries": [memory_payload()]}
    store = client.memory_stores.get(STORE_ID)

    results = store.search(actor_id="alice", query="prefs", limit=10)

    assert results[0].memory.id == MEMORY_ID
    assert results[0].score is None


@pytest.mark.parametrize("limit", [0, 101])
def test_search_rejects_out_of_range_limit(limit: int) -> None:
    client, api = resource_client()
    api.get_memory_store.return_value = mem_store_payload()
    store = client.memory_stores.get(STORE_ID)

    with pytest.raises(ValueError, match="limit"):
        store.search(actor_id="alice", query="q", limit=limit)
