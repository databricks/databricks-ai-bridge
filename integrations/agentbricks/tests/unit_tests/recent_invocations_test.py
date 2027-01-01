"""The local record of recent invocations that `agentbricks feedback` links to."""

from __future__ import annotations

import json
import uuid

from databricks_agentbricks.telemetry import recent_invocations
from databricks_agentbricks.telemetry.recent_invocations import RecentInvocation


def _entry(command_path: str, finished_at: float) -> RecentInvocation:
    return RecentInvocation(str(uuid.uuid4()), command_path, finished_at)


def test_keeps_only_the_newest_entries(tmp_path):
    path = tmp_path / "state" / "recent.json"
    entries = [_entry("agentbricks init", 1000.0 + i) for i in range(25)]
    for entry in entries:
        recent_invocations.record(path, entry)
    stored = json.loads(path.read_text())
    assert [item["invocation_id"] for item in stored] == [e.invocation_id for e in entries[-20:]]
    assert recent_invocations.latest(path, now=1030.0) == entries[-1]


def test_ignores_stale_future_and_unrelated_entries(tmp_path):
    path = tmp_path / "recent.json"
    now = 1_000_000.0
    stale = _entry("agentbricks deploy", now - recent_invocations.MAX_AGE_S - 1)
    future = _entry("agentbricks deploy", now + 3600)
    deploy_like = _entry("agentbricks deployments wait", now)
    for entry in (stale, future, deploy_like):
        recent_invocations.record(path, entry)
    # "deploy" must not match the "deployments" group by string prefix.
    assert recent_invocations.latest(path, "agentbricks deploy", now=now) is None
    assert recent_invocations.latest(path, "agentbricks deployments", now=now) == deploy_like


def test_malformed_files_and_entries_are_ignored(tmp_path):
    path = tmp_path / "recent.json"
    good = _entry("agentbricks init", 50.0)
    path.write_text(
        json.dumps(
            [
                "junk",
                {
                    "invocation_id": "not-a-uuid",
                    "command_path": "agentbricks init",
                    "finished_at": 60,
                },
                {"invocation_id": str(uuid.uuid4()), "command_path": "rm -rf /", "finished_at": 60},
                {"invocation_id": str(uuid.uuid4()), "command_path": "agentbricks init"},
                {
                    "invocation_id": good.invocation_id,
                    "command_path": good.command_path,
                    "finished_at": 50,
                },
            ]
        )
    )
    assert recent_invocations.latest(path, now=100.0) == good
    path.write_text("{not json")
    assert recent_invocations.latest(path, now=100.0) is None
    # Recording over a corrupt file starts a fresh record.
    recent_invocations.record(path, good)
    assert recent_invocations.latest(path, now=100.0) == good


def test_record_failures_are_swallowed(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    recent_invocations.record(blocker / "recent.json", _entry("agentbricks init", 1.0))
    assert not (blocker / "recent.json").exists()
