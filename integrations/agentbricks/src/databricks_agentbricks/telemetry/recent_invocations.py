"""A small local record of recent CLI invocations, so feedback can name the command it is about.

Each command's telemetry event carries a random ``invocation_id``. Keeping the last few IDs on
disk lets ``agentbricks feedback`` send the ID of the command a report is about, which joins the
report to that command's exit code, error category, and failure text. The file holds only those
IDs, static command paths, and timestamps. It is written only when telemetry is enabled, so an
opted-out user leaves nothing to link to.
"""

from __future__ import annotations

import json
import os
import pathlib
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

MAX_ENTRIES = 20
# Feedback about a command run more than a day ago is unlikely to be about that run.
MAX_AGE_S = 24 * 60 * 60
_MAX_COMMAND_PATH_LENGTH = 128


@dataclass(frozen=True)
class RecentInvocation:
    invocation_id: str
    command_path: str
    finished_at: float


def record(path: pathlib.Path, invocation: RecentInvocation) -> None:
    """Add an invocation, keeping the newest entries. Best effort: errors are swallowed."""
    try:
        entries = [*_load(path), invocation][-MAX_ENTRIES:]
        path.parent.mkdir(parents=True, exist_ok=True)
        # Replace atomically so a concurrent reader or a crash never sees a partial file.
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump([asdict(entry) for entry in entries], file)
            os.replace(temporary, path)
        except BaseException:
            pathlib.Path(temporary).unlink(missing_ok=True)
            raise
    except Exception:
        return


def latest(
    path: pathlib.Path, command_path: str | None = None, *, now: float | None = None
) -> RecentInvocation | None:
    """The newest recent invocation, of ``command_path`` or one of its subcommands if given."""
    current = time.time() if now is None else now
    for entry in reversed(_load(path)):
        if current - entry.finished_at > MAX_AGE_S or entry.finished_at > current + 60:
            continue
        if command_path is None or _within(entry.command_path, command_path):
            return entry
    return None


def _within(candidate: str, command_path: str) -> bool:
    return candidate == command_path or candidate.startswith(f"{command_path} ")


def _load(path: pathlib.Path) -> list[RecentInvocation]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    entries = []
    for item in raw[-MAX_ENTRIES:]:
        entry = _parse(item)
        if entry is not None:
            entries.append(entry)
    return entries


def _parse(item: Any) -> RecentInvocation | None:
    """Accept only well-formed entries, since the file is outside the CLI's control."""
    if not isinstance(item, dict):
        return None
    invocation_id = item.get("invocation_id")
    command_path = item.get("command_path")
    finished_at = item.get("finished_at")
    if not isinstance(invocation_id, str) or not isinstance(command_path, str):
        return None
    if type(finished_at) not in (int, float):
        return None
    try:
        if str(uuid.UUID(invocation_id)) != invocation_id:
            return None
    except ValueError:
        return None
    if not command_path or len(command_path) > _MAX_COMMAND_PATH_LENGTH:
        return None
    if not all(character.isalnum() or character in " -_." for character in command_path):
        return None
    return RecentInvocation(invocation_id, command_path, float(finished_at))
