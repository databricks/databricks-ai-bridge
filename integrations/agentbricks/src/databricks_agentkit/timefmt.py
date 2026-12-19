"""Timestamp parsing and humanization for the Agent Bricks CLI.

The 2.0 agents APIs return timestamps as `google.protobuf.Timestamp`, which
serializes to an RFC 3339 string (`2026-08-15T01:29:00Z`) under the fields
`create_time`/`update_time`. Older memory-store responses used epoch-millis
int64 (`created_at`/`updated_at`); `parse_timestamp` accepts either form.

`relative` returns concise phrases such as "13 days ago" and "An hour ago".
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Union

TimestampValue = Union[int, float, str, datetime, None]


def parse_timestamp(value: TimestampValue) -> Optional[datetime]:
    """Parse a datetime, an epoch-millis number, a numeric string, or an RFC 3339 string.

    Returns a timezone-aware UTC datetime, or None if the value is empty/unparseable.
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        return _from_epoch_millis(value)
    if isinstance(value, str):
        if value.isdigit():
            try:
                millis = int(value)
            except ValueError:
                # isdigit() also accepts digits int() rejects ("²", "①") and over-long strings.
                return None
            return _from_epoch_millis(millis)
        iso = value.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(iso)
        except ValueError:
            return None
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return None


def _from_epoch_millis(millis: Union[int, float]) -> Optional[datetime]:
    try:
        return datetime.fromtimestamp(millis / 1000.0, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        # NaN, infinity, or an instant outside the platform's representable range.
        return None


def relative(value: TimestampValue, *, now: Optional[datetime] = None) -> str:
    """Humanize a timestamp as an "N units ago" string."""
    dt = parse_timestamp(value)
    if dt is None:
        return "—"
    now = now or datetime.now(tz=timezone.utc)
    seconds = (now - dt).total_seconds()
    if seconds < 0:
        return "just now"

    minutes = seconds / 60
    hours = minutes / 60
    days = hours / 24

    if seconds < 45:
        return "just now"
    if minutes < 2:
        return "A minute ago"
    if minutes < 60:
        return f"{round(minutes)} minutes ago"
    if hours < 2:
        return "An hour ago"
    if hours < 24:
        return f"{round(hours)} hours ago"
    if days < 2:
        return "A day ago"
    if days < 30:
        return f"{round(days)} days ago"
    if days < 60:
        return "A month ago"
    if days < 365:
        return f"{round(days / 30)} months ago"
    if days < 730:
        return "A year ago"
    return f"{round(days / 365)} years ago"


def absolute(value: TimestampValue) -> str:
    """Format a timestamp like the mock's detail rail: "May 19, 2026, 05:00 PM"."""
    dt = parse_timestamp(value)
    if dt is None:
        return "—"
    try:
        local = dt.astimezone()
    except (OverflowError, OSError, ValueError):
        # The local time falls outside datetime's range (year 1 west of UTC, year 9999 east of it).
        return "—"
    return f"{local.strftime('%b')} {local.day}, {local.strftime('%Y, %I:%M %p')}"
