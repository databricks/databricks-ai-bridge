"""Read an ADK agent's saved transcript without constructing the live agent."""

from typing import Any

# The ADK app name the template's Runner uses (it matches the scaffold's `agent` package).
DEFAULT_APP_NAME = "agent"


async def read_history(
    session_id: str, actor: str | None = None, *, app_name: str = DEFAULT_APP_NAME
) -> dict[str, Any]:
    """Restore chat messages and pending approvals from the agent's session service.

    Reads the same service the agent runs with (the managed Session Store when bound, else the
    process-wide in-memory service), so pending tool confirmations are durable whenever the
    transcript is. User-authenticated callers supply private session and actor identifiers.
    """
    from databricks_agentkit.google_adk.events import (
        approval_interrupt,
        chat_messages,
        pending_approvals,
    )
    from databricks_agentkit.google_adk.sessions import session_service

    session = await session_service().get_session(
        app_name=app_name, user_id=actor or session_id, session_id=session_id
    )
    events = session.events if session is not None else []
    items = []
    for event in events:
        for index, message in enumerate(chat_messages(event)):
            items.append({"item_id": f"{event.id}:{index}", "data": message})
    pending = pending_approvals(events)
    return {
        "session_id": session_id,
        "session_items": items,
        "interrupts": [approval_interrupt(pending)] if pending else [],
    }
