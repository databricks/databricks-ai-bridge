"""Read the saved Agent Framework transcript without constructing a live agent."""

from typing import Any


async def read_history(session_id: str, actor: str | None = None) -> dict[str, Any]:
    """Restore transcript items from the session's history provider, as client-facing items.

    User-authenticated callers supply private session and actor identifiers. Paused approvals are
    held in the template's separate checkpoint session, so this reader never reports interrupts.
    """
    from agent_framework import Message

    from databricks_agentkit.microsoft_agent_framework.messages import message_items
    from databricks_agentkit.microsoft_agent_framework.sessions import history_provider

    provider = history_provider(session_id, actor)
    messages: list[Message] = await provider.get_messages(session_id)
    names: dict[str, str] = {}
    items = []
    for index, message in enumerate(messages):
        for part, data in enumerate(message_items(message, names)):
            items.append({"item_id": f"{message.message_id or index}:{part}", "data": data})
    return {"session_id": session_id, "session_items": items, "interrupts": []}
