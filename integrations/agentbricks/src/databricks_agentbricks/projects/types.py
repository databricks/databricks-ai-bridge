"""Framework and server selections shared by the Agent Bricks CLI and project manifests."""

from __future__ import annotations

from enum import Enum

from databricks_agentbricks.errors import AgentCliError


class AgentFramework(str, Enum):
    """Frameworks supported by Agent Bricks project templates and adapters."""

    LANGGRAPH = "langgraph"
    OPENAI = "openai"
    GOOGLE_ADK = "google-adk"

    def __str__(self) -> str:
        return self.value


# Framework -> display label for user-facing text (prompts, help, errors).
FRAMEWORK_LABELS = {
    AgentFramework.LANGGRAPH: "LangGraph",
    AgentFramework.OPENAI: "OpenAI Agents SDK",
    AgentFramework.GOOGLE_ADK: "Google ADK",
}


class AgentServer(str, Enum):
    """HTTP server ownership selected when an Agent Bricks project is created."""

    AGENTBRICKS = "agentbricks"
    CUSTOM = "custom"

    def __str__(self) -> str:
        return self.value


def or_join(items: list[str]) -> str:
    """Join items into a human-readable phrase: "a", "a or b", or "a, b, or c"."""
    if len(items) <= 1:
        return items[0] if items else ""
    if len(items) == 2:
        return f"{items[0]} or {items[1]}"
    return ", ".join(items[:-1]) + f", or {items[-1]}"


def framework_values_phrase() -> str:
    """The framework values for help and error text: "langgraph, openai, or google-adk"."""
    return or_join([framework.value for framework in AgentFramework])


def parse_framework(value: object) -> AgentFramework:
    """Validate a framework selection without exposing Enum errors to CLI users."""
    if isinstance(value, str):
        try:
            return AgentFramework(value)
        except ValueError:
            pass
    rendered = repr(str(value)) if isinstance(value, str) else "missing"
    raise AgentCliError(
        f"Unsupported Agent Bricks framework {rendered}.",
        hint=f"Supported frameworks: {', '.join(framework.value for framework in AgentFramework)}.",
    )


def parse_server(value: object) -> AgentServer:
    """Validate a server selection without exposing Enum errors to CLI users."""
    if isinstance(value, str):
        try:
            return AgentServer(value)
        except ValueError:
            pass
    rendered = repr(str(value)) if isinstance(value, str) else "missing"
    raise AgentCliError(
        f"Unsupported Agent Bricks server {rendered}.",
        hint=f"Supported servers: {', '.join(server.value for server in AgentServer)}.",
    )
