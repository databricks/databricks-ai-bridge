"""Agents SDK model for AI Gateway chat completions, with Claude reasoning round-trip."""

import importlib
from typing import Any


def chat_model(model: str) -> Any:
    """Return the Agents SDK model for ``model`` on the default OpenAI client.

    Pass the result to ``Agent(model=...)`` after ``set_default_openai_client``. With a
    ``databricks-openai`` release that has ``DatabricksChatCompletionsModel``, Claude 5.x replies
    stream as text with reasoning as a separate item, and each reasoning signature is sent back on
    the next turn. Older releases get the model name, which the SDK resolves as before.
    """
    # Looked up by name: not in databricks-openai 0.17.1 and earlier, so a static import would type
    # check on some resolved versions and not others.
    try:
        databricks_agents = importlib.import_module("databricks_openai.agents")
    except ImportError:
        return model
    model_class = getattr(databricks_agents, "DatabricksChatCompletionsModel", None)
    if model_class is None:
        return model
    # The SDK has no public getter for the client set by set_default_openai_client.
    from agents.models import _openai_shared

    client = _openai_shared.get_default_openai_client()
    if client is None:
        return model
    return model_class(model=model, openai_client=client)
