"""Agent tools package.

Every module here is auto-imported, and every ADK tool it defines at module level (for example a
``FunctionTool`` wrapping a function) is collected by ``all_tools()``. Drop a new ``*.py`` into this
folder that defines a ``FunctionTool`` and it's picked up automatically; no wiring to edit.
``create_agent`` uses ``all_tools()``.
"""

import importlib
import inspect
import pkgutil

from google.adk.tools import BaseTool


def all_tools() -> list[BaseTool]:
    """Every ADK tool defined across the modules in this package."""
    tools: list[BaseTool] = []
    for module in pkgutil.iter_modules(__path__):
        mod = importlib.import_module(f"{__name__}.{module.name}")
        for _, obj in inspect.getmembers(mod, lambda o: isinstance(o, BaseTool)):
            if obj not in tools:  # a tool imported into several modules is collected once
                tools.append(obj)
    return tools
