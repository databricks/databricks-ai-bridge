"""Sample tool. A working example; add your own tools as new files in this package.

Wrap a function in an ADK ``FunctionTool`` and it becomes an agent tool (named after the function,
described by its docstring); the package auto-collects it via ``all_tools()``, which
``create_agent`` uses.
"""

from datetime import datetime

from google.adk.tools import FunctionTool


def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.now().isoformat()


get_current_time_tool = FunctionTool(get_current_time)
