"""Genie One (Databricks managed MCP) as smolagents tools.

Genie One answers natural-language questions over the Unity Catalog data the caller can access. Its MCP server is
asynchronous (`genie_ask` starts a response, `genie_poll_response` tracks it), so the toolkit exposes:

- `genie_ask_and_wait`: ask and wait in one tool call, returning the answer, the SQL it ran and a deep link;
- `genie_get_query_result`: the rows of one query from that answer.

The raw ask/poll/cancel tools stay internal, which saves the model many tool calls and tokens.
"""

from __future__ import annotations

from typing import Any

from databricks_smolagents._mcp import McpServerSpec, McpServerToolkit, McpTool

__all__ = ["GenieOneToolkit", "genie_one_url"]

GENIE_ONE_SERVICE = "system.ai.genie_one_mcp"


def genie_one_url(workspace_client: Any) -> str:
    """Unity Gateway URL of the Genie One managed MCP server."""
    host = workspace_client.config.host.rstrip("/")
    return f"{host}/ai-gateway/mcp-services/{GENIE_ONE_SERVICE}?o={workspace_client.get_workspace_id()}"


class GenieAskTool(McpTool):
    name = "genie_ask_and_wait"
    description = (
        "Ask Databricks Genie One a natural-language question about the data in Databricks and wait for its answer. "
        "Returns a dict with status, final_answer (markdown), deep_link, conversation_id, response_id and "
        "query_items (item_id and the SQL Genie ran). Pass conversation_id to ask a follow-up in the same "
        "conversation. Use genie_get_query_result to get the rows of a query item."
    )
    inputs = {
        "question": {"type": "string", "description": "The natural-language data question."},
        "conversation_id": {
            "type": "string",
            "description": "Optional ID of an earlier Genie conversation, for a follow-up question.",
            "nullable": True,
        },
    }
    output_type = "object"

    def forward(self, question: str, conversation_id: str | None = None):
        import os
        import time

        config = self.mcp_config
        terminal = ("completed", "incomplete", "failed")
        budget = float(config["timeout_s"])
        step_end = os.environ.get("DATABRICKS_SMOLAGENTS_STEP_DEADLINE")
        if step_end:
            # In the sandbox: Genie calls in one code action share its time, and stop 15 s before it ends.
            budget = min(budget, float(step_end) - time.time() - 15)
            if budget < 5:
                status = "timed_out: not enough time left in this code action to ask Genie; ask in a new step"
                return self._answer({}, status, None, None)
        deadline = time.monotonic() + budget  # covers connecting, the ask and every poll
        timed_out = "timed_out_after_" + str(int(budget)) + "s"
        arguments = {"question": question}
        if conversation_id:
            arguments["conversation_id"] = conversation_id
        try:
            session = self._mcp_open(connect_timeout=max(1.0, deadline - time.monotonic()))
        except RuntimeError:
            if time.monotonic() < deadline:
                raise
            return self._answer({}, timed_out, None, None)
        state, conv, resp, status = {}, None, None, None
        try:
            try:
                state = session.call(
                    "genie_ask", arguments, timeout=max(1.0, deadline - time.monotonic())
                )
                conv, resp = state.get("conversation_id"), state.get("response_id")
                status = state.get("status")
                while status not in terminal and conv and resp:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    time.sleep(min(float(config["poll_interval_s"]), left))
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    state = session.call(
                        "genie_poll_response",
                        {"conversation_id": conv, "response_id": resp},
                        timeout=max(1.0, left),
                    )
                    status = state.get("status")
            except RuntimeError:
                if time.monotonic() < deadline:
                    raise
                status = None  # the request ran into the deadline: report a timeout, not an error
            if status not in terminal and status is not None and not (conv and resp):
                # Nothing to poll: report what Genie returned instead of waiting for nothing.
                status = f"failed: Genie One returned status {status!r} without a conversation_id and response_id"
            elif status not in terminal:
                if conv:
                    self._cancel(session, conv)
                status = timed_out
        except BaseException:
            # Don't leave Genie working on a question nobody will read; the original error still propagates.
            if conv:
                self._cancel(session, conv)
            raise
        finally:
            session.close(timeout=10)
        return self._answer(state, status, conv, resp)

    def _answer(self, state, status, conv, resp):
        query_items = []
        for item in (state.get("query_items") or [])[:10]:
            query_items.append(
                {"item_id": item.get("item_id"), "sql": self._clip(item.get("sql"), 4000)}
            )
        return {
            "status": status,
            "final_answer": self._clip(
                state.get("final_answer"), int(self.mcp_config["max_answer_chars"])
            ),
            "deep_link": state.get("deep_link"),
            "conversation_id": conv,
            "response_id": resp,
            "query_items": query_items,
        }

    def _cancel(self, session, conversation_id):
        try:
            session.call("genie_cancel_response", {"conversation_id": conversation_id}, timeout=10)
        except Exception as error:  # noqa: BLE001  (cancellation is best effort)
            if self._passes_through(error):
                raise


class GenieQueryResultTool(McpTool):
    name = "genie_get_query_result"
    description = (
        "Get the columns and rows of one query from a Genie answer: pass the conversation_id and response_id from "
        "genie_ask_and_wait and the item_id of one of its query_items. Rows are capped; check total_row_count and "
        "truncated."
    )
    inputs = {
        "conversation_id": {
            "type": "string",
            "description": "conversation_id from genie_ask_and_wait.",
        },
        "response_id": {"type": "string", "description": "response_id from genie_ask_and_wait."},
        "item_id": {"type": "string", "description": "item_id of one of the query_items."},
    }
    output_type = "object"

    def forward(self, conversation_id: str, response_id: str, item_id: str):
        import os
        import time

        limit = int(self.mcp_config["max_rows"])
        budget = None
        step_end = os.environ.get("DATABRICKS_SMOLAGENTS_STEP_DEADLINE")
        if (
            step_end
        ):  # in the sandbox: like genie_ask_and_wait, finish 15 s before the code action ends
            budget = float(step_end) - time.time() - 15
            if budget < 5:
                return {
                    "columns": None,
                    "rows": [],
                    "total_row_count": None,
                    "truncated": False,
                    "statement_state": "not_fetched: not enough time left in this code action; fetch in a new step",
                }
            deadline = time.monotonic() + budget
        session = self._mcp_open(connect_timeout=budget)
        try:
            result = session.call(
                "genie_get_query_result",
                {
                    "conversation_id": conversation_id,
                    "response_id": response_id,
                    "item_id": item_id,
                },
                timeout=max(1.0, deadline - time.monotonic()) if budget is not None else None,
            )
        finally:
            session.close(timeout=10)
        rows = result.get("rows") or []
        return {
            "columns": result.get("columns"),
            "rows": rows[:limit],
            "total_row_count": result.get("total_row_count"),
            "truncated": bool(result.get("truncated")) or len(rows) > limit,
            "statement_state": result.get("statement_state"),
        }


GENIE_ONE = McpServerSpec(
    name="Genie One",
    url=genie_one_url,
    tools=(GenieAskTool, GenieQueryResultTool),
    permission_hint=(
        f"Grant the identity EXECUTE on the {GENIE_ONE_SERVICE} service and access to the data; a Databricks App "
        "acting as the user also needs the genie, ai-gateway, sql and catalog read scopes."
    ),
    availability_hint="Check that Genie One is enabled for this workspace.",
    settings={
        "timeout_s": 300,
        "poll_interval_s": 3,
        "call_timeout_s": 120,
        "max_rows": 100,
        "max_answer_chars": 8000,
    },
)


class GenieOneToolkit(McpServerToolkit):
    """smolagents tools for Databricks Genie One.

    Args:
        workspace_client: The `WorkspaceClient` the tools use on the host. Defaults to `WorkspaceClient()` (the
            SDK's unified auth). Inside a sandbox the tools use the sandbox's own credential.
        timeout_s: The most a `genie_ask_and_wait` call takes, connecting and polling included (default 300). Inside
            the sandbox, Genie calls in one code action share its `execution_timeout` and stop 15 s before it ends.
        poll_interval_s: Seconds between status checks (default 3).
        call_timeout_s: How long one Genie One request may take before it fails (default 120).
        max_rows: Rows returned by `genie_get_query_result` (default 100).
        max_answer_chars: Characters of the answer returned (default 8000).

    Example:
        ```python
        from databricks.sdk import WorkspaceClient
        from smolagents import ToolCallingAgent
        from databricks_smolagents import DatabricksModel, GenieOneToolkit

        w = WorkspaceClient(profile="my-profile")
        agent = ToolCallingAgent(
            tools=GenieOneToolkit(workspace_client=w).get_tools(),
            model=DatabricksModel("system.ai.claude-sonnet-5", workspace_client=w),
        )
        agent.run("Which product line grew fastest last quarter?")
        ```
    """

    spec = GENIE_ONE
