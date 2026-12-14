"""Live: DatabricksSandboxExecutor, alone and under CodeAgent on each model family."""

from __future__ import annotations

import pytest
from smolagents import CodeAgent, FinalAnswerTool, Tool, tool
from smolagents.utils import AgentError

from databricks_smolagents import DatabricksModel, DatabricksSandboxExecutor
from databricks_smolagents import sandbox as sb
from databricks_smolagents.executor import CREATED_BY_TAG

FAMILIES = ["claude", "gpt", "gemini"]


@pytest.fixture(scope="module")
def executor(w):
    ex = DatabricksSandboxExecutor(
        workspace_client=w, additional_imports=["numpy", "pandas", "tabulate"]
    )
    yield ex
    ex.cleanup()


def test_smoke_sandbox_identity(w, identity):
    """One sandbox per auth mode: it runs code and its built-in credential is the creator's identity."""
    ex = DatabricksSandboxExecutor(workspace_client=w)
    try:
        out = ex(
            "from databricks.sdk import WorkspaceClient\nWorkspaceClient().current_user.me().user_name"
        )
        assert out.output.strip("'\"") == identity
    finally:
        ex.cleanup()


def test_state_persists_across_steps(executor):
    executor("import pandas as pd\ndf = pd.DataFrame({'x': [1, 2, 3]})")
    assert executor("int(df.x.sum())").output == "6"


def test_installed_package_is_importable(executor):
    assert "tabulate" in executor.installed_packages
    assert (
        "a |"
        in executor(
            "import tabulate\nprint(tabulate.tabulate([[1]], headers=['a'], tablefmt='github'))"
        ).logs
    )


def test_errors_and_final_answer(executor):
    executor.send_tools({"final_answer": FinalAnswerTool()})
    with pytest.raises(AgentError, match="KeyError"):
        executor("{}['missing']")
    out = executor("final_answer({'ok': True, 'n': 3})")
    assert out.is_final_answer and out.output == {"ok": True, "n": 3}


def test_crash_recovery(executor):
    executor.send_tools({"final_answer": FinalAnswerTool()})
    with pytest.raises(AgentError, match="restarted"):
        executor("import os\nos._exit(1)")
    assert executor("final_answer(1 + 1)").output == 2


@tool
def get_rate(currency: str) -> float:
    """Exchange rate of a currency to USD.

    Args:
        currency: ISO currency code, e.g. EUR.
    """
    return {"EUR": 1.1, "GBP": 1.3}.get(currency.upper(), 1.0)


@pytest.mark.parametrize("family", FAMILIES)
def test_code_agent(w, models, executor, family):
    agent = CodeAgent(
        tools=[get_rate],
        model=DatabricksModel(models[family], workspace_client=w),
        executor=executor,
        additional_authorized_imports=["numpy", "pandas"],
        max_steps=6,
    )
    answer = agent.run(
        "Convert 250 EUR and 100 GBP to USD using get_rate. Return the total as a float."
    )
    assert abs(float(answer) - 405.0) < 0.01


class WarehouseSQLTool(Tool):
    """Runs inside the sandbox and queries a SQL warehouse with the sandbox's own Databricks credential."""

    name = "run_sql"
    description = "Run a read-only SQL query on Databricks and return the rows as a list of lists."
    inputs = {"query": {"type": "string", "description": "A SQL SELECT statement"}}
    output_type = "array"

    # smolagents ships a tool into a remote sandbox as source code with its *class* attributes (instance attributes
    # set in __init__ are lost), so configuration lives on the class.
    warehouse_id = ""

    def forward(self, query: str):
        from databricks.sdk import WorkspaceClient

        w = WorkspaceClient(product="databricks-smolagents", product_version="0.1.0")
        result = w.statement_execution.execute_statement(
            statement=query, warehouse_id=self.warehouse_id, wait_timeout="50s"
        )
        return result.result.data_array if result.result else []


def _sql_tool(warehouse_id: str) -> WarehouseSQLTool:
    WarehouseSQLTool.warehouse_id = warehouse_id
    return WarehouseSQLTool()


def test_code_agent_queries_unity_catalog_from_the_sandbox(w, models, executor, warehouse_id):
    agent = CodeAgent(
        tools=[_sql_tool(warehouse_id)],
        model=DatabricksModel(models["claude"], workspace_client=w),
        executor=executor,
        max_steps=6,
    )
    answer = agent.run(
        "Using run_sql, count the rows in samples.nyctaxi.trips where trip_distance > 10. Return the count as an int."
    )
    # The integration is under test, not the data: check that the tool ran in the sandbox without an error and that
    # an answer of the right shape came back. The value itself is not compared.
    steps = [step for step in agent.memory.steps if getattr(step, "code_action", None)]
    assert any("run_sql(" in step.code_action and step.error is None for step in steps)
    assert int(answer) >= 0


def test_cleanup_leaves_no_sandbox(w):
    ex = DatabricksSandboxExecutor(workspace_client=w)
    name = ex.sandbox_name
    ex.cleanup()
    mine = [
        s.name
        for s in w.sandbox.list_sandboxes()
        if sb.tags_of(s).get(CREATED_BY_TAG) == "smolagents"
    ]
    assert name not in mine


def test_same_code_agent_runs_twice(w, models, executor):
    """A chat UI reruns one agent: tools are re-sent each run and final_answer must keep working (smolagents #2873)."""
    agent = CodeAgent(
        tools=[get_rate],
        model=DatabricksModel(models["claude"], workspace_client=w),
        executor=executor,
        max_steps=4,
    )
    for _ in range(2):
        answer = agent.run("Return get_rate('EUR') as a float, using the tool.")
        assert isinstance(answer, float)
