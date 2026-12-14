# Databricks notebook source
# MAGIC %md
# MAGIC # smolagents on Databricks
# MAGIC
# MAGIC A Hugging Face smolagents agent that runs entirely on Databricks:
# MAGIC - **models** from Unity Gateway (`DatabricksModel`);
# MAGIC - **data** through Genie One (`GenieOneToolkit`);
# MAGIC - **code** the agent writes, run in a Databricks Sandbox (`DatabricksSandboxExecutor`);
# MAGIC - **traces** in an MLflow experiment.
# MAGIC
# MAGIC It runs as the notebook's identity: no tokens or secrets to configure.

# COMMAND ----------

dbutils.widgets.text("model", "system.ai.claude-sonnet-5")

# COMMAND ----------

# MAGIC %pip install --quiet "databricks-smolagents[sandbox,mcp]"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json

import mlflow
from databricks.sdk import WorkspaceClient
from smolagents import CodeAgent, ToolCallingAgent

from databricks_smolagents import DatabricksModel, DatabricksSandboxExecutor, GenieOneToolkit

w = WorkspaceClient()  # the notebook's identity
me = w.current_user.me().user_name
model_name = dbutils.widgets.get("model")

mlflow.set_experiment(f"/Users/{me}/smolagents-traces")
mlflow.smolagents.autolog()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Ask your data with Genie One

# COMMAND ----------

genie_tools = GenieOneToolkit(workspace_client=w).get_tools()
data_agent = ToolCallingAgent(
    tools=genie_tools,
    model=DatabricksModel(model_name, workspace_client=w),
    max_steps=6,
)
data_answer = data_agent.run(
    "Using Genie, which 3 pickup zip codes have the most trips in samples.nyctaxi.trips, and how many trips each?"
)
print(data_answer)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Analyse it with code in a Databricks Sandbox

# COMMAND ----------

with CodeAgent(
    tools=genie_tools,
    model=DatabricksModel(model_name, workspace_client=w),
    executor=DatabricksSandboxExecutor(workspace_client=w, additional_imports=["pandas"]),
    additional_authorized_imports=["pandas"],
    max_steps=8,
) as analysis_agent:
    analysis_answer = analysis_agent.run(
        "Use genie_ask_and_wait to get the number of trips per pickup zip code in samples.nyctaxi.trips for the "
        "top 10 zip codes, then use genie_get_query_result for the rows. Load them into a pandas DataFrame and "
        "return the share of trips (in percent, 1 decimal) of the top zip code among those 10."
    )
print(analysis_answer)

# COMMAND ----------

summary = {"identity": me, "data_answer": str(data_answer)[:500], "analysis_answer": str(analysis_answer)[:500]}
dbutils.notebook.exit(json.dumps(summary))
