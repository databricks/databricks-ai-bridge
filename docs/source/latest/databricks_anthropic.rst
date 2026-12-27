Databricks Anthropic Integrations Python API
============================================

Run Claude Managed Agents self-hosted sessions in Databricks Sandbox: each session's tools run in their own sandbox
with a Databricks identity, governed by Unity Catalog.

Setup:
   Install ``databricks-anthropic``. The ``mcp`` extra adds the Genie One tools.

   .. code-block:: bash

      pip install -U 'databricks-anthropic[mcp]'

   If you are outside Databricks, sign in with a Databricks CLI profile:

   .. code-block:: bash

      databricks auth login --host https://<your-workspace-url> --profile <profile-name>

.. automodule:: databricks_anthropic
   :members:
   :undoc-members:
   :show-inheritance:

Databricks managed MCP servers as custom tools
----------------------------------------------

.. automodule:: databricks_anthropic.sandbox.mcp
   :members: genie_one_server, genie_one_mcp_url, alist_mcp_custom_tools, check_custom_tool_rules

Per-identity long-term memory
-----------------------------

.. automodule:: databricks_anthropic.sandbox.memory
   :members:
   :undoc-members:
