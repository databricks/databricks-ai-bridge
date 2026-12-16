"""Links to MLflow pages in a Databricks workspace UI.

Paths match the workspace's MLflow routes: an evaluation run's page is
`/ml/experiments/<id>/evaluation-runs/<run>/details`, and `compare=true&compareRuns=<runs>` opens it
in comparison mode with that run as the baseline. The traces table is `/ml/experiments/<id>/traces`,
and `selectedEvaluationId` opens one trace in it. `o` selects the workspace on hosts that serve
more than one.
"""

from __future__ import annotations

import dataclasses
from urllib.parse import quote, urlencode

from databricks_agentbricks.clients import sdk_session_cache

# A cheap authenticated call whose response names the workspace that served it.
_ORG_ID_PROBE = "/api/2.0/preview/scim/v2/Me"
_ORG_ID_HEADER = "X-Databricks-Org-Id"


@dataclasses.dataclass(frozen=True)
class MlflowUi:
    host: str
    org_id: str | None = None

    def evaluation_run(
        self, experiment_id: str, run_id: str, *, compared_with: tuple[str, ...] = ()
    ) -> str:
        """The run's evaluation page; with `compared_with`, those runs compared against this one."""
        return self._url(
            f"{_segment(experiment_id)}/evaluation-runs/{_segment(run_id)}/details",
            compare="true" if compared_with else None,
            compareRuns=",".join(compared_with) or None,
        )

    def traces(self, experiment_id: str, trace_id: str | None = None) -> str:
        """The experiment's traces table, opened on `trace_id` when given."""
        return self._url(f"{_segment(experiment_id)}/traces", selectedEvaluationId=trace_id)

    def _url(self, path: str, **params: str | None) -> str:
        query = {"o": self.org_id} if self.org_id else {}
        query.update({name: value for name, value in params.items() if value})
        suffix = f"?{urlencode(query)}" if query else ""
        return f"{self.host.rstrip('/')}/ml/experiments/{path}{suffix}"


def _segment(value: str) -> str:
    return quote(str(value), safe="")


def workspace_ui(tracking_uri: str) -> MlflowUi | None:
    """The MLflow UI for a `databricks` tracking URI, or `None` for any other tracking store."""
    if tracking_uri.split(":", 1)[0] != "databricks":
        return None
    try:
        from mlflow.utils.databricks_utils import get_databricks_host_creds

        credentials = get_databricks_host_creds(tracking_uri)
    except Exception:  # A link is a convenience; never fail the command over it.
        return None
    host = getattr(credentials, "host", None)
    if not host:
        return None
    org_id = sdk_session_cache.cached_host_value(
        "workspace-org-id", host, lambda: _fetch_org_id(credentials)
    )
    return MlflowUi(host=host, org_id=org_id)


def _fetch_org_id(credentials: object) -> str | None:
    """The workspace ID the host reports.

    A profile's `workspace_id`, which the SDK and MLflow read, can name a different workspace than
    the host serves, and then the UI opens the wrong one; the response header is authoritative.
    """
    try:
        from mlflow.utils.rest_utils import http_request

        response = http_request(
            host_creds=credentials, endpoint=_ORG_ID_PROBE, method="GET", max_retries=0, timeout=10
        )
    except Exception:
        return None
    value = response.headers.get(_ORG_ID_HEADER) if response.ok else None
    return value.strip() if value and value.strip().isdigit() else None
