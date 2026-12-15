"""MLflow experiment discovery and Apps trace-resource reconciliation.

This module owns the tracing adapter boundary shared by deploy and tracing commands. MLflow is
imported lazily; the injected client remains render-free and leaves deployment phase decisions to
the tracing provisioner.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from databricks_agentbricks.clients.api_client_provider import ApiClientProvider
from databricks_agentbricks.clients.apps_client import AppsClient
from databricks_agentbricks.errors import AgentCliError


class TraceTableKind(str, Enum):
    """The kind of UC OTEL base table backing an experiment's traces."""

    SPANS = "spans"
    LOGS = "logs"
    ANNOTATIONS = "annotations"
    METRICS = "metrics"


@dataclass(frozen=True)
class TraceTable:
    """One UC OTEL base table and its fully qualified name."""

    kind: TraceTableKind
    full_name: str


# A UC-linked experiment carries this destination tag (2-part for schema links, 3-part for
# table-prefix ones). Managed experiments do not.
_UC_TRACE_TAG = "mlflow.experiment.databricksTraceDestinationPath"
_UC_TRACE_SPAN_TAG = "mlflow.experiment.databricksTraceSpanStorageTable"
_UC_TRACE_LOG_TAG = "mlflow.experiment.databricksTraceLogStorageTable"
_UC_TRACE_ANNOTATION_TAG = "mlflow.experiment.databricksTraceAnnotationStorageTable"
_UC_TRACE_METRIC_TAG = "mlflow.experiment.databricksTraceMetricStorageTable"


@dataclass(frozen=True)
class MLflowTraceTables:
    """UC OTEL base tables backing an experiment; fields are absent for managed storage."""

    spans: Optional[str] = None
    logs: Optional[str] = None
    annotations: Optional[str] = None
    metrics: Optional[str] = None

    def otel_tables(self) -> list[TraceTable]:
        """Return present base tables in the stable order used for app-resource grants."""
        return [
            TraceTable(kind=kind, full_name=name)
            for kind, name in (
                (TraceTableKind.SPANS, self.spans),
                (TraceTableKind.LOGS, self.logs),
                (TraceTableKind.ANNOTATIONS, self.annotations),
                (TraceTableKind.METRICS, self.metrics),
            )
            if name
        ]

    def __bool__(self) -> bool:
        return bool(self.otel_tables())


def _metrics_table_from_destination(tags: dict[str, Any]) -> Optional[str]:
    """Derive the metrics base-table name because MLflow does not currently tag it directly."""
    parts = (tags.get(_UC_TRACE_TAG) or "").split(".")
    if len(parts) == 3:
        return f"{'.'.join(parts)}_otel_metrics"
    if len(parts) == 2:
        return f"{'.'.join(parts)}.mlflow_experiment_trace_otel_metrics"
    return None


def uc_trace_tables(experiment: Any) -> MLflowTraceTables:
    """Discover the writable UC OTEL base tables for an MLflow experiment.

    Per-kind tags are authoritative when present. Older layouts expose only a destination path, in
    which case the conventional table names are derived. Managed experiments return an empty value.
    """
    tags = getattr(experiment, "tags", None) or {}
    if _UC_TRACE_TAG not in tags:
        return MLflowTraceTables()
    tables = MLflowTraceTables(
        spans=tags.get(_UC_TRACE_SPAN_TAG) or None,
        logs=tags.get(_UC_TRACE_LOG_TAG) or None,
        annotations=tags.get(_UC_TRACE_ANNOTATION_TAG) or None,
        metrics=tags.get(_UC_TRACE_METRIC_TAG) or _metrics_table_from_destination(tags),
    )
    if tables.spans or tables.logs or tables.annotations:
        return tables
    parts = (tags.get(_UC_TRACE_TAG) or "").split(".")
    if len(parts) == 3:
        prefix = ".".join(parts)
        return MLflowTraceTables(
            spans=f"{prefix}_otel_spans",
            logs=f"{prefix}_otel_logs",
            annotations=f"{prefix}_otel_annotations",
            metrics=f"{prefix}_otel_metrics",
        )
    if len(parts) == 2:
        base = ".".join(parts)
        return MLflowTraceTables(
            spans=f"{base}.mlflow_experiment_trace_otel_spans",
            logs=f"{base}.mlflow_experiment_trace_otel_logs",
            annotations=f"{base}.mlflow_experiment_trace_otel_annotations",
            metrics=f"{base}.mlflow_experiment_trace_otel_metrics",
        )
    return MLflowTraceTables()


def _mlflow():
    """Import MLflow lazily so unrelated CLI commands do not pay its startup cost."""
    import mlflow  # noqa: PLC0415 - intentional lazy import

    return mlflow


def _workspace_uri(profile: Optional[str]) -> str:
    """MLflow tracking URI for the selected Databricks profile."""
    return f"databricks://{profile}" if profile else "databricks"


def _set_tracking_uri(mlflow, profile: Optional[str]) -> None:
    """Point MLflow at the selected workspace."""
    mlflow.set_tracking_uri(_workspace_uri(profile))


@dataclass(frozen=True)
class ResolvedTraceExperiment:
    """A workspace experiment id and any UC OTEL base tables backing its traces."""

    experiment_id: str
    tables: MLflowTraceTables
    # Outcome of linking a NEWLY created experiment to UC, set only on the create path (so an
    # unchanged experiment carries no note): why it stayed a managed workspace experiment, or a
    # warning that the link landed despite reporting an error.
    uc_note: Optional[str] = None


def create_experiment_idempotent(
    profile: Optional[str], client: Any, name: str
) -> ResolvedTraceExperiment:
    """Resolve an experiment by name or create it, including its parent directory when needed."""
    mlflow = _mlflow()
    _set_tracking_uri(mlflow, profile)
    provision, _ = _get_or_create_experiment(mlflow, client, name)
    return provision


def _get_or_create_experiment(
    mlflow: Any, client: Any, name: str
) -> tuple[ResolvedTraceExperiment, bool]:
    """Resolve an experiment by name or create it (with its parent dir); the bool says "created"."""
    experiment = mlflow.get_experiment_by_name(name)
    if experiment:
        return (
            ResolvedTraceExperiment(
                experiment_id=experiment.experiment_id, tables=uc_trace_tables(experiment)
            ),
            False,
        )
    parent = name.rsplit("/", 1)[0]
    if parent:
        client.ensure_workspace_dir(parent)
    created = ResolvedTraceExperiment(
        experiment_id=mlflow.create_experiment(name), tables=MLflowTraceTables()
    )
    return created, True


@dataclass(frozen=True)
class UcTraceDefaults:
    """The UC location a fresh experiment's traces go to, derived from the default catalog."""

    catalog: str
    schema: str


# The schema under the default catalog that fresh experiments' traces are linked to. `default` is
# the schema the default-catalog setting itself assumes for unqualified names, exists in every UC
# catalog, and needs no CREATE SCHEMA of the deploying user.
_DEFAULT_CATALOG_TRACE_SCHEMA = "default"

# Catalog names that mean "no Unity Catalog" even though the setting is configured (the same
# legacy names the default-namespace setting itself recognizes).
_LEGACY_CATALOG_NAMES = frozenset({"hive_metastore", "spark_catalog"})


def _read_default_catalog(workspace: Any) -> tuple[Optional[str], Optional[str]]:
    """Read the default catalog from the workspace settings API, or a short reason it can't
    back UC tracing.

    The default-namespace setting is authoritative; a workspace that never configured it still
    resolves unqualified names through the metastore assignment's default catalog (the platform's
    own fallback order), so that value backs UC tracing too. Both reads are None-safe for every
    oddity the APIs can return (unset setting, non-string value, unassigned metastore); a read
    failure is a reason, never an exception, so a deploy never fails over detection.
    """
    try:
        setting = workspace.settings.default_namespace.get()
    except Exception:  # noqa: BLE001 - unset or unreadable: the assignment answers either way
        return _assigned_default_catalog(workspace)
    catalog = getattr(getattr(setting, "namespace", None), "value", None)
    if not isinstance(catalog, str) or not catalog:
        return _assigned_default_catalog(workspace)
    if catalog in _LEGACY_CATALOG_NAMES:
        return None, "the workspace's default catalog is not in Unity Catalog"
    return catalog, None


def _assigned_default_catalog(workspace: Any) -> tuple[Optional[str], Optional[str]]:
    """Read the metastore assignment's default catalog, or a short reason none backs UC tracing.

    This is what unqualified names resolve through when the default-namespace setting was never
    configured, so it is the last source of a UC tracing default. A workspace with no metastore
    assignment has no Unity Catalog at all.
    """
    # Lazy import: this module loads at CLI startup and the SDK import costs most of a second.
    from databricks.sdk.errors import NotFound  # noqa: PLC0415

    try:
        assignment = workspace.metastores.current()
    except NotFound:
        return None, "the workspace has no default catalog"
    except Exception as exc:  # noqa: BLE001 - unreadable means unavailable, never a deploy failure
        return None, f"the workspace's default catalog could not be read ({exc})"
    catalog = getattr(assignment, "default_catalog_name", None)
    if not isinstance(catalog, str) or not catalog:
        return None, "the workspace has no default catalog"
    if catalog in _LEGACY_CATALOG_NAMES:
        return None, "the workspace's default catalog is not in Unity Catalog"
    return catalog, None


def resolve_uc_trace_defaults(client: Any) -> tuple[Optional[UcTraceDefaults], Optional[str]]:
    """The workspace's UC tracing default when a default catalog is available.

    MLflow's UC tracing needs a governed location to write to; reads resolve their own compute
    (MLflow's managed compute, or an explicit `--warehouse` / env var), so only the catalog
    gates the link.
    """
    catalog, why_not = _read_default_catalog(client.workspace_client)
    if catalog is None:
        return None, why_not
    return (UcTraceDefaults(catalog=catalog, schema=_DEFAULT_CATALOG_TRACE_SCHEMA), None)


# Warehouse lifecycle states that cannot serve a read (the raw API values, stable across the
# pinned databricks-sdk range). The default-warehouse setting can outlive its warehouse, so a
# gone or going one must read as no default.
_DELETED_WAREHOUSE_STATES = frozenset({"DELETED", "DELETING"})


def read_default_warehouse_id(workspace: Any) -> Optional[str]:
    """Read the workspace's default SQL warehouse, when one is set and still usable.

    This backs the read path's last automatic warehouse (with no default either, the read is
    sent with no warehouse and MLflow's managed compute serves it). The setting's value is
    confirmed against the warehouses API because it can outlive its warehouse: a warehouse
    that is gone, being deleted, or unreadable - including one the caller cannot even see -
    is no default, never a failed read.
    """
    try:
        setting = workspace.settings.default_warehouse_id.get()
    except Exception:  # noqa: BLE001 - unset or unreadable: no default
        return None
    warehouse_id = getattr(getattr(setting, "string_val", None), "value", None)
    if not isinstance(warehouse_id, str) or not warehouse_id:
        return None
    try:
        warehouse = workspace.warehouses.get(warehouse_id)
    except Exception:  # noqa: BLE001 - gone or not visible to the caller: a stale setting
        return None
    # The SDK models state as an enum; the raw value also covers a plain-string response.
    state = getattr(warehouse, "state", None)
    state = getattr(state, "value", state)
    if state in _DELETED_WAREHOUSE_STATES:
        return None
    return warehouse_id


# MLflow's v5 locations APIs, reached over REST with the payloads mlflow itself sends: the only
# public link API takes a UC SCHEMA location - one shared table set per schema, and its creation
# is being disabled in production - while the per-experiment TABLE-PREFIX locations are exposed
# only through private client methods that the pinned mlflow floor (3.10.1) does not have.
_V5_TRACE_LOCATIONS_ENDPOINT = "/api/5.0/mlflow/tracing/locations"


class _LinkRejected(Exception):
    """A link failure that proves the experiment was not linked, with the rejection's text.

    Raised when the location create failed (the link request never went out) or the link
    endpoint answered a definitive rejection. Ambiguous failures - 5xx, timeouts, transport
    errors, where the link may have committed with its tags not yet visible - stay plain
    exceptions so the caller keeps the link's outcome unresolved.
    """

    def __init__(self, rejection: Exception) -> None:
        super().__init__(str(rejection))
        self.rejection = rejection


def _unresolvable_workspace_id() -> AgentCliError:
    """The definitive error when no workspace id can be resolved for the table prefix.

    Raised before any link call runs, so the deploy keeps the managed fallback.
    """
    return AgentCliError("Could not resolve the workspace id for the experiment's trace tables.")


def _link_rejections() -> tuple[type[Exception], ...]:
    """The databricks-sdk's 4xx error classes: a REST rejection that cannot have committed.

    ``databricks.sdk.errors.platform`` maps the 4xx statuses to BadRequest (400, with
    InvalidState / InvalidParameterValue), Unauthenticated (401), PermissionDenied (403),
    NotFound (404, with ResourceDoesNotExist), ResourceConflict (409, with Aborted /
    AlreadyExists / ResourceAlreadyExists) and TooManyRequests (429, with ResourceExhausted /
    RequestLimitExceeded). Its 5xx classes (InternalError, NotImplemented,
    TemporarilyUnavailable, DeadlineExceeded) are deliberately absent, as is plain
    DatabricksError, so unmapped statuses and non-Databricks errors (timeouts, transport) stay
    ambiguous - as is Cancelled (499), where the client stopped waiting but the server may have
    committed the link anyway.
    """
    # Lazy import: this module loads at CLI startup and the SDK import costs most of a second.
    from databricks.sdk.errors import (  # noqa: PLC0415
        BadRequest,
        NotFound,
        PermissionDenied,
        ResourceConflict,
        TooManyRequests,
        Unauthenticated,
    )

    return (
        BadRequest,
        Unauthenticated,
        PermissionDenied,
        NotFound,
        ResourceConflict,
        TooManyRequests,
    )


def _link_uc_trace_location(client: Any, experiment_id: str, defaults: UcTraceDefaults) -> None:
    """Point a fresh experiment's traces at its own UC tables through MLflow's v5 locations API.

    CreateLocation provisions the per-experiment ``{prefix}_otel_*`` tables and their GenAI views
    (idempotently, keyed by the location's coordinates); LinkTraceLocation links the experiment and
    stamps the UC table tags that ``uc_trace_tables`` - and the deploy's app grants - read. The
    prefix mirrors MLflow's own per-experiment convention, so no two agents share a table set and
    the workspace id keeps experiment ids from colliding across workspaces sharing a metastore.
    Definitive failures (the create never succeeded, or the link endpoint rejected the request)
    surface as :class:`_LinkRejected` so the caller can keep the managed fallback.
    """
    workspace = client.workspace_client
    workspace_id = workspace.config.workspace_id
    if not (isinstance(workspace_id, str) and workspace_id.isdigit()):
        # Host-metadata discovery can leave the config id unset while authenticated APIs still
        # work, so resolve through the SDK's own discovery - the X-Databricks-Org-Id header on
        # its SCIM Me call, returned as an int (databricks-sdk 0.124.0 and 0.175.0 alike).
        try:
            workspace_id = str(workspace.get_workspace_id())
        except Exception as exc:  # noqa: BLE001 - no link call has run yet, so this is definitive
            raise _LinkRejected(_unresolvable_workspace_id()) from exc
    if not workspace_id.isdigit():
        raise _LinkRejected(_unresolvable_workspace_id())
    location = {
        "catalog_name": defaults.catalog,
        "schema_name": defaults.schema,
        "table_prefix": f"experiment_{workspace_id}_{experiment_id}",
    }
    api = workspace.api_client
    try:
        api.do(
            "POST",
            _V5_TRACE_LOCATIONS_ENDPOINT,
            body={"uc_table_prefix": location},
        )
    except Exception as exc:  # noqa: BLE001 - the link request below never ran
        raise _LinkRejected(exc) from exc
    try:
        api.do(
            "POST",
            f"/api/5.0/mlflow/experiments/{experiment_id}/trace-location:link",
            body={"experiment_id": experiment_id, "uc_table_prefix": location},
        )
    except _link_rejections() as exc:
        raise _LinkRejected(exc) from exc


def _link_with_retries(client: Any, experiment_id: str, defaults: UcTraceDefaults) -> None:
    """Link the experiment, retrying only ambiguous failures with linear backoff.

    A definitive rejection (:class:`_LinkRejected`) is raised at once - the request cannot
    have committed, so a retry would only repeat it. An ambiguous failure may have committed
    with its tags not yet visible, and relinking the same destination is idempotent
    server-side (the link refreshes the table tags), so the retries converge a transient
    failure instead of the deploy paying the unresolvable-outcome error. The last ambiguous
    error is raised when every attempt fails, leaving the outcome to the re-read.
    """
    for attempt in range(_LINK_RETRY_ATTEMPTS):
        try:
            _link_uc_trace_location(client, experiment_id, defaults)
            return
        except _LinkRejected:
            raise
        except Exception:  # noqa: BLE001 - ambiguous; retried below, else re-raised
            if attempt + 1 == _LINK_RETRY_ATTEMPTS:
                raise
            time.sleep(_LINK_RETRY_BACKOFF_S * (attempt + 1))


# Retries for the link call itself when it fails ambiguously (5xx, cancelled, timeout): the
# request may have committed with its tags not yet visible, and relinking the same destination
# is idempotent server-side, so a bounded, linearly backed-off retry converges a transient
# failure before the deploy pays the unresolvable-outcome error. The worst case adds a few
# seconds to a deploy, in line with the tag re-read loop below.
_LINK_RETRY_ATTEMPTS = 3
_LINK_RETRY_BACKOFF_S = 1.0

# Retries for re-reading a just-linked experiment's UC table tags before the link outcome is
# declared unresolvable: the tags drive the app's table grants, so a flaky read gets a bounded
# converge loop (the same shape as the CLI's other retry paths) instead of silently dropping them.
_LINKED_TABLE_READ_ATTEMPTS = 3
_LINKED_TABLE_READ_RETRY_S = 1.0


# Why a re-read stayed unconfirmed when the experiment itself reads back fine: its tags show no
# UC tables. A landed link stamps them, so this says the link is stale or absent - not that the
# read failed - and the caller treats it differently from a read that kept erroring.
_NO_UC_TRACE_TABLES_READ = "the read showed no UC trace tables"


def _linked_tables(mlflow: Any, name: str) -> tuple[Optional[MLflowTraceTables], Optional[str]]:
    """Re-read the experiment's UC table tags, plus why they stayed unconfirmed.

    The link stamps the tags; the re-read turns them into the tables that drive the app's grants.
    Tables are returned only once a read confirms them: a landed link makes an empty tag set
    inconsistent, so an empty read is retried like a failed one rather than accepted as a managed
    experiment. An unconfirmed read returns no tables with the last outcome instead, so the link
    outcome stays unknown to anything that would mistake it for a confirmed result.
    """
    read_error: Optional[str] = None
    for attempt in range(_LINKED_TABLE_READ_ATTEMPTS):
        read_error = None
        try:
            linked = mlflow.get_experiment_by_name(name)
        except Exception as exc:  # noqa: BLE001 - retried here, then reported by the caller
            linked, read_error = None, str(exc)
        if linked is not None:
            tables = uc_trace_tables(linked)
            if tables:
                return tables, None
            # A landed link stamps the UC tags, so an experiment that reads back without them is
            # an unconfirmed read, not a managed experiment.
            read_error = _NO_UC_TRACE_TABLES_READ
        else:
            # The experiment was created moments ago, so a read returning nothing is as
            # unconfirmed as one that errors.
            read_error = read_error or "the experiment was not visible"
        if attempt + 1 < _LINKED_TABLE_READ_ATTEMPTS:
            time.sleep(_LINKED_TABLE_READ_RETRY_S)
    return None, read_error


def _unresolved_link_error(
    location: str, link_error: Optional[Exception], read_error: str
) -> AgentCliError:
    """The recoverable error for a fresh experiment whose UC tables stayed unconfirmed.

    What is known differs - the link call succeeded, or it only raised - so the message says
    which. Both end the same way: the experiment already exists, so rerunning the deploy reads
    its settled tags and applies the grants (keeping the experiment managed if the link never
    landed), instead of the deploy guessing where its traces go.
    """
    rerun = "; rerunning `agentbricks deploy` finishes the setup"
    if link_error is None:
        return AgentCliError(
            f"linking the experiment to {location} succeeded, but its UC trace tables could "
            f"not be confirmed ({read_error}){rerun}"
        )
    return AgentCliError(
        f"linking the experiment to {location} failed ({link_error}) and its UC trace tables "
        f"could not be confirmed ({read_error}){rerun}"
    )


def provision_trace_experiment(
    profile: Optional[str], client: Any, name: str
) -> ResolvedTraceExperiment:
    """Get-or-create the bound experiment, linking a NEWLY created one to UC traces when eligible.

    An experiment that already exists keeps its recorded trace config unchanged - never a silent
    migration. A freshly created one is linked to its own per-experiment UC trace tables under
    the workspace's default catalog when one is available (see
    :func:`resolve_uc_trace_defaults`); otherwise it stays a managed workspace experiment and
    ``uc_note`` carries the short reason why. A link call that fails ambiguously (5xx,
    cancelled, timeout) is retried first; when the post-link re-read then still cannot confirm
    where the fresh experiment's traces go, a recoverable error is raised instead: the deploy
    reports it, and a rerun finishes the setup from the settled tags.
    """
    mlflow = _mlflow()
    _set_tracking_uri(mlflow, profile)
    provision, created = _get_or_create_experiment(mlflow, client, name)
    if not created:
        return provision
    defaults, why_not = resolve_uc_trace_defaults(client)
    if defaults is None:
        return ResolvedTraceExperiment(
            experiment_id=provision.experiment_id,
            tables=MLflowTraceTables(),
            uc_note=why_not,
        )
    link_error: Optional[Exception] = None
    try:
        _link_with_retries(client, provision.experiment_id, defaults)
    except Exception as exc:  # noqa: BLE001 - whether the link landed is decided by the re-read
        # The link can raise after it already landed (e.g. while the GenAI views are created), or
        # after committing with its tags not yet visible - so the re-read, not the call's
        # outcome, decides what the experiment now is.
        link_error = exc
    tables, read_error = _linked_tables(mlflow, name)
    if tables is None:
        assert read_error is not None  # the retry loop records the last outcome before giving up
        # Reads that kept finding the experiment itself but never its UC tags, after a link
        # call that raised: a definitive rejection proves the link never landed, and an
        # ambiguous failure has exhausted its retries - with the read now confirming the tags
        # were never stamped, the link cannot have landed either way, so the managed
        # fallback keeps the deploy going (the CreateLocation tables stay unused).
        if link_error is not None and read_error == _NO_UC_TRACE_TABLES_READ:
            failed = (
                f"failed ({link_error})"
                if isinstance(link_error, _LinkRejected)
                else f"failed after {_LINK_RETRY_ATTEMPTS} attempts ({link_error})"
            )
            return ResolvedTraceExperiment(
                experiment_id=provision.experiment_id,
                tables=MLflowTraceTables(),
                uc_note=f"linking the experiment to {defaults.catalog}.{defaults.schema} {failed}",
            )
        raise _unresolved_link_error(
            f"{defaults.catalog}.{defaults.schema}", link_error, read_error
        ) from link_error
    if link_error is not None:
        # A landed link still needs its table grants, so the tables are returned with a
        # warning about the link rather than a managed-store fallback.
        return ResolvedTraceExperiment(
            experiment_id=provision.experiment_id,
            tables=tables,
            uc_note=(
                f"linking the experiment to {defaults.catalog}.{defaults.schema} reported "
                f"an error ({link_error}); the experiment is UC-linked"
            ),
        )
    return ResolvedTraceExperiment(
        experiment_id=provision.experiment_id,
        tables=tables,
    )


_TRACE_EXPERIMENT_RESOURCE = "agentbricks-trace-experiment"
_TRACE_RESOURCE_PREFIX = "agentbricks-trace-"


class TracingClient:
    """Resolve a project's bound tracing experiment and grant the app access to it, for a ``profile``.

    Holds the per-command API client provider, invoked lazily on first use, so its methods take
    only the resource names.
    """

    def __init__(
        self,
        api_client_provider: ApiClientProvider,
        apps_client: AppsClient,
        profile: Optional[str],
    ) -> None:
        self._api_client_provider = api_client_provider
        self._apps_client = apps_client
        self._profile = profile

    def ensure_experiment(
        self, experiment_name: Optional[str]
    ) -> Optional[ResolvedTraceExperiment]:
        """Get or create the explicitly bound experiment, or return None when tracing is unbound.

        Project configuration is resolved by the caller; this client owns only the MLflow operation.
        Resolution is by name, never a workspace-local stored id. A NEWLY created experiment is
        linked to UC tracing when the workspace has a default catalog
        (``provision_trace_experiment``).
        """
        if not experiment_name:
            return None
        return provision_trace_experiment(
            self._profile, self._api_client_provider.get(), experiment_name
        )

    def reconcile_app_resources(
        self,
        name: str,
        experiment_id: Optional[str],
        otel_tables: Sequence[TraceTable],
    ) -> Optional[str]:
        """Reconcile the app's agentbricks-owned trace resources to the desired state.

        Builds the agentbricks-owned trace resources, then delegates safe array reconciliation to
        ``AppsClient``. Grants the app's service principal the ``experiment`` resource (and MODIFY
        on any UC OTEL tables), or prunes every ``agentbricks-trace-`` resource on a clean unbind
        (``experiment_id`` is None). Returns None on success, else a human-readable reason.
        """
        desired: list[dict] = []
        if experiment_id is not None:
            desired.append(
                {
                    "name": _TRACE_EXPERIMENT_RESOURCE,
                    "experiment": {"experiment_id": experiment_id, "permission": "CAN_EDIT"},
                }
            )
        desired.extend(
            [
                {
                    "name": f"{_TRACE_RESOURCE_PREFIX}{table.kind.value}",
                    "uc_securable": {
                        "securable_full_name": table.full_name,
                        "securable_type": "TABLE",
                        "permission": "MODIFY",
                    },
                }
                for table in otel_tables
            ]
        )
        return self._apps_client.reconcile_resources(
            name,
            desired,
            owned_names=(_TRACE_EXPERIMENT_RESOURCE,),
            owned_prefixes=(_TRACE_RESOURCE_PREFIX,),
        )
