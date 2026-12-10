"""MLflow experiment discovery and Apps trace-resource reconciliation.

This module owns the tracing adapter boundary shared by deploy and tracing commands. MLflow is
imported lazily; the injected client remains render-free and leaves deployment phase decisions to
the tracing provisioner.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from databricks_agentbricks.clients.api_client_provider import ApiClientProvider
from databricks_agentbricks.clients.apps_client import AppsClient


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


# An experiment linked to a UC schema carries this destination tag. Managed experiments do not.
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
    # Why a NEWLY created experiment was left a managed workspace experiment instead of being
    # linked to UC; set only on the create path, so an unchanged experiment carries no note.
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
    """The UC location a fresh experiment's traces go to, derived from workspace defaults."""

    catalog: str
    schema: str
    warehouse_id: str


# The schema under the default catalog that fresh experiments' traces are linked to. `default` is
# the schema the default-catalog setting itself assumes for unqualified names, exists in every UC
# catalog, and needs no CREATE SCHEMA of the deploying user.
_DEFAULT_CATALOG_TRACE_SCHEMA = "default"

# Catalog names that mean "no Unity Catalog" even though the setting is configured (the same
# legacy names the default-namespace setting itself recognizes).
_LEGACY_CATALOG_NAMES = frozenset({"hive_metastore", "spark_catalog"})


def _default_catalog(workspace: Any) -> tuple[Optional[str], Optional[str]]:
    """The workspace's default catalog, or a short reason it can't back UC tracing.

    Both are None-safe for every oddity the API can return (unset setting, non-string value); a
    read failure is a reason, never an exception, so a deploy never fails over detection.
    """
    # Lazy import: this module loads at CLI startup and the SDK import costs most of a second.
    from databricks.sdk.errors import NotFound  # noqa: PLC0415

    try:
        setting = workspace.settings.default_namespace.get()
    except NotFound:
        return None, "the workspace has no default catalog"
    except Exception as exc:  # noqa: BLE001 - unreadable means unavailable, never a deploy failure
        return None, f"the workspace's default catalog could not be read ({exc})"
    catalog = getattr(getattr(setting, "namespace", None), "value", None)
    if not isinstance(catalog, str) or not catalog:
        return None, "the workspace has no default catalog"
    if catalog in _LEGACY_CATALOG_NAMES:
        return None, "the workspace's default catalog is not in Unity Catalog"
    return catalog, None


def _default_warehouse(workspace: Any) -> tuple[Optional[str], Optional[str]]:
    """The workspace's default SQL warehouse, or a short reason none backs UC tracing.

    The default warehouse is what keeps UC traces knob-less to read: the MLflow UI and the
    tracing APIs query the UC trace tables through it when no explicit warehouse is given.
    """
    from databricks.sdk.errors import NotFound  # noqa: PLC0415

    try:
        setting = workspace.settings.default_warehouse_id.get()
    except NotFound:
        return None, "the workspace has no default SQL warehouse"
    except Exception as exc:  # noqa: BLE001 - unreadable means unavailable, never a deploy failure
        return None, f"the workspace's default SQL warehouse could not be read ({exc})"
    warehouse_id = getattr(getattr(setting, "string_val", None), "value", None)
    if not isinstance(warehouse_id, str) or not warehouse_id:
        return None, "the workspace has no default SQL warehouse"
    return warehouse_id, None


def resolve_uc_trace_defaults(client: Any) -> tuple[Optional[UcTraceDefaults], Optional[str]]:
    """The workspace's UC tracing defaults when both default catalog and warehouse are available.

    MLflow's UC tracing needs a governed location to write to and a queryable default warehouse
    to read through, so a workspace missing either keeps the managed (non-UC) trace store.
    """
    catalog, why_not = _default_catalog(client.workspace_client)
    if catalog is None:
        return None, why_not
    warehouse_id, why_not = _default_warehouse(client.workspace_client)
    if warehouse_id is None:
        return None, why_not
    return (
        UcTraceDefaults(
            catalog=catalog, schema=_DEFAULT_CATALOG_TRACE_SCHEMA, warehouse_id=warehouse_id
        ),
        None,
    )


def _link_uc_trace_location(mlflow: Any, experiment_id: str, defaults: UcTraceDefaults) -> None:
    """Point a fresh experiment's traces at UC through MLflow's enablement API.

    MLflow creates the trace tables in the schema, links the experiment to them, and stamps the
    UC table tags that ``uc_trace_tables`` (and the deploy's app grants) read; the warehouse
    additionally builds the GenAI views over those tables.
    """
    from mlflow.entities import UCSchemaLocation  # noqa: PLC0415

    mlflow.tracing.set_experiment_trace_location(
        UCSchemaLocation(catalog_name=defaults.catalog, schema_name=defaults.schema),
        experiment_id=experiment_id,
        sql_warehouse_id=defaults.warehouse_id,
    )


def _linked_tables(mlflow: Any, name: str) -> MLflowTraceTables:
    """Re-read the experiment's UC table tags, or empty tables when the read itself fails.

    The link stamps the tags; the re-read turns them into the tables that drive the app's grants.
    A flaky re-read must not turn a settled outcome into a deploy failure.
    """
    try:
        linked = mlflow.get_experiment_by_name(name)
    except Exception:  # noqa: BLE001 - best-effort re-read, never a deploy failure
        return MLflowTraceTables()
    return uc_trace_tables(linked) if linked else MLflowTraceTables()


def provision_trace_experiment(
    profile: Optional[str], client: Any, name: str
) -> ResolvedTraceExperiment:
    """Get-or-create the bound experiment, linking a NEWLY created one to UC traces when eligible.

    An experiment that already exists keeps its recorded trace config unchanged - never a silent
    migration. A freshly created one is linked to UC under the workspace's default catalog when
    both defaults are available (see :func:`resolve_uc_trace_defaults`); otherwise it stays a
    managed workspace experiment and ``uc_note`` carries the short reason why.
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
    try:
        _link_uc_trace_location(mlflow, provision.experiment_id, defaults)
    except Exception as exc:  # noqa: BLE001 - the deploy continues whether or not the link landed
        # The link can raise after it already landed (e.g. while the warehouse builds the GenAI
        # views). A landed link still needs its table grants, so a non-empty re-read is treated as
        # linked; only a truly unlinked experiment falls back to the managed trace store.
        tables = _linked_tables(mlflow, name)
        if tables:
            return ResolvedTraceExperiment(
                experiment_id=provision.experiment_id,
                tables=tables,
                uc_note=(
                    f"linking the experiment to {defaults.catalog}.{defaults.schema} reported "
                    f"an error ({exc}); the experiment is UC-linked"
                ),
            )
        return ResolvedTraceExperiment(
            experiment_id=provision.experiment_id,
            tables=MLflowTraceTables(),
            uc_note=f"linking the experiment to {defaults.catalog}.{defaults.schema} failed ({exc})",
        )
    return ResolvedTraceExperiment(
        experiment_id=provision.experiment_id,
        tables=_linked_tables(mlflow, name),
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
        linked to UC tracing when the workspace defaults allow it (``provision_trace_experiment``).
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
