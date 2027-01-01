"""The client calls `deployments delete` uses to remove a deployment's stores and experiment."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from databricks.sdk.errors import NotFound, PermissionDenied, ResourceDoesNotExist
from databricks.sdk.service.apps import (
    App,
    AppResource,
    AppResourceExperiment,
    AppResourceExperimentExperimentPermission,
    AppResourceSecret,
    AppResourceSecretSecretPermission,
)

from databricks_agentbricks.clients.api_client_provider import ApiClientProvider
from databricks_agentbricks.clients.apps_client import AppsClient
from databricks_agentbricks.clients.conversation_store_client import (
    MemoryStoreClient,
    SessionStoreClient,
)
from databricks_agentbricks.clients.tracing_client import TracingClient, bound_experiment_id
from databricks_agentbricks.errors import AgentCliError


def _provider(api: object) -> Mock:
    provider = Mock(spec=ApiClientProvider)
    provider.get.return_value = api
    return provider


def _experiment(name: str, experiment_id: str) -> AppResource:
    return AppResource(
        name=name,
        experiment=AppResourceExperiment(
            experiment_id=experiment_id,
            permission=AppResourceExperimentExperimentPermission.CAN_EDIT,
        ),
    )


# --- stores -----------------------------------------------------------------------------------


def test_memory_store_delete_uses_the_store_id():
    api = SimpleNamespace(delete_memory_store=Mock(return_value={}))

    assert MemoryStoreClient(_provider(api)).delete("mem-1") is True
    api.delete_memory_store.assert_called_once_with("mem-1")


def test_session_store_delete_uses_the_store_name():
    api = SimpleNamespace(delete_session_store=Mock(return_value={}))

    assert SessionStoreClient(_provider(api)).delete("my-sessions") is True
    api.delete_session_store.assert_called_once_with("my-sessions")


@pytest.mark.parametrize("code", ["NOT_FOUND", "RESOURCE_DOES_NOT_EXIST"])
def test_store_delete_of_a_missing_store_is_not_an_error(code):
    api = SimpleNamespace(
        delete_memory_store=Mock(side_effect=AgentCliError("gone", error_code=code))
    )

    assert MemoryStoreClient(_provider(api)).delete("mem-1") is False


def test_store_delete_failure_raises():
    error = AgentCliError("denied", error_code="PERMISSION_DENIED")
    api = SimpleNamespace(delete_session_store=Mock(side_effect=error))

    with pytest.raises(AgentCliError, match="denied"):
        SessionStoreClient(_provider(api)).delete("my-sessions")


# --- experiment -------------------------------------------------------------------------------


def test_bound_experiment_id_reads_the_agentbricks_trace_resource():
    app = App(
        name="agent-bricks-demo",
        resources=[
            _experiment("user-experiment", "1"),
            AppResource(
                name="secret",
                secret=AppResourceSecret(
                    scope="s", key="k", permission=AppResourceSecretSecretPermission.READ
                ),
            ),
            _experiment("agentbricks-trace-experiment", "42"),
        ],
    )

    # Only the experiment deploy granted counts; a user's own experiment resource is not deleted.
    assert bound_experiment_id(app) == "42"


@pytest.mark.parametrize("resources", [None, [], [_experiment("user-experiment", "1")]])
def test_bound_experiment_id_without_the_trace_resource_is_none(resources):
    assert bound_experiment_id(App(name="agent-bricks-demo", resources=resources)) is None


def _tracing_client(workspace_client: Mock) -> TracingClient:
    api = SimpleNamespace(workspace_client=workspace_client)
    return TracingClient(_provider(api), Mock(spec=AppsClient), profile=None)


def test_delete_experiment_deletes_by_id():
    w = Mock()

    assert _tracing_client(w).delete_experiment("42") is True
    w.experiments.delete_experiment.assert_called_once_with("42")


@pytest.mark.parametrize("error", [NotFound("gone"), ResourceDoesNotExist("gone")])
def test_delete_experiment_of_a_missing_experiment_is_not_an_error(error):
    w = Mock()
    w.experiments.delete_experiment.side_effect = error

    assert _tracing_client(w).delete_experiment("42") is False


def test_delete_experiment_failure_carries_the_reason():
    w = Mock()
    w.experiments.delete_experiment.side_effect = PermissionDenied("User cannot delete 42")

    with pytest.raises(AgentCliError, match="User cannot delete 42"):
        _tracing_client(w).delete_experiment("42")
