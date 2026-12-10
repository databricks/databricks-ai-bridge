import importlib
import importlib.util
import sys

import pytest


def test_core_imports_without_loading_the_executor(monkeypatch):
    for name in [m for m in sys.modules if m.startswith("databricks_smolagents")]:
        monkeypatch.delitem(sys.modules, name)
    package = importlib.import_module("databricks_smolagents")
    assert package.DatabricksModel and package.DatabricksAuth
    assert "databricks_smolagents.executor" not in sys.modules


def test_missing_sandbox_extra_explains_how_to_install(monkeypatch):
    for name in [m for m in sys.modules if m.startswith("databricks_smolagents")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(
        sys.modules, "google.protobuf.duration_pb2", None
    )  # as if protobuf were absent
    package = importlib.import_module("databricks_smolagents")
    with pytest.raises(ImportError, match=r"databricks-smolagents\[sandbox\]"):
        package.DatabricksSandboxExecutor  # noqa: B018


def test_star_import_works_without_the_sandbox_extra(monkeypatch):
    for name in [m for m in sys.modules if m.startswith("databricks_smolagents")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "google.protobuf", None)  # as if protobuf were absent
    monkeypatch.setitem(sys.modules, "google.protobuf.duration_pb2", None)
    namespace: dict = {}
    exec("from databricks_smolagents import *", namespace)
    assert "DatabricksModel" in namespace and "DatabricksSandboxExecutor" not in namespace


def test_live_test_gate_only_skips_live_tests(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    tests = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "live_conftest", tests / "integration_tests" / "conftest.py"
    )
    assert spec is not None and spec.loader is not None
    conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conftest)
    monkeypatch.delenv("RUN_SMOLAGENTS_INTEGRATION_TESTS", raising=False)

    def item(path):
        marks = []
        return SimpleNamespace(path=path, add_marker=marks.append, marks=marks)

    unit, live = (
        item(tests / "unit_tests" / "test_x.py"),
        item(tests / "integration_tests" / "test_y.py"),
    )
    conftest.pytest_collection_modifyitems(None, [unit, live])
    assert unit.marks == [] and len(live.marks) == 1
