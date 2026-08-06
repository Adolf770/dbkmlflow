"""The constructor must not mutate MLflow's global state."""
import os

import mlflow
import pytest

from dbkmlflow import MLflowManager


def test_constructor_does_not_mutate_global_tracking_uri(tracking_uri):
    before = mlflow.get_tracking_uri()
    MLflowManager(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    assert mlflow.get_tracking_uri() == before


def test_two_managers_do_not_clobber_each_other(tmp_path):
    first = MLflowManager(tracking_uri=f"sqlite:///{tmp_path / 'a.db'}")
    second = MLflowManager(tracking_uri=f"sqlite:///{tmp_path / 'b.db'}")
    assert first.client.tracking_uri != second.client.tracking_uri
    assert first.client.tracking_uri == f"sqlite:///{tmp_path / 'a.db'}"


def test_client_is_wired_to_the_instance_uri(tracking_uri):
    mgr = MLflowManager(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    assert mgr.client.tracking_uri == tracking_uri


def test_scope_restores_the_previous_uri_afterwards(tracking_uri):
    mgr = MLflowManager(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    before = mlflow.get_tracking_uri()
    with mgr._mlflow_scope():
        assert mlflow.get_tracking_uri() == tracking_uri
    assert mlflow.get_tracking_uri() == before


def test_scope_restores_the_uri_even_when_the_body_raises(tracking_uri):
    mgr = MLflowManager(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    before = mlflow.get_tracking_uri()
    with pytest.raises(RuntimeError), mgr._mlflow_scope():
        raise RuntimeError("boom")
    assert mlflow.get_tracking_uri() == before


def test_positional_arguments_are_rejected(tracking_uri):
    with pytest.raises(TypeError):
        MLflowManager(tracking_uri)  # type: ignore[misc]


def test_context_manager_ends_the_active_run(tracking_uri):
    with MLflowManager(tracking_uri=tracking_uri, registry_uri=tracking_uri) as mgr:
        mgr.start_run(experiment_name="ctx")
        assert mgr.active_run_id is not None
    assert mlflow.active_run() is None


def test_registry_uri_defaults_to_tracking_uri_for_registration(tracking_uri, sklearn_model):
    """A manager built with only tracking_uri (no explicit registry_uri) must
    still register and alias correctly.

    self.client resolves its own registry_uri as a fallback from tracking_uri
    at construction time, but the fluent API used by flavor log_model
    functions (mlflow.sklearn.log_model, etc.) reads MLflow's *ambient*
    registry URI at call time. Without _mlflow_scope also applying that same
    fallback to the ambient state, a model registers into whichever registry
    happened to be ambient before this manager existed -- a leftover default
    that can differ from self.client's target -- and self.client then fails
    to find the very version it just registered.
    """
    model, features = sklearn_model
    mgr = MLflowManager(tracking_uri=tracking_uri)  # registry_uri intentionally omitted
    mgr.start_run(experiment_name="exp")
    version = mgr.log_model(
        model, artifact_path="model", flavor="sklearn",
        registered_model_name="main.default.tracking_only", alias="champion",
        input_example=features.head(1),
    )
    mgr.end_run()
    assert version is not None
    assert mgr.client.get_model_version_by_alias(
        "main.default.tracking_only", "champion"
    ) is not None


def test_no_forward_reference_annotations_remain():
    """C7: self: "MLflowManager" broke get_type_hints and static analysis."""
    from pathlib import Path

    import dbkmlflow

    package_dir = Path(dbkmlflow.__file__).parent
    offenders = [
        path.name
        for path in package_dir.glob("*.py")
        if 'self: "MLflowManager"' in path.read_text(encoding="utf-8")
    ]
    assert not offenders, f"unresolved forward references in: {offenders}"


def test_databricks_tracking_does_not_force_registry_to_databricks(monkeypatch):
    """When tracking_uri='databricks', _mlflow_scope must NOT fall back to
    registry_uri='databricks'. MLflow maps 'databricks' tracking internally
    to 'databricks-uc' for the registry; forcing 'databricks' as registry
    would break Unity Catalog registration.

    We verify this by checking that the ambient registry URI is NOT set to
    'databricks' inside the scope when only tracking_uri is provided.
    """
    from dbkmlflow._base import _ManagerBase
    from dbkmlflow.config import ManagerConfig

    base = _ManagerBase()
    base.config = ManagerConfig(tracking_uri="databricks")
    # MlflowClient would fail without real Databricks creds, but we only
    # need the config for this test.
    base.client = None  # type: ignore[assignment]
    base.active_run_id = None

    sentinel = "sentinel://before-scope"
    monkeypatch.setattr(mlflow, "get_registry_uri", lambda: sentinel)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: sentinel)

    set_tracking_calls: list[str] = []
    set_registry_calls: list[str] = []
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: set_tracking_calls.append(uri))
    monkeypatch.setattr(mlflow, "set_registry_uri", lambda uri: set_registry_calls.append(uri))

    with base._mlflow_scope():
        pass

    # tracking_uri should be set to "databricks"
    assert "databricks" in set_tracking_calls

    # Registry should NOT be set to "databricks" inside the scope body.
    # The only set_registry_uri calls should be the restore in the finally block.
    scope_registry_calls = [c for c in set_registry_calls if c != sentinel]
    assert "databricks" not in scope_registry_calls, (
        "_mlflow_scope fell back to tracking_uri='databricks' for the registry, "
        "which would break Unity Catalog (the correct registry is 'databricks-uc')."
    )



# --- The scope must not leak URIs into the environment ---


def test_scope_does_not_leak_uris_into_the_environment(tracking_uri, monkeypatch):
    """mlflow.set_*_uri writes through to os.environ; the scope must undo that."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)

    mgr = MLflowManager(tracking_uri=tracking_uri)
    with mgr._mlflow_scope():
        pass

    assert os.environ.get("MLFLOW_TRACKING_URI") is None
    assert os.environ.get("MLFLOW_REGISTRY_URI") is None


def test_a_second_manager_registers_to_its_own_backend(tmp_path, monkeypatch, sklearn_model):
    """A leaked MLFLOW_REGISTRY_URI made every manager after the first
    register models into the ambient backend instead of its own."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    model, features = sklearn_model

    registered = {}
    for label in ("first", "second"):
        uri = f"sqlite:///{tmp_path / (label + '.db')}"
        mgr = MLflowManager(tracking_uri=uri)
        mgr.start_run(experiment_name="scoping")
        mgr.log_model(
            model,
            artifact_path="model",
            registered_model_name=f"main.default.{label}",
            input_example=features.head(1),
        )
        mgr.end_run()
        registered[label] = mgr

    # Each manager must see its own model, and only its own.
    for label, mgr in registered.items():
        names = {m.name for m in mgr.client.search_registered_models()}
        assert names == {f"main.default.{label}"}, f"{label} sees {names}"
