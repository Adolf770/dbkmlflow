"""Runs, experiments and opt-in tag governance."""
import mlflow
import pytest

from dbkmlflow import MLflowManager
from dbkmlflow.exceptions import ConfigurationError


def test_start_run_returns_a_persisted_run_id(manager):
    run_id = manager.start_run(experiment_name="exp")
    assert manager.client.get_run(run_id).info.run_id == run_id


def test_experiment_is_reused_not_duplicated(manager):
    first = manager.setup_experiment(experiment_name="reused")
    second = manager.setup_experiment(experiment_name="reused")
    assert first == second


def test_no_tags_are_required_by_default(manager):
    """A public library must not reject a user's first call."""
    manager.start_run(experiment_name="exp", tags={"anything": "goes"})
    manager.end_run()


def test_configured_required_tags_are_enforced(tracking_uri):
    mgr = MLflowManager(tracking_uri=tracking_uri, required_tags={"owner", "project"})
    mgr.start_run(experiment_name="exp")
    with pytest.raises(ConfigurationError, match="owner"):
        mgr.set_tags({"project": "x"})
    mgr.end_run()


def test_required_tags_pass_when_all_present(tracking_uri):
    mgr = MLflowManager(tracking_uri=tracking_uri, required_tags={"owner"})
    run_id = mgr.start_run(experiment_name="exp", tags={"owner": "me", "extra": "ok"})
    mgr.end_run()
    assert mgr.client.get_run(run_id).data.tags["owner"] == "me"


def test_metrics_and_params_are_persisted(manager):
    run_id = manager.start_run(experiment_name="exp")
    manager.log_params({"n_estimators": 100})
    manager.log_metrics({"rmse": 0.5})
    manager.log_metrics({"rmse": 0.4}, step=1)
    manager.end_run()

    run = manager.client.get_run(run_id)
    assert run.data.params["n_estimators"] == "100"
    assert run.data.metrics["rmse"] == 0.4


def test_end_run_clears_the_active_run_id(manager):
    manager.start_run(experiment_name="exp")
    manager.end_run()
    assert manager.active_run_id is None
    assert mlflow.active_run() is None


def test_end_run_is_safe_without_an_active_run(manager):
    manager.end_run()
    assert manager.active_run_id is None


def test_end_run_can_mark_a_failure(manager):
    run_id = manager.start_run(experiment_name="exp")
    manager.end_run(status="FAILED")
    assert manager.client.get_run(run_id).info.status == "FAILED"


def test_start_run_rejects_positional_arguments(manager):
    with pytest.raises(TypeError):
        manager.start_run("exp")  # type: ignore[misc]


def test_dead_databricks_env_var_is_gone():
    """C3: DATABRICKS_REGISTRY_WEB_SPACE exists in neither MLflow nor Databricks."""
    from pathlib import Path

    import dbkmlflow

    package_dir = Path(dbkmlflow.__file__).parent
    offenders = [
        path.name
        for path in package_dir.glob("*.py")
        if "DATABRICKS_REGISTRY_WEB_SPACE" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, f"dead env-var manipulation still in: {offenders}"


def test_run_context_manager(manager):
    """Test the run() context manager correctly starts and ends a run."""
    with manager.run(experiment_name="ctx_exp"):
        assert manager.active_run_id is not None
        run_id = manager.active_run_id
    
    assert manager.active_run_id is None
    run = manager.client.get_run(run_id)
    assert run.info.status == "FINISHED"


def test_autolog(manager):
    """Test autolog executes without errors."""
    manager.autolog(disable=True)  # Just verify it doesn't crash, disable to avoid interference


def test_track_decorator(manager):
    """Test that the @track decorator wraps execution in a run."""
    
    @manager.track(experiment_name="decorator_exp")
    def my_training_func(x):
        manager.log_params({"x": x})
        return "model_mock"
        
    result = my_training_func(10)
    assert result == "model_mock"
    assert manager.active_run_id is None
    
    # Verify the run was created and parameter logged
    experiment = manager.client.get_experiment_by_name("decorator_exp")
    assert experiment is not None
    runs = manager.client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.params["x"] == "10"


# --- track() decorator: the registration path, and set_tags on a live run ---


def test_set_tags_applies_to_the_active_run(manager):
    """set_tags writes through to the run, not just validates."""
    run_id = manager.start_run(experiment_name="tagging")
    manager.set_tags({"owner": "data-team"})
    manager.end_run()
    assert manager.client.get_run(run_id).data.tags["owner"] == "data-team"


def test_track_registers_a_model_returned_with_metrics(manager, sklearn_model):
    """A (model, metrics) return is logged and registered in one decorated call."""
    model, features = sklearn_model

    @manager.track(
        experiment_name="tracked",
        registered_model_name="main.default.tracked_pair",
        flavor="sklearn",
        alias="champion",
        input_example=features.head(1),
    )
    def train():
        return model, {"test_r2": 0.91}

    train()

    version = manager.client.get_model_version_by_alias(
        "main.default.tracked_pair", "champion"
    )
    assert version is not None
    run = manager.client.get_run(version.run_id)
    assert run.data.metrics["test_r2"] == 0.91


def test_track_registers_a_bare_model_return(manager, sklearn_model):
    """A function returning only the model still gets registered."""
    model, features = sklearn_model

    @manager.track(
        experiment_name="tracked",
        registered_model_name="main.default.tracked_bare",
        flavor="sklearn",
        input_example=features.head(1),
    )
    def train():
        return model

    train()

    versions = manager.client.search_model_versions("name='main.default.tracked_bare'")
    assert len(versions) == 1


def test_track_without_a_registry_target_only_runs_the_function(manager):
    """No registered_model_name means train-and-track, nothing registered."""

    @manager.track(experiment_name="tracked_plain")
    def train():
        return "sentinel"

    assert train() == "sentinel"
    assert manager.client.search_registered_models() == []


def test_track_ends_the_run_even_when_the_function_raises(manager):
    """The decorator must not leak an active run on failure."""
    import mlflow

    @manager.track(experiment_name="tracked_boom")
    def train():
        raise ValueError("training blew up")

    with pytest.raises(ValueError, match="blew up"):
        train()
    assert mlflow.active_run() is None
    assert manager.active_run_id is None


def test_autolog_enables_mlflow_autologging(manager, monkeypatch):
    """autolog() forwards to mlflow.autolog inside the manager's scope."""
    import mlflow

    seen = {}
    monkeypatch.setattr(mlflow, "autolog", lambda **kw: seen.update(kw))
    manager.autolog(log_models=False)
    assert seen == {"log_models": False}
