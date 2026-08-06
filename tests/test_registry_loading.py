"""Loading must distinguish 'missing' from 'not allowed'."""
from datetime import datetime, timezone

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import PERMISSION_DENIED

from dbkmlflow.exceptions import ArtifactError, ModelNotFoundError, RegistryError


@pytest.fixture
def registered(manager, sklearn_model):
    model, features = sklearn_model
    manager.start_run(experiment_name="exp")
    manager.log_model(model, artifact_path="model", flavor="sklearn",
                      registered_model_name="main.default.loadable", alias="champion",
                      input_example=features.head(1))
    manager.end_run()
    return "main.default.loadable"


def test_load_by_alias_returns_model_and_metadata(manager, registered):
    model, metadata = manager.load_model(registered, alias="champion")
    assert model is not None
    assert metadata["model_info"]["version"] == "1"
    assert metadata["model_info"]["alias"] == "champion"


def test_load_by_version(manager, registered):
    model, metadata = manager.load_model(registered, version=1)
    assert model is not None
    assert metadata["model_info"]["version"] == "1"


def test_alias_and_version_together_are_rejected(manager, registered):
    from dbkmlflow.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="both"):
        manager.load_model(registered, alias="champion", version=1)


def test_missing_model_raises_model_not_found(manager):
    # Three-level name so the miss is a genuine registry lookup failure and
    # not a naming-policy rejection, which would be a different error.
    with pytest.raises(ModelNotFoundError):
        manager.load_model("main.default.no_such_model", alias="champion")


def test_permission_denied_is_not_reported_as_missing(manager, registered, monkeypatch):
    """C5: a 403 used to surface as 'model not found'."""
    def deny(*args, **kwargs):
        raise MlflowException("access denied", error_code=PERMISSION_DENIED)

    monkeypatch.setattr(manager.client, "get_model_version_by_alias", deny)
    with pytest.raises(RegistryError) as excinfo:
        manager.load_model(registered, alias="champion")
    assert not isinstance(excinfo.value, ModelNotFoundError)


def test_original_error_is_preserved_as_cause(manager, registered, monkeypatch):
    def deny(*args, **kwargs):
        raise MlflowException("access denied", error_code=PERMISSION_DENIED)

    monkeypatch.setattr(manager.client, "get_model_version_by_alias", deny)
    with pytest.raises(RegistryError) as excinfo:
        manager.load_model(registered, alias="champion")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_load_model_succeeds_when_version_has_no_run(manager, registered, monkeypatch):
    """A version can be registered without a source run. Both the model-type
    lookup and the metadata.json fetch are skipped rather than passed a None
    run_id, and the load still succeeds through the pyfunc fallback."""
    from types import SimpleNamespace

    original = manager.client.get_model_version_by_alias(registered, "champion")
    runless = SimpleNamespace(
        version=original.version, run_id=None, creation_timestamp=original.creation_timestamp
    )
    monkeypatch.setattr(manager.client, "get_model_version_by_alias", lambda *a, **kw: runless)

    model, metadata = manager.load_model(registered, alias="champion")
    assert model is not None
    assert metadata["model_info"]["run_id"] is None
    assert metadata["model_info"]["model_type"] is None


def test_download_artifacts_returns_a_local_directory(manager, registered, tmp_path):
    from pathlib import Path

    local = manager.download_model_artifacts(registered, alias="champion",
                                             dst_path=str(tmp_path))
    assert Path(local).exists()


def test_log_data_reference_records_source_and_sample(manager, sklearn_model):
    _, features = sklearn_model
    run_id = manager.start_run(experiment_name="exp")
    manager.log_data_reference(source="sales_table", timestamp=datetime.now(timezone.utc),
                               metadata={"rows": 3}, data_sample=features)
    manager.end_run()
    paths = {a.path for a in manager.client.list_artifacts(run_id)}
    assert "data_references.json" in paths


def test_log_data_reference_backend_failure_is_not_a_raw_mlflow_exception(manager, monkeypatch):
    """A raw MlflowException from mlflow.log_dict must not cross the public boundary."""
    import mlflow

    def deny(*args, **kwargs):
        raise MlflowException("write denied", error_code=PERMISSION_DENIED)

    manager.start_run(experiment_name="exp")
    monkeypatch.setattr(mlflow, "log_dict", deny)
    with pytest.raises(ArtifactError) as excinfo:
        manager.log_data_reference(source="sales_table", timestamp=datetime.now(timezone.utc),
                                   metadata={"rows": 3})
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_log_data_reference_still_requires_an_active_run(manager):
    """The RunError from _require_active_run must not be swallowed by the new wrapping."""
    from dbkmlflow.exceptions import RunError

    with pytest.raises(RunError):
        manager.log_data_reference(source="sales_table", timestamp=datetime.now(timezone.utc),
                                   metadata={"rows": 3})


def test_registered_model_with_no_versions_raises_model_not_found(manager):
    """Guards the `except ModelNotFoundError: raise` branch in _resolve_version.

    Without that guard, the explicit 'no versions registered' ModelNotFoundError
    would fall into the generic `except Exception` handler below it and be
    rewrapped by wrap_mlflow_error. ModelNotFoundError carries no error_code
    attribute, so wrap_mlflow_error would fall through to default=RegistryError
    -- reporting a genuinely missing model as a backend failure, which is the
    C5 defect this task exists to fix.
    """
    manager.client.create_registered_model("main.default.empty_model")
    with pytest.raises(ModelNotFoundError):
        manager.load_model("main.default.empty_model")
