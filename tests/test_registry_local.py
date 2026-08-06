"""B4: saving locally must be re-runnable."""
import json
from pathlib import Path

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import PERMISSION_DENIED

from dbkmlflow.exceptions import ArtifactError, ConfigurationError


def test_saving_locally_writes_model_and_metadata(manager, sklearn_model, tmp_path):
    model, _ = sklearn_model
    destination = tmp_path / "out"
    result = manager.save_model_locally(model, path=str(destination), flavor="sklearn",
                                        metrics={"r2": 0.9})
    assert Path(result).is_dir()
    metadata = json.loads((destination / "metadata.json").read_text())
    assert metadata["metrics"] == {"r2": 0.9}
    assert metadata["flavor"] == "sklearn"


def test_second_save_to_the_same_path_is_rejected_by_default(manager, sklearn_model, tmp_path):
    """This is the exact failure: 'Path already exists and is not empty'."""
    model, _ = sklearn_model
    destination = str(tmp_path / "out")
    manager.save_model_locally(model, path=destination, flavor="sklearn")
    with pytest.raises(ConfigurationError, match="overwrite"):
        manager.save_model_locally(model, path=destination, flavor="sklearn")


def test_overwrite_makes_the_save_re_runnable(manager, sklearn_model, tmp_path):
    model, _ = sklearn_model
    destination = str(tmp_path / "out")
    manager.save_model_locally(model, path=destination, flavor="sklearn")
    manager.save_model_locally(model, path=destination, flavor="sklearn", overwrite=True)
    assert Path(destination, "metadata.json").is_file()


def test_saving_into_an_empty_existing_directory_is_allowed(manager, sklearn_model, tmp_path):
    model, _ = sklearn_model
    destination = tmp_path / "empty"
    destination.mkdir()
    manager.save_model_locally(model, path=str(destination), flavor="sklearn")
    assert (destination / "metadata.json").is_file()


def test_mapped_flavor_alias_is_accepted(manager, sklearn_model, tmp_path):
    model, _ = sklearn_model
    manager.save_model_locally(model, path=str(tmp_path / "out"), flavor="RandomForest")
    assert (tmp_path / "out" / "metadata.json").is_file()


def test_unknown_flavor_is_rejected(manager, sklearn_model, tmp_path):
    model, _ = sklearn_model
    with pytest.raises(ConfigurationError):
        manager.save_model_locally(model, path=str(tmp_path / "out"), flavor="not_a_flavor")


def _permission_denied(*args, **kwargs):
    """A stand-in for a real backend failure: disk full, permission denied.
    Constructed with the enum, not a string -- MlflowException resolves an
    unknown string error_code to INTERNAL_ERROR silently, which would make
    this test assert the wrong thing."""
    raise MlflowException("Permission denied.", error_code=PERMISSION_DENIED)


def test_save_wraps_a_raw_mlflow_failure(manager, sklearn_model, tmp_path, monkeypatch):
    """No MlflowException may cross the public boundary unwrapped. A disk-full
    or permission failure inside flavor_module.save_model must surface as
    ArtifactError, with the original preserved as __cause__."""
    model, _ = sklearn_model
    monkeypatch.setattr(mlflow.sklearn, "save_model", _permission_denied)
    with pytest.raises(ArtifactError) as excinfo:
        manager.save_model_locally(model, path=str(tmp_path / "out"), flavor="sklearn")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_overwrite_refuses_cwd(manager, sklearn_model, monkeypatch):
    """save_model_locally(path='.', overwrite=True) must NOT rmtree the cwd."""
    model, _ = sklearn_model
    # Ensure the destination resolves to cwd and is non-empty (has listdir entries)
    monkeypatch.chdir(manager.client.tracking_uri.replace("sqlite:///", "").rsplit("/", 1)[0]
                      if "sqlite:///" in manager.client.tracking_uri
                      else ".")
    with pytest.raises(ConfigurationError, match="dangerous target"):
        manager.save_model_locally(model, path=".", flavor="sklearn", overwrite=True)


def test_overwrite_refuses_home_dir(manager, sklearn_model):
    """save_model_locally(path=home, overwrite=True) must NOT rmtree ~."""
    import os
    model, _ = sklearn_model
    home = os.path.expanduser("~")
    with pytest.raises(ConfigurationError, match="dangerous target"):
        manager.save_model_locally(model, path=home, flavor="sklearn", overwrite=True)


def test_overwrite_refuses_root(manager, sklearn_model):
    """save_model_locally(path='/', overwrite=True) must NOT rmtree /."""
    import os
    model, _ = sklearn_model
    with pytest.raises(ConfigurationError, match="dangerous target"):
        manager.save_model_locally(model, path=os.sep, flavor="sklearn", overwrite=True)


def test_save_local_static_method_works_without_manager(sklearn_model, tmp_path):
    """B5: save_local should be callable statically on MLflowManager."""
    from dbkmlflow import MLflowManager
    model, _ = sklearn_model
    destination = tmp_path / "static_out"
    result = MLflowManager.save_local(model, path=str(destination), flavor="sklearn")
    assert Path(result).is_dir()
    assert (Path(result) / "metadata.json").is_file()


def test_save_model_locally_infers_flavor_automatically(manager, sklearn_model, tmp_path):
    """B6: passing flavor='auto' or defaulting should infer sklearn from the model."""
    model, _ = sklearn_model
    destination = tmp_path / "auto_out"
    # Note: flavor="auto" is the default now, so we can just omit it
    manager.save_model_locally(model, path=str(destination))
    metadata = json.loads((destination / "metadata.json").read_text())
    assert metadata["flavor"] == "sklearn"

