"""A 403 must not be reported as 'model not found'."""
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import PERMISSION_DENIED, RESOURCE_DOES_NOT_EXIST

from dbkmlflow.exceptions import (
    ArtifactError,
    DbkmlflowError,
    ModelNotFoundError,
    RegistryError,
    wrap_mlflow_error,
)


def test_missing_resource_maps_to_model_not_found():
    exc = MlflowException("nope", error_code=RESOURCE_DOES_NOT_EXIST)
    assert isinstance(wrap_mlflow_error(exc, "loading model"), ModelNotFoundError)


def test_permission_denied_does_not_map_to_model_not_found():
    exc = MlflowException("denied", error_code=PERMISSION_DENIED)
    wrapped = wrap_mlflow_error(exc, "loading model")
    assert isinstance(wrapped, RegistryError)
    assert not isinstance(wrapped, ModelNotFoundError)


def test_non_mlflow_error_uses_the_default_class():
    assert isinstance(wrap_mlflow_error(OSError("disk"), "downloading"), RegistryError)


def test_default_class_is_overridable():
    exc = MlflowException("boom", error_code=PERMISSION_DENIED)
    assert isinstance(wrap_mlflow_error(exc, "x", default=ArtifactError), ArtifactError)


def test_message_keeps_the_original_text():
    exc = MlflowException("original detail", error_code=PERMISSION_DENIED)
    assert "original detail" in str(wrap_mlflow_error(exc, "loading model"))
    assert "loading model" in str(wrap_mlflow_error(exc, "loading model"))


def test_registry_error_is_part_of_the_public_hierarchy():
    assert issubclass(RegistryError, DbkmlflowError)
