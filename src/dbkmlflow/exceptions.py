"""Custom exception types for the dbkmlflow library."""


class DbkmlflowError(Exception):
    """Base exception for all errors raised by the dbkmlflow library."""
    pass


class ConfigurationError(DbkmlflowError, ValueError):
    """
    Raised for configuration-related errors.

    This includes issues like missing mandatory tags, invalid model names that
    do not conform to the Unity Catalog standard, or using incorrect parameters
    in method calls.
    """
    pass


class RunError(DbkmlflowError, RuntimeError):
    """
    Raised for errors related to the state of an MLflow run.

    For example, this is raised when an operation requires an active run,
    but none is found.
    """
    pass


class ModelNotFoundError(DbkmlflowError, ValueError):
    """
    Raised when a requested model, version, or alias cannot be found in the
    MLflow Model Registry.
    """
    pass


class ArtifactError(DbkmlflowError):
    """
    Raised for errors that occur during the download or handling of
    model artifacts.
    """
    pass


class RegistryError(DbkmlflowError, RuntimeError):
    """
    Raised when the model registry rejects an operation for a reason other
    than the resource being absent: permissions, network, or backend failure.

    Kept distinct from ModelNotFoundError so that a 403 is never reported as
    a missing model, which sends operators looking in the wrong place.
    """


_NOT_FOUND_CODES = frozenset({"RESOURCE_DOES_NOT_EXIST", "ENDPOINT_NOT_FOUND"})


def wrap_mlflow_error(
    exc: BaseException,
    message: str,
    *,
    not_found: type[DbkmlflowError] = ModelNotFoundError,
    default: type[DbkmlflowError] = RegistryError,
) -> DbkmlflowError:
    """
    Translate a backend exception into the dbkmlflow hierarchy.

    Discrimination is done on MlflowException.error_code, never on message
    text, which is not part of any stability contract.

    The caller is responsible for `raise ... from exc` so that __cause__ is
    preserved.
    """
    code = getattr(exc, "error_code", None)
    chosen = not_found if code in _NOT_FOUND_CODES else default
    return chosen(f"{message}: {exc}")