"""A high-level client for managing the ML lifecycle with MLflow and Databricks."""
import logging

__version__ = "0.3.0"

from .client import MLflowManager
from .config import ManagerConfig
from .exceptions import (
    ArtifactError,
    ConfigurationError,
    DbkmlflowError,
    ModelNotFoundError,
    RegistryError,
    RunError,
)
from .lifecycle import ComparisonResult
from .main import get_mlflow_manager, reset_manager

__all__ = [
    "ArtifactError",
    "ComparisonResult",
    "ConfigurationError",
    "DbkmlflowError",
    "MLflowManager",
    "ManagerConfig",
    "ModelNotFoundError",
    "RegistryError",
    "RunError",
    "__version__",
    "get_mlflow_manager",
    "reset_manager",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())
