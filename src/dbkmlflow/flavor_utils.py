"""Mapping from a model-type tag to an MLflow flavor."""
from __future__ import annotations

import logging
from typing import Any

from .exceptions import ConfigurationError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mapa canónico: valor del tag 'modelo_tipo' → nombre del flavor de MLflow.
# ---------------------------------------------------------------------------
_MODELO_TIPO_FLAVOR_MAP: dict[str, str] = {
    # Scikit-learn
    "sklearn": "sklearn",
    "RandomForest": "sklearn",
    "GradientBoosting": "sklearn",
    "LogisticRegression": "sklearn",
    "LinearRegression": "sklearn",
    "SVM": "sklearn",
    "KNN": "sklearn",
    "DecisionTree": "sklearn",
    # XGBoost
    "xgboost": "xgboost",
    "XGBoost": "xgboost",
    # LightGBM
    "lightgbm": "lightgbm",
    "LightGBM": "lightgbm",
    # PyTorch
    "pytorch": "pytorch",
    "PyTorch": "pytorch",
    # TensorFlow / Keras
    "tensorflow": "tensorflow",
    "TensorFlow": "tensorflow",
    "keras": "tensorflow",
    "Keras": "tensorflow",
    # Pyfunc — lógica de negocio, modelos no-ML, sensores virtuales
    "pyfunc": "pyfunc",
    "sensor_virtual": "pyfunc",
}

SUPPORTED_FLAVORS: frozenset[str] = frozenset(_MODELO_TIPO_FLAVOR_MAP.values())


def resolve_flavor(value: str | None, *, for_writing: bool = False) -> str:
    """
    Resolve a model-type tag to an MLflow flavor name.

    Reading and writing differ on purpose. When reading, an unknown type
    falls back to pyfunc, which can load almost anything. When writing,
    guessing pyfunc would silently persist the model in the wrong format,
    so an unknown type is rejected instead.
    """
    if value in _MODELO_TIPO_FLAVOR_MAP:
        return _MODELO_TIPO_FLAVOR_MAP[str(value)]
    if value and value.startswith("pyfunc_"):
        return "pyfunc"

    if for_writing:
        raise ConfigurationError(
            f"Unknown model type {value!r}. Expected one of "
            f"{sorted(_MODELO_TIPO_FLAVOR_MAP)} or a 'pyfunc_' prefixed name."
        )

    if not value:
        return "pyfunc"
    logger.warning("Unknown model type %r; falling back to pyfunc for loading.", value)
    return "pyfunc"

def infer_flavor(model: Any) -> str:
    """
    Attempt to infer the MLflow flavor based on the model's Python class.
    Raises ConfigurationError if the flavor cannot be deduced.
    """
    model_module = type(model).__module__.split('.')[0].lower()
    
    if model_module in ("sklearn", "scikit_learn"):
        return "sklearn"
    elif model_module == "xgboost":
        return "xgboost"
    elif model_module == "lightgbm":
        return "lightgbm"
    elif model_module in ("torch", "pytorch"):
        return "pytorch"
    elif model_module in ("tensorflow", "keras"):
        return "tensorflow"
        
    raise ConfigurationError(
        f"Cannot automatically infer MLflow flavor for model of type {type(model).__name__} "
        f"(module {model_module}). Please provide the flavor explicitly."
    )

