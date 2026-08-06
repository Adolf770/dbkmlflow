"""Real MLflow backend for tests.

Rationale: the previous suite used @patch('mlflow.tracking.MlflowClient'),
which does not patch the symbol client.py already imported via `from ... import`.
The real client was instantiated and the suite passed green while the library
was broken. These fixtures run against a real sqlite-backed MLflow store.

The filesystem store (./mlruns) is not an option: MLflow 3.15 rejects it
unless MLFLOW_ALLOW_FILE_STORE is set.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import pytest


@pytest.fixture
def tracking_uri(tmp_path) -> str:
    """An isolated sqlite tracking store, one per test."""
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


@pytest.fixture
def manager(tracking_uri: str):
    """A manager wired to the isolated store, with no tag governance."""
    from dbkmlflow import MLflowManager

    mgr = MLflowManager(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    yield mgr
    mgr.end_run()


@pytest.fixture
def sklearn_model() -> tuple[Any, pd.DataFrame]:
    """A trained model plus a frame usable as input_example."""
    from sklearn.ensemble import RandomForestRegressor

    features = pd.DataFrame({"f1": [1, 2, 3], "f2": [4, 5, 6]})
    target = pd.Series([1.0, 2.0, 3.0])
    return RandomForestRegressor(n_estimators=3, random_state=0).fit(features, target), features
