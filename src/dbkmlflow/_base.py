"""Shared state and scoping for the manager mixins.

Implemented as a base class rather than a Protocol: mixins call helpers on
one another, and a Protocol would need every such method restated, drifting
out of sync silently. A shared base gives the same typing with no such trap.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import mlflow
from mlflow.tracking import MlflowClient

from .config import ENV_REGISTRY_URI, ENV_TRACKING_URI, ManagerConfig

_DATABRICKS_SCHEME = "databricks"


class _ManagerBase:
    """Attributes and scoping every mixin relies on."""

    config: ManagerConfig
    client: MlflowClient
    active_run_id: str | None

    @contextmanager
    def _mlflow_scope(self) -> Iterator[None]:
        """
        Apply this instance's URIs to MLflow's global state, then restore.

        MLflow's fluent API (mlflow.start_run, mlflow.<flavor>.log_model) reads
        process-global URIs, and the flavor log_model functions take no run_id,
        so global state cannot be avoided entirely. Scoping it keeps two
        managers from clobbering each other.

        This does NOT make the library thread-safe: MLflow's active run is
        per-thread global state. Use one manager per process.
        """
        previous_tracking = mlflow.get_tracking_uri()
        previous_registry = mlflow.get_registry_uri()
        # mlflow.set_tracking_uri/set_registry_uri write through to os.environ,
        # so restoring by calling them again leaks the *resolved* ambient URIs
        # into the environment as if the user had exported them. The next
        # manager's ManagerConfig.resolve() then reads them and inherits the
        # ambient registry, silently registering models to the wrong backend.
        # Snapshot the environment too, including "was unset".
        previous_env = {
            name: os.environ.get(name) for name in (ENV_TRACKING_URI, ENV_REGISTRY_URI)
        }
        try:
            if self.config.tracking_uri:
                mlflow.set_tracking_uri(self.config.tracking_uri)

            registry_target = self._effective_registry_uri()
            if registry_target:
                mlflow.set_registry_uri(registry_target)
            yield
        finally:
            mlflow.set_tracking_uri(previous_tracking)
            mlflow.set_registry_uri(previous_registry)
            # Undo the environment write-through, so the scope leaves no trace
            # for the next manager to inherit.
            for name, value in previous_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def _effective_registry_uri(self) -> str | None:
        """
        The registry this manager writes to and reads from.

        Single source of truth for both the MlflowClient and the fluent-API
        scope: if they disagree, models get registered where the client
        cannot find them.

        An explicit registry_uri always wins. Otherwise a non-Databricks
        tracking URI doubles as the registry, mirroring MlflowClient's own
        fallback. For Databricks it deliberately returns None: MLflow maps
        tracking "databricks" to registry "databricks-uc", and forcing
        "databricks" here would break Unity Catalog registration.
        """
        if self.config.registry_uri:
            return self.config.registry_uri
        if self.config.tracking_uri and not self._is_databricks_tracking():
            return self.config.tracking_uri
        return None

    def _is_databricks_tracking(self) -> bool:
        """True when tracking_uri targets a Databricks workspace."""
        uri = self.config.tracking_uri
        return uri is not None and uri.startswith(_DATABRICKS_SCHEME)
