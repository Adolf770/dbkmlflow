"""The MLflowManager facade."""
from __future__ import annotations

import logging
from types import TracebackType

from mlflow.tracking import MlflowClient

from ._base import _ManagerBase
from .config import ManagerConfig, UCValidation
from .lifecycle import _LifecycleMixin
from .registry import _RegistryMixin
from .runs import _RunsMixin

logger = logging.getLogger(__name__)


class MLflowManager(_RunsMixin, _RegistryMixin, _LifecycleMixin, _ManagerBase):
    """
    A single interface for tracking, registering and versioning models.

    Composed from _RunsMixin (experiments and runs), _RegistryMixin (logging,
    loading and artifacts) and _LifecycleMixin (aliases, comparison, rollback).

    Not thread-safe: MLflow's active run is process-global state. Use one
    manager per process.
    """

    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        registry_uri: str | None = None,
        required_tags: frozenset[str] | set[str] | None = None,
        default_alias: str | None = None,
        uc_validation: UCValidation | None = None,
    ) -> None:
        self.config = ManagerConfig.resolve(
            tracking_uri=tracking_uri,
            registry_uri=registry_uri,
            required_tags=required_tags,
            default_alias=default_alias,
            uc_validation=uc_validation,
        )
        # Explicitly wired, so the client never depends on global state.
        # registry_uri must be resolved here rather than left as None: with
        # None, MlflowClient binds to whatever registry is ambient at
        # construction time, so a second manager in the same process would
        # read from the first one's backend while writing to its own.
        self.client = MlflowClient(
            tracking_uri=self.config.tracking_uri,
            registry_uri=self._effective_registry_uri(),
        )
        self.active_run_id: str | None = None
        logger.debug("MLflowManager ready (tracking=%s)", self.config.tracking_uri)

    def __enter__(self) -> MLflowManager:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.end_run()
