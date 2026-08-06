"""Convenience singleton for applications that want one shared manager."""
from __future__ import annotations

import logging

from .client import MLflowManager
from .config import UCValidation

logger = logging.getLogger(__name__)

_manager: MLflowManager | None = None


def get_mlflow_manager(
    *,
    tracking_uri: str | None = None,
    registry_uri: str | None = None,
    required_tags: frozenset[str] | set[str] | None = None,
    default_alias: str | None = None,
    uc_validation: UCValidation | None = None,
) -> MLflowManager:
    """
    Return the shared MLflowManager, creating it on first use.

    Keyword arguments mirror MLflowManager.__init__ and are forwarded to it
    on creation only; once the instance exists they are ignored. Call
    reset_manager() first to reconfigure.
    """
    global _manager
    if _manager is None:
        _manager = MLflowManager(
            tracking_uri=tracking_uri,
            registry_uri=registry_uri,
            required_tags=required_tags,
            default_alias=default_alias,
            uc_validation=uc_validation,
        )
    return _manager


def reset_manager() -> None:
    """
    Discard the shared manager so the next call builds a fresh one.

    Without this the singleton captured its configuration on first use with
    no way to change environments in-process, and tests leaked state between
    cases.

    Before discarding the reference, this ends the outgoing manager's active
    run (if any). MLflow's active run is process-global state (see
    _base.py._ManagerBase._mlflow_scope), so simply dropping the manager
    would leave that run open for whoever calls start_run() next, which
    either collides or nests unexpectedly with a manager that has no idea a
    run is already in progress.

    A failure while ending that run is logged, not raised: reset_manager()
    exists to guarantee a clean slate (it is the standard teardown between
    test cases and between environment switches), so it must not itself
    leave the singleton in a half-reset state. The reference is always
    cleared, even if ending the run fails.
    """
    global _manager
    if _manager is not None:
        try:
            _manager.end_run()
        except Exception:
            logger.warning(
                "Failed to end the active run while resetting the manager; "
                "the singleton is being discarded anyway.",
                exc_info=True,
            )
        finally:
            _manager = None
