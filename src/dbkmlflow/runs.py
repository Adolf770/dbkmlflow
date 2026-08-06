"""Experiment and run management."""
from __future__ import annotations

import contextlib
import functools
import logging
import typing
from typing import Any

import mlflow

from ._base import _ManagerBase
from .exceptions import ConfigurationError

logger = logging.getLogger(__name__)


class _RunsMixin(_ManagerBase):
    """Run and experiment management for MLflowManager."""

    def setup_experiment(self, *, experiment_name: str) -> str:
        """Return the id of an existing experiment, creating it if absent."""
        with self._mlflow_scope():
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is not None:
                logger.info(
                    "Using experiment %r (id=%s)", experiment_name, experiment.experiment_id
                )
                return str(experiment.experiment_id)
            experiment_id = str(mlflow.create_experiment(experiment_name))
            logger.info("Created experiment %r (id=%s)", experiment_name, experiment_id)
            return experiment_id

    def start_run(
        self,
        *,
        experiment_name: str,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        nested: bool = False,
    ) -> str:
        """
        Start a run and return its id.

        Tags are validated before being applied, so a run never ends up
        half-tagged when governance rejects the set.
        """
        if tags is not None:
            self._validate_tags(tags)

        experiment_id = self.setup_experiment(experiment_name=experiment_name)
        with self._mlflow_scope():
            active = mlflow.start_run(
                experiment_id=experiment_id, run_name=run_name, nested=nested
            )
            self.active_run_id = active.info.run_id
            if tags:
                mlflow.set_tags(tags)

        logger.info("Started run %s in %r", self.active_run_id, experiment_name)
        return str(self.active_run_id)

    def end_run(self, *, status: str = "FINISHED") -> None:
        """Terminate the active run, if any."""
        with self._mlflow_scope():
            if mlflow.active_run() is None:
                return
            ended = self.active_run_id
            mlflow.end_run(status=status)
        self.active_run_id = None
        logger.info("Ended run %s with status %s", ended, status)

    def _validate_tags(self, tags: dict[str, str]) -> None:
        missing = self.config.required_tags - set(tags)
        if missing:
            raise ConfigurationError(f"Missing required tags: {sorted(missing)}.")

    def set_tags(self, tags: dict[str, str]) -> None:
        """Apply tags to the active run, enforcing configured governance."""
        self._validate_tags(tags)
        with self._mlflow_scope():
            mlflow.set_tags(tags)
        logger.debug("Applied %d tags", len(tags))

    def log_params(self, params: dict[str, Any]) -> None:
        """Log parameters to the active run."""
        with self._mlflow_scope():
            mlflow.log_params(params)
        logger.debug("Logged %d parameters", len(params))

    def log_metrics(self, metrics: dict[str, float], *, step: int | None = None) -> None:
        """Log metrics to the active run."""
        with self._mlflow_scope():
            mlflow.log_metrics(metrics, step=step)
        logger.debug("Logged %d metrics", len(metrics))

    @contextlib.contextmanager
    def run(
        self,
        *,
        experiment_name: str,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        nested: bool = False,
    ) -> typing.Iterator[None]:
        """
        Context manager that automatically starts and ends a run.
        """
        self.start_run(
            experiment_name=experiment_name,
            run_name=run_name,
            tags=tags,
            nested=nested,
        )
        try:
            yield
        finally:
            self.end_run()

    def autolog(self, **kwargs: Any) -> None:
        """
        Enable MLflow autologging.
        Uses mlflow.autolog() under the hood, applying the manager's scope.
        """
        with self._mlflow_scope():
            mlflow.autolog(**kwargs)
        logger.info("Enabled MLflow autologging")

    def track(
        self,
        *,
        experiment_name: str,
        registered_model_name: str | None = None,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        flavor: str = "sklearn",
        alias: str | None = None,
        artifact_path: str = "model",
        signature: Any = None,
        input_example: Any = None,
    ) -> typing.Callable[[typing.Callable[..., Any]], typing.Callable[..., Any]]:
        """
        Decorator for training functions.

        Automatically starts a run, executes the function, and ends the run.
        If the function returns a tuple of (model, metrics) or just a model,
        and registered_model_name is provided, it automatically logs and
        registers the model.

        Registering requires a model signature, so pass `signature` or
        `input_example` alongside `registered_model_name`. Without one of
        them, log_model raises ConfigurationError rather than producing a
        version Unity Catalog would reject.
        """
        def decorator(func: typing.Callable[..., Any]) -> typing.Callable[..., Any]:
            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                with self.run(experiment_name=experiment_name, run_name=run_name, tags=tags):
                    result = func(*args, **kwargs)
                    
                    # If we don't have a registry target, we just return the result
                    if not registered_model_name:
                        return result
                        
                    model = None
                    metrics = None
                    returns_model_and_metrics = (
                        isinstance(result, tuple)
                        and len(result) == 2
                        and isinstance(result[1], dict)
                    )
                    if returns_model_and_metrics:
                        model, metrics = result
                    else:
                        model = result
                        
                    # We can't type hint log_model here directly because it's in _RegistryMixin,
                    # but self will be the combined MLflowManager at runtime.
                    if hasattr(self, "log_model"):
                        if metrics:
                            self.log_metrics(metrics)
                        self.log_model(
                            model,
                            artifact_path=artifact_path,
                            flavor=flavor,
                            registered_model_name=registered_model_name,
                            alias=alias,
                            signature=signature,
                            input_example=input_example,
                        )
                    return result
            return wrapper
        return decorator
