"""High-level model lifecycle operations."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from mlflow.entities.model_registry import ModelVersion

from ._base import _ManagerBase
from .exceptions import (
    ConfigurationError,
    ModelNotFoundError,
    RegistryError,
    wrap_mlflow_error,
)
from .naming import validate_model_name

logger = logging.getLogger(__name__)

_ROLLBACK_MARKER = "DEFECTIVE"


@dataclass(frozen=True)
class ComparisonResult:
    """Verdict of comparing a challenger against the incumbent champion."""

    should_promote: bool
    reason: str
    metric: str
    champion_version: str | None
    challenger_version: str
    champion_metric: float | None
    challenger_metric: float


class _LifecycleMixin(_ManagerBase):
    """Alias management, comparison, promotion and rollback."""

    def _validate(self, name: str) -> None:
        validate_model_name(
            name, registry_uri=self.config.registry_uri, mode=self.config.uc_validation
        )

    def set_alias(self, name: str, *, alias: str, version: str | int) -> None:
        """Point an alias at a specific model version."""
        self._validate(name)
        try:
            self.client.set_registered_model_alias(name, alias, str(version))
        except Exception as exc:
            raise wrap_mlflow_error(exc, f"Setting alias @{alias} on {name!r}") from exc
        logger.info("Alias @%s -> %r v%s", alias, name, version)

    def delete_alias(self, name: str, *, alias: str) -> None:
        """Remove an alias from a registered model."""
        self._validate(name)
        try:
            self.client.delete_registered_model_alias(name, alias)
        except Exception as exc:
            raise wrap_mlflow_error(exc, f"Deleting alias @{alias} on {name!r}") from exc
        logger.info("Deleted alias @%s from %r", alias, name)

    def _version_by_alias(self, name: str, alias: str) -> ModelVersion:
        try:
            return self.client.get_model_version_by_alias(name, alias)
        except Exception as exc:
            # MLflow raises MlflowException here, never ModelNotFoundError.
            raise wrap_mlflow_error(exc, f"Resolving @{alias} on {name!r}") from exc

    def _get_version(self, name: str, version: str | int) -> ModelVersion:
        try:
            return self.client.get_model_version(name, str(version))
        except Exception as exc:
            raise wrap_mlflow_error(exc, f"Reading {name!r} v{version}") from exc

    def _search_versions(self, name: str) -> list[ModelVersion]:
        try:
            return self.client.search_model_versions(f"name='{name}'")
        except Exception as exc:
            raise wrap_mlflow_error(exc, f"Listing versions of {name!r}") from exc

    def _model_aliases(self, name: str) -> dict[str, str]:
        """Return the alias -> version mapping configured on a registered model.

        Used to test whether an alias exists without going through
        get_model_version_by_alias's exception path: MLflow does not use a
        consistent "not found" error_code for a missing alias (the
        sqlalchemy-backed store raises INVALID_PARAMETER_VALUE, the same
        code used for malformed input, not RESOURCE_DOES_NOT_EXIST), so
        alias-missing cannot be reliably told apart from a genuine backend
        failure by error_code alone. Checking membership in this dict sidesteps
        that ambiguity entirely.
        """
        try:
            return dict(self.client.get_registered_model(name).aliases)
        except Exception as exc:
            raise wrap_mlflow_error(exc, f"Reading registered model {name!r}") from exc

    def promote(self, name: str, *, from_alias: str, to_alias: str) -> ModelVersion:
        """Move the version behind `from_alias` onto `to_alias`."""
        self._validate(name)
        source = self._version_by_alias(name, from_alias)
        self.set_alias(name, alias=to_alias, version=source.version)
        logger.info("Promoted %r v%s: @%s -> @%s", name, source.version, from_alias, to_alias)
        return self._get_version(name, source.version)

    def get_model_metadata(
        self, name: str, *, version: str | int | None = None, alias: str | None = None
    ) -> dict[str, Any]:
        """Return params, metrics and tags for a model version."""
        if alias is not None and version is not None:
            raise ConfigurationError("Pass either alias or version, not both.")
        self._validate(name)

        if alias is not None:
            model_version = self._version_by_alias(name, alias)
        elif version is not None:
            model_version = self._get_version(name, version)
        else:
            versions = self._search_versions(name)
            if not versions:
                raise ModelNotFoundError(f"No versions registered for {name!r}.")
            model_version = max(versions, key=lambda item: int(item.version))

        if model_version.run_id is None:
            # A version can be registered without a source run; there is
            # nothing to read params, metrics or tags from.
            raise RegistryError(
                f"{name!r} v{model_version.version} has no associated run; "
                f"cannot read its metadata."
            )
        try:
            run = self.client.get_run(model_version.run_id)
        except Exception as exc:
            raise wrap_mlflow_error(
                exc, f"Reading run {model_version.run_id!r} for {name!r}"
            ) from exc

        return {
            "name": name,
            # ModelVersion.version comes back as int on sqlite-backed stores
            # and str on Databricks; normalize once here so every caller
            # (including ComparisonResult, sourced from this dict) gets one
            # type, matching this dict's declared return contract.
            "version": str(model_version.version),
            "alias": alias,
            "description": model_version.description,
            "created_at": model_version.creation_timestamp,
            "run_id": model_version.run_id,
            "params": run.data.params,
            "metrics": run.data.metrics,
            "tags": run.data.tags,
        }

    def compare_models(
        self,
        name: str,
        *,
        metric: str,
        higher_is_better: bool = True,
        champion_alias: str = "champion",
        challenger_alias: str = "challenger",
    ) -> ComparisonResult:
        """
        Compare the challenger against the champion on a single metric.

        With no champion registered, the challenger is promoted: there is
        nothing to lose against. A backend failure while checking for a
        champion is NOT the same thing as confirming none is registered, and
        is never treated as "no champion" -- it propagates, because silently
        promoting an unvetted challenger during a registry outage is worse
        than failing the call.
        """
        self._validate(name)
        challenger = self.get_model_metadata(name, alias=challenger_alias)
        challenger_metric = challenger["metrics"].get(metric)
        if challenger_metric is None:
            raise ConfigurationError(
                f"Challenger {name!r} v{challenger['version']} has no metric {metric!r}."
            )

        # Existence is checked structurally (alias membership), not by
        # catching an exception from the alias lookup: a missing alias and a
        # genuine backend failure are not reliably distinguishable by
        # error_code alone (see _model_aliases), so exception-based control
        # flow here would risk exactly the fail-open this guards against.
        if champion_alias in self._model_aliases(name):
            champion = self.get_model_metadata(name, alias=champion_alias)
            champion_metric = champion["metrics"].get(metric)
            champion_version = champion["version"]
        else:
            champion_metric, champion_version = None, None

        if champion_metric is None:
            return ComparisonResult(
                should_promote=True,
                reason=f"No champion holding metric {metric!r}; promoting challenger.",
                metric=metric,
                champion_version=champion_version,
                challenger_version=challenger["version"],
                champion_metric=None,
                challenger_metric=challenger_metric,
            )

        wins = (
            challenger_metric > champion_metric
            if higher_is_better
            else challenger_metric < champion_metric
        )
        return ComparisonResult(
            should_promote=wins,
            reason=f"challenger {metric}={challenger_metric} vs champion {champion_metric}",
            metric=metric,
            champion_version=champion_version,
            challenger_version=challenger["version"],
            champion_metric=champion_metric,
            challenger_metric=challenger_metric,
        )

    def compare_and_promote(
        self,
        name: str,
        *,
        metric: str,
        higher_is_better: bool = True,
        champion_alias: str = "champion",
        challenger_alias: str = "challenger",
    ) -> bool:
        """
        Compare the challenger against the champion and promote it if better.
        
        Returns True if the challenger was promoted, False otherwise.
        """
        result = self.compare_models(
            name,
            metric=metric,
            higher_is_better=higher_is_better,
            champion_alias=champion_alias,
            challenger_alias=challenger_alias,
        )
        
        if result.should_promote:
            self.promote(name, from_alias=challenger_alias, to_alias=champion_alias)
            logger.info(
                "Promoted %r v%s to @%s. Reason: %s",
                name, result.challenger_version, champion_alias, result.reason
            )
            return True
            
        logger.info(
            "Did not promote %r v%s. Reason: %s",
            name, result.challenger_version, result.reason
        )
        return False

    def rollback(self, name: str, *, reason: str, alias: str = "champion") -> ModelVersion:
        """
        Repoint `alias` at the newest earlier version not marked defective,
        and annotate the version being rolled back.

        Returns the restored ModelVersion.
        """
        self._validate(name)
        logger.warning("Rollback starting for %r: %s", name, reason)

        defective = self._version_by_alias(name, alias)
        defective_number = int(defective.version)

        all_versions = self._search_versions(name)
        candidates = [
            item
            for item in all_versions
            if int(item.version) < defective_number
            and _ROLLBACK_MARKER not in (item.description or "")
        ]
        if not candidates:
            raise ModelNotFoundError(
                f"No earlier stable version of {name!r} to roll back to."
            )

        restored = max(candidates, key=lambda item: int(item.version))
        timestamp = datetime.now(timezone.utc).isoformat()
        try:
            self.client.update_model_version(
                name=name,
                version=defective.version,
                description=f"{_ROLLBACK_MARKER} - {reason} | rolled back at {timestamp}",
            )
        except Exception as exc:
            raise wrap_mlflow_error(
                exc, f"Marking {name!r} v{defective.version} as defective"
            ) from exc

        self.set_alias(name, alias=alias, version=restored.version)
        logger.info("Rollback complete: %r restored to v%s", name, restored.version)
        return self._get_version(name, restored.version)
