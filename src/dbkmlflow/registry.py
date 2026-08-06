"""Model registry operations."""
from __future__ import annotations

import importlib
import json
import logging
import os
import shutil
import tempfile
from datetime import datetime, timezone
from typing import Any

import mlflow
import pandas as pd
from mlflow.entities.model_registry import ModelVersion

from ._base import _ManagerBase
from .exceptions import (
    ArtifactError,
    ConfigurationError,
    ModelNotFoundError,
    RegistryError,
    RunError,
    wrap_mlflow_error,
)
from .flavor_utils import infer_flavor, resolve_flavor
from .naming import validate_model_name

logger = logging.getLogger(__name__)


class _RegistryMixin(_ManagerBase):
    """Model logging, loading and artifact handling."""

    def _require_active_run(self) -> str:
        active = mlflow.active_run()
        if active is None:
            raise RunError("No active run. Call start_run() first.")
        return str(active.info.run_id)

    def _prepare_registration(
        self,
        *,
        registered_model_name: str | None,
        signature: Any,
        input_example: Any,
    ) -> None:
        """Validate the name and the Unity Catalog signature requirement."""
        if registered_model_name is None:
            return
        validate_model_name(
            registered_model_name,
            registry_uri=self.config.registry_uri,
            mode=self.config.uc_validation,
        )
        if signature is None and input_example is None:
            raise ConfigurationError(
                f"Registering {registered_model_name!r} requires a model signature. "
                f"Pass signature=..., or input_example=... to have MLflow infer one. "
                f"Unity Catalog rejects versions without a signature."
            )

    def _finalize(
        self,
        *,
        registered_model_name: str | None,
        version: str | int | None,
        alias: str | None,
        metadata: dict[str, Any] | None,
    ) -> ModelVersion | None:
        if metadata:
            with self._mlflow_scope():
                mlflow.log_dict(metadata, "metadata.json")

        if registered_model_name is None or version is None:
            return None
        # MLflowClient's registry methods declare version: str; ModelInfo and
        # sqlite-backed stores both hand back int, so normalize once here.
        version_str = str(version)

        chosen_alias = alias or self.config.default_alias
        if chosen_alias:
            # Calls the client directly rather than _LifecycleMixin.set_alias:
            # a mixin must not depend on a sibling mixin, or the shared base
            # would have to declare every cross-mixin method to satisfy mypy.
            try:
                self.client.set_registered_model_alias(
                    registered_model_name, chosen_alias, version_str
                )
            except Exception as exc:
                raise wrap_mlflow_error(
                    exc, f"Setting alias @{chosen_alias} on {registered_model_name!r}"
                ) from exc

        try:
            return self.client.get_model_version(registered_model_name, version_str)
        except Exception as exc:
            raise wrap_mlflow_error(
                exc,
                f"Fetching registered version {version_str!r} of {registered_model_name!r}",
            ) from exc

    def log_model(
        self,
        model: Any,
        *,
        artifact_path: str,
        flavor: str = "auto",
        registered_model_name: str | None = None,
        alias: str | None = None,
        signature: Any = None,
        input_example: Any = None,
        pip_requirements: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelVersion | None:
        """
        Log a model under the given artifact path, optionally registering it.

        `flavor` accepts any key of the model-type map, so 'RandomForest' and
        'sklearn' both resolve to the sklearn flavor. If 'auto' (default), 
        it will attempt to infer the flavor from the model's class.

        Returns the registered ModelVersion, or None when not registering.
        """
        self._require_active_run()
        if flavor == "auto":
            flavor = infer_flavor(model)
            
        resolved = resolve_flavor(flavor, for_writing=True)
        if resolved == "pyfunc":
            raise ConfigurationError("For pyfunc models, use log_pyfunc_model().")

        self._prepare_registration(
            registered_model_name=registered_model_name,
            signature=signature,
            input_example=input_example,
        )

        try:
            flavor_module = importlib.import_module(f"mlflow.{resolved}")
        except ImportError as exc:
            raise ConfigurationError(
                f"The mlflow.{resolved} integration is not installed."
            ) from exc

        with self._mlflow_scope():
            # MLflow 3 renamed artifact_path to name; the public parameter keeps
            # the clearer intent-revealing name.
            try:
                info = flavor_module.log_model(
                    model,
                    name=artifact_path,
                    registered_model_name=registered_model_name,
                    signature=signature,
                    input_example=input_example,
                    pip_requirements=pip_requirements,
                )
            except Exception as exc:
                # This single MLflow call both writes artifacts and, when
                # registered_model_name is set, registers a version. We can't
                # tell from here which half failed, so pick the more likely
                # culprit: registration failures (missing UC privileges, name
                # conflicts) when we asked to register, plain artifact I/O
                # otherwise.
                default = RegistryError if registered_model_name else ArtifactError
                detail = f"Logging model to {artifact_path!r} (flavor={resolved})"
                if registered_model_name:
                    detail += f" and registering as {registered_model_name!r}"
                raise wrap_mlflow_error(exc, detail, default=default) from exc

        logger.info("Logged model to %r (flavor=%s)", artifact_path, resolved)
        return self._finalize(
            registered_model_name=registered_model_name,
            version=getattr(info, "registered_model_version", None),
            alias=alias,
            metadata=metadata,
        )

    def log_pyfunc_model(
        self,
        python_model: Any,
        *,
        artifact_path: str,
        config: dict[str, Any] | None = None,
        artifacts: dict[str, str] | None = None,
        code_paths: list[str] | None = None,
        registered_model_name: str | None = None,
        alias: str | None = None,
        signature: Any = None,
        input_example: Any = None,
        pip_requirements: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelVersion | None:
        """Log a pyfunc model, serialising `config` as a bundled artifact."""
        self._require_active_run()
        self._prepare_registration(
            registered_model_name=registered_model_name,
            signature=signature,
            input_example=input_example,
        )

        resolved_artifacts: dict[str, str] = dict(artifacts) if artifacts else {}
        with tempfile.TemporaryDirectory() as tmpdir:
            if config is not None:
                if "config" in resolved_artifacts:
                    raise ConfigurationError(
                        "The key 'config' is reserved when the config parameter is used."
                    )
                config_path = os.path.join(tmpdir, "config.json")
                with open(config_path, "w", encoding="utf-8") as handle:
                    json.dump(config, handle, indent=2, ensure_ascii=False)
                resolved_artifacts["config"] = config_path

            with self._mlflow_scope():
                try:
                    info = mlflow.pyfunc.log_model(
                        name=artifact_path,
                        python_model=python_model,
                        artifacts=resolved_artifacts or None,
                        code_paths=code_paths,
                        signature=signature,
                        input_example=input_example,
                        registered_model_name=registered_model_name,
                        pip_requirements=pip_requirements,
                    )
                except Exception as exc:
                    # Same reasoning as log_model: one call both writes and,
                    # optionally, registers; pick the default by which of
                    # those two this call was actually attempting.
                    default = RegistryError if registered_model_name else ArtifactError
                    detail = f"Logging pyfunc model to {artifact_path!r}"
                    if registered_model_name:
                        detail += f" and registering as {registered_model_name!r}"
                    raise wrap_mlflow_error(exc, detail, default=default) from exc

        logger.info("Logged pyfunc model to %r", artifact_path)
        return self._finalize(
            registered_model_name=registered_model_name,
            version=getattr(info, "registered_model_version", None),
            alias=alias,
            metadata=metadata,
        )

    def _resolve_version(
        self, name: str, *, alias: str | None, version: int | str | None
    ) -> ModelVersion:
        if alias is not None and version is not None:
            raise ConfigurationError("Pass either alias or version, not both.")
        validate_model_name(
            name, registry_uri=self.config.registry_uri, mode=self.config.uc_validation
        )
        try:
            if alias is not None:
                return self.client.get_model_version_by_alias(name, alias)
            if version is not None:
                return self.client.get_model_version(name, str(version))
            versions = self.client.search_model_versions(f"name='{name}'")
            if not versions:
                raise ModelNotFoundError(f"No versions registered for {name!r}.")
            return max(versions, key=lambda item: int(item.version))
        except ModelNotFoundError:
            raise
        except Exception as exc:
            raise wrap_mlflow_error(exc, f"Resolving version of {name!r}") from exc

    def _load_with_flavor(self, model_uri: str, model_type: str | None) -> Any:
        flavor = resolve_flavor(model_type)
        try:
            flavor_module = importlib.import_module(f"mlflow.{flavor}")
        except ImportError:
            logger.warning("mlflow.%s unavailable; loading through pyfunc.", flavor)
            return mlflow.pyfunc.load_model(model_uri)
        return flavor_module.load_model(model_uri)

    def load_model(
        self,
        name: str,
        *,
        alias: str | None = None,
        version: int | str | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """
        Load a registered model together with its metadata.

        Pass either `alias` or `version`. With neither, the latest version wins.

        Raises ModelNotFoundError when the model, version or alias is absent,
        and RegistryError for permission, network or backend failures. The two
        are kept distinct so a 403 is never reported as a missing model.
        """
        model_version = self._resolve_version(name, alias=alias, version=version)
        reference = alias if alias is not None else model_version.version
        model_uri = (
            f"models:/{name}@{alias}" if alias is not None
            else f"models:/{name}/{model_version.version}"
        )

        with self._mlflow_scope():
            # run_id is optional on ModelVersion (a version can be registered
            # without a source run), so both lookups below are skipped rather
            # than attempted with a None id. Either lookup failing is
            # tolerated: the run may have been deleted, and metadata.json is
            # optional.
            model_type = None
            if model_version.run_id is not None:
                try:
                    run = self.client.get_run(model_version.run_id)
                    model_type = run.data.tags.get("modelo_tipo")
                except Exception:
                    model_type = None

            try:
                model = self._load_with_flavor(model_uri, model_type)
            except Exception as exc:
                raise wrap_mlflow_error(
                    exc, f"Loading model from {model_uri!r}", default=ArtifactError
                ) from exc

            metadata: dict[str, Any] = {}
            if model_version.run_id is not None:
                try:
                    metadata_path = self.client.download_artifacts(
                        model_version.run_id, "metadata.json"
                    )
                    with open(metadata_path, encoding="utf-8") as handle:
                        metadata = json.load(handle)
                except Exception:
                    logger.debug("No metadata.json alongside %r", name)

        metadata["model_info"] = {
            "name": name,
            # ModelVersion.version comes back as int on sqlite-backed stores
            # and str on Databricks; normalize to str so callers get one type.
            "version": str(model_version.version),
            "alias": alias,
            "run_id": model_version.run_id,
            "created_at": model_version.creation_timestamp,
            "model_type": model_type,
            "loaded_at": datetime.now(timezone.utc).isoformat(),
        }
        logger.info("Loaded %r (%s)", name, reference)
        return model, metadata

    def download_model_artifacts(
        self,
        name: str,
        *,
        alias: str | None = None,
        version: int | str | None = None,
        dst_path: str | None = None,
    ) -> str:
        """Download a registered model's artifacts and return the local path."""
        model_version = self._resolve_version(name, alias=alias, version=version)
        with self._mlflow_scope():
            try:
                local_dir = mlflow.artifacts.download_artifacts(
                    artifact_uri=model_version.source, dst_path=dst_path
                )
            except Exception as exc:
                raise wrap_mlflow_error(
                    exc, f"Downloading artifacts for {name!r}", default=ArtifactError
                ) from exc
        logger.info("Downloaded artifacts for %r to %s", name, local_dir)
        return str(local_dir)

    def log_data_reference(
        self,
        *,
        source: str,
        timestamp: datetime,
        metadata: dict[str, Any],
        data_sample: Any = None,
    ) -> None:
        """Record where the training data came from, with an optional sample."""
        self._require_active_run()
        reference = {
            "source": source,
            "timestamp": timestamp.isoformat(),
            "metadata": metadata,
        }
        try:
            with self._mlflow_scope():
                mlflow.log_dict(reference, "data_references.json")
                if data_sample is not None:
                    if isinstance(data_sample, pd.DataFrame):
                        with tempfile.TemporaryDirectory() as tmpdir:
                            sample_path = os.path.join(tmpdir, f"{source}_sample.csv")
                            data_sample.head(10).to_csv(sample_path, index=False)
                            mlflow.log_artifact(sample_path, "data_samples")
                    else:
                        mlflow.log_text(
                            str(data_sample), f"data_samples/{source}_sample.txt"
                        )
        except Exception as exc:
            raise wrap_mlflow_error(
                exc, f"Logging data reference for {source!r}", default=ArtifactError
            ) from exc
        logger.info("Logged data reference for %r", source)

    def save_model_locally(
        self,
        model: Any,
        *,
        path: str,
        flavor: str = "auto",
        metrics: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> str:
        """
        Save model artifacts and metadata to a local directory.

        MLflow's save_model requires a destination that does not exist or is
        empty, so the directory is never pre-created here. `overwrite=True`
        clears an existing destination, which is what makes repeated runs of
        a training pipeline work.

        Returns the absolute destination path.
        """
        return self.save_local(
            model,
            path=path,
            flavor=flavor,
            metrics=metrics,
            overwrite=overwrite,
        )

    @staticmethod
    def save_local(
        model: Any,
        *,
        path: str,
        flavor: str = "auto",
        metrics: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> str:
        """
        Save model artifacts and metadata locally, without needing a manager instance.
        """
        if flavor == "auto":
            flavor = infer_flavor(model)
            
        resolved = resolve_flavor(flavor, for_writing=True)
        destination = os.path.abspath(path)

        if os.path.isdir(destination) and os.listdir(destination):
            if not overwrite:
                raise ConfigurationError(
                    f"Destination {destination!r} exists and is not empty. "
                    f"Pass overwrite=True to replace it."
                )
            # Guard against obviously dangerous paths: cwd, home, filesystem
            # root, or any path with fewer than 2 components above the root.
            # A public library doing rmtree on a user-supplied path must refuse
            # targets whose deletion would be catastrophic.
            _dangerous = {
                os.path.abspath(os.curdir),
                os.path.expanduser("~"),
                os.path.abspath(os.sep),
            }
            if destination in _dangerous:
                raise ConfigurationError(
                    f"Refusing to overwrite {destination!r} — it resolves to a "
                    f"dangerous target (current directory, home, or filesystem root). "
                    f"Use a subdirectory instead."
                )
            shutil.rmtree(destination)

        try:
            flavor_module = importlib.import_module(f"mlflow.{resolved}")
        except ImportError as exc:
            raise ConfigurationError(
                f"The mlflow.{resolved} integration is not installed."
            ) from exc

        try:
            flavor_module.save_model(model, path=destination)
        except Exception as exc:
            raise wrap_mlflow_error(
                exc,
                f"Saving model locally to {destination!r} (flavor={resolved})",
                default=ArtifactError,
            ) from exc

        active = mlflow.active_run()
        metadata = {
            "flavor": resolved,
            "requested_flavor": flavor,
            "run_id": active.info.run_id if active else None,
            "metrics": metrics or {},
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(os.path.join(destination, "metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

        logger.info("Saved model locally to %s", destination)
        return destination

