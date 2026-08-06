# Changelog

## [0.3.0] - 2026-08-05

### Changed (breaking)

- Three-level `catalog.schema.model` names are now enforced **by default on
  every backend**, not only on Unity Catalog. `uc_validation` defaults to
  `"always"` instead of `"auto"`. This makes the naming standard uniform
  across local development and production: a name production rejects is now
  rejected locally too, at development time rather than at deployment.

  Code that registered models under a flat name against SQLite, a self-hosted
  server, or open-source MLflow will now raise `ConfigurationError`. Either
  adopt three-level names, or opt out per manager with
  `MLflowManager(uc_validation="auto")` (three-level only on Unity Catalog)
  or `MLflowManager(uc_validation="never")`.

### Added

- Ergonomic wrappers for the common lifecycle: `run()` context manager,
  `track()` decorator, `autolog()`, `compare_and_promote()`, `save_local()`,
  and `flavor="auto"` inference.

## [0.2.0] - 2026-08-05

Breaking release. Every public signature is now keyword-only, and several
methods were renamed or removed. There is no compatibility shim.

### Fixed
- `rollback` (was `rollback_to_stable_version`) referenced `datetime` without
  importing it, raising `NameError` on every call. The rollback path had never
  worked.
- The same method caught `ModelNotFoundError` while MLflow raises
  `MlflowException`, so the raw error escaped to the caller.
- Model-type values such as `"RandomForest"` were passed through as MLflow
  flavors instead of being resolved through the flavor map, so registering
  them failed despite being supported.
- `save_model_locally` created its destination directory before calling
  `save_model`, which requires a missing or empty path. Any second run failed.
- `load_model` wrapped every exception in `ModelNotFoundError`, reporting
  permission and network failures as missing models.
- The constructor mutated MLflow's global tracking and registry URIs, so two
  managers in one process clobbered each other.
- `_mlflow_scope` fell back to `tracking_uri` as `registry_uri` even for
  Databricks, which maps `"databricks"` tracking to `"databricks-uc"` for the
  registry internally. The fallback is now skipped for Databricks backends.
- `save_model_locally` with `overwrite=True` no longer accepts dangerous
  target paths (current directory, home directory, filesystem root) that
  would `rmtree` critical directories.

### Changed
- Requires Python >= 3.10 and MLflow >= 3.1, < 4. The source already used
  PEP 604 syntax that 3.8 and 3.9 cannot run.
- Mandatory tags are now opt-in and empty by default, configured through
  `required_tags` or `DBKMLFLOW_REQUIRED_TAGS` instead of
  `DBKMLFLOW_MANDATORY_TAG_N`.
- Three-level `catalog.schema.model` names are enforced only when the registry
  is Unity Catalog, so the library works with open-source MLflow.
- `compare_models` returns a `ComparisonResult` dataclass instead of a dict
  with Spanish keys.
- Registering a model without a signature or input example now fails in the
  library, with a message explaining the Unity Catalog requirement.

### Removed
- `transition_model_stage`: stages are legacy in MLflow 3 and do not exist in
  Unity Catalog. Use aliases.
- `upload_model_train`: absorbed by `log_model(..., alias=...)`.
- `get_mandatory_tags`: replaced by `ManagerConfig.required_tags`.

### Added
- `py.typed`, so consumers can see the type hints.
- `RegistryError`, `delete_alias`, `promote`, `reset_manager`.
- `version=` alongside `alias=` on `load_model` and `download_model_artifacts`.
