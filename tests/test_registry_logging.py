"""Model logging: flavor resolution, UC signature rule, no deprecated kwargs."""
import warnings

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import PERMISSION_DENIED

from dbkmlflow.exceptions import ArtifactError, ConfigurationError, RegistryError


def test_logging_with_a_mapped_alias_flavor_works(manager, sklearn_model):
    """B3: 'RandomForest' is in the map and must work end to end."""
    model, features = sklearn_model
    manager.start_run(experiment_name="exp")
    version = manager.log_model(
        model,
        artifact_path="model",
        flavor="RandomForest",
        registered_model_name="main.default.rf_model",
        input_example=features.head(1),
    )
    manager.end_run()
    assert version is not None
    assert version.name == "main.default.rf_model"


def test_logging_emits_no_artifact_path_deprecation(manager, sklearn_model):
    """C4: MLflow 3 replaced artifact_path with name."""
    model, features = sklearn_model
    manager.start_run(experiment_name="exp")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manager.log_model(model, artifact_path="model", flavor="sklearn",
                          input_example=features.head(1))
    manager.end_run()
    deprecations = [w for w in caught if "artifact_path" in str(w.message)]
    assert not deprecations, f"deprecated kwarg still used: {deprecations}"


def test_registering_without_a_signature_fails_fast(manager, sklearn_model):
    """C2: Unity Catalog requires a signature; failing here beats failing in UC."""
    model, _ = sklearn_model
    manager.start_run(experiment_name="exp")
    with pytest.raises(ConfigurationError, match="signature"):
        manager.log_model(model, artifact_path="model", flavor="sklearn",
                          registered_model_name="main.default.unsigned_model")
    manager.end_run()


def test_logging_without_registering_needs_no_signature(manager, sklearn_model):
    model, _ = sklearn_model
    manager.start_run(experiment_name="exp")
    assert manager.log_model(model, artifact_path="model", flavor="sklearn") is None
    manager.end_run()


def test_alias_is_assigned_in_one_call(manager, sklearn_model):
    model, features = sklearn_model
    manager.start_run(experiment_name="exp")
    manager.log_model(model, artifact_path="model", flavor="sklearn",
                      registered_model_name="main.default.aliased", alias="champion",
                      input_example=features.head(1))
    manager.end_run()
    assert manager.client.get_model_version_by_alias("main.default.aliased", "champion") is not None


def test_default_alias_from_config_is_applied(tracking_uri, sklearn_model):
    from dbkmlflow import MLflowManager

    model, features = sklearn_model
    mgr = MLflowManager(tracking_uri=tracking_uri, registry_uri=tracking_uri,
                        default_alias="staging")
    mgr.start_run(experiment_name="exp")
    mgr.log_model(model, artifact_path="model", flavor="sklearn",
                  registered_model_name="main.default.defaulted", input_example=features.head(1))
    mgr.end_run()
    assert mgr.client.get_model_version_by_alias("main.default.defaulted", "staging") is not None


def test_sequential_registrations_increment_version(manager, sklearn_model):
    """Two sequential registrations of the same model get versions 1, then 2.

    Renamed from test_version_comes_from_model_info_not_a_sorted_guess: that
    name claimed a guarantee this body cannot check. Both calls here are
    sequential and single-threaded, and the deleted sorting heuristic
    (filter search_model_versions by run_id, take the max) produces the
    identical (1, 2) sequence in any non-concurrent scenario -- version
    numbers are monotonic, so "highest version from this run" and "the
    version this call just created" coincide whenever nothing else can run
    in between. Reintroducing that heuristic would NOT fail this test. It is
    kept as a plain regression check on the increment behaviour; see
    test_version_never_consults_search_model_versions below for the test
    that actually discriminates the two implementations.
    """
    model, features = sklearn_model
    manager.start_run(experiment_name="exp")
    first = manager.log_model(model, artifact_path="model", flavor="sklearn",
                              registered_model_name="main.default.counted",
                              input_example=features.head(1))
    manager.end_run()
    manager.start_run(experiment_name="exp")
    second = manager.log_model(model, artifact_path="model", flavor="sklearn",
                               registered_model_name="main.default.counted",
                               input_example=features.head(1))
    manager.end_run()
    # MLflow's sqlalchemy store persists ModelVersion.version as SQL INTEGER
    # (SqlModelVersion.version column type is INTEGER), so on sqlite:///
    # backends it comes back as int rather than str, regardless of client
    # call path (search_model_versions, get_model_version, or by alias) or
    # of what type is passed in. Cast both sides so the assertion checks the
    # thing the test is actually about -- 1 then 2 -- without depending on
    # that store detail.
    assert (str(first.version), str(second.version)) == ("1", "2")


def test_version_never_consults_search_model_versions(manager, sklearn_model, monkeypatch):
    """Genuinely discriminating regression guard for the deleted sorting guess.

    No sequential (non-concurrent) test can tell the ModelInfo-sourced version
    apart from the old sorted-guess one by comparing values alone: version
    numbers are monotonic, so both approaches agree whenever nothing else can
    register in between. Instead, this proves the *mechanism*: it poisons
    search_model_versions so that any code path still consulting it -- e.g. a
    reintroduced _resolve_registered_model_version -- fails immediately,
    while the current ModelInfo.registered_model_version-based implementation
    never calls it at all and is unaffected.
    """
    model, features = sklearn_model

    def poisoned(*args, **kwargs):
        raise AssertionError(
            "log_model must source the version from ModelInfo, not from "
            "search_model_versions"
        )

    monkeypatch.setattr(manager.client, "search_model_versions", poisoned)
    manager.start_run(experiment_name="exp")
    result = manager.log_model(model, artifact_path="model", flavor="sklearn",
                               registered_model_name="main.default.not_sorted",
                               input_example=features.head(1))
    manager.end_run()
    assert result is not None
    assert str(result.version) == "1"


def test_logging_without_an_active_run_is_rejected(manager, sklearn_model):
    from dbkmlflow.exceptions import RunError

    model, _ = sklearn_model
    with pytest.raises(RunError, match="active run"):
        manager.log_model(model, artifact_path="model", flavor="sklearn")


def test_metadata_is_logged_alongside_the_model(manager, sklearn_model):
    model, _ = sklearn_model
    run_id = manager.start_run(experiment_name="exp")
    manager.log_model(model, artifact_path="model", flavor="sklearn",
                      metadata={"platform": "test"})
    manager.end_run()
    artifacts = {a.path for a in manager.client.list_artifacts(run_id)}
    assert "metadata.json" in artifacts


def test_pyfunc_model_logs_and_registers(manager):
    class Echo(mlflow.pyfunc.PythonModel):
        def predict(self, context, model_input, params=None):
            return [0] * len(model_input)

    manager.start_run(experiment_name="exp")
    version = manager.log_pyfunc_model(
        Echo(), artifact_path="pf", config={"threshold": 1},
        registered_model_name="main.default.pf_model",
        signature=mlflow.models.infer_signature([[1]], [0]),
    )
    manager.end_run()
    assert version is not None


def test_pyfunc_rejects_a_config_key_collision(manager):
    class Echo(mlflow.pyfunc.PythonModel):
        def predict(self, context, model_input, params=None):
            return []

    manager.start_run(experiment_name="exp")
    with pytest.raises(ConfigurationError, match="config"):
        manager.log_pyfunc_model(Echo(), artifact_path="pf", config={"a": 1},
                                 artifacts={"config": "/tmp/x.json"})
    manager.end_run()


def _permission_denied(*args, **kwargs):
    """A stand-in for a real backend failure: no CREATE privilege on UC, a
    name conflict, a network error. Constructed with the enum, not a string
    -- MlflowException resolves an unknown string error_code to INTERNAL_ERROR
    silently, which would make these tests assert the wrong thing."""
    raise MlflowException("Permission denied.", error_code=PERMISSION_DENIED)


def test_log_model_wraps_a_registration_failure(manager, sklearn_model, monkeypatch):
    """B-fix: a raw MlflowException from the registering log_model call must
    not cross the public boundary. Registering is attempted here, so the
    registry-problem default applies."""
    model, features = sklearn_model
    monkeypatch.setattr(mlflow.sklearn, "log_model", _permission_denied)
    manager.start_run(experiment_name="exp")
    with pytest.raises(RegistryError) as excinfo:
        manager.log_model(model, artifact_path="model", flavor="sklearn",
                          registered_model_name="main.default.perm_denied",
                          input_example=features.head(1))
    manager.end_run()
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_log_model_wraps_an_artifact_write_failure(manager, sklearn_model, monkeypatch):
    """Same call site, but not registering: the failure is a plain artifact
    write, so it must surface as ArtifactError, not RegistryError."""
    model, features = sklearn_model
    monkeypatch.setattr(mlflow.sklearn, "log_model", _permission_denied)
    manager.start_run(experiment_name="exp")
    with pytest.raises(ArtifactError) as excinfo:
        manager.log_model(model, artifact_path="model", flavor="sklearn",
                          input_example=features.head(1))
    manager.end_run()
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_log_pyfunc_model_wraps_a_registration_failure(manager, monkeypatch):
    class Echo(mlflow.pyfunc.PythonModel):
        def predict(self, context, model_input, params=None):
            return []

    monkeypatch.setattr(mlflow.pyfunc, "log_model", _permission_denied)
    manager.start_run(experiment_name="exp")
    with pytest.raises(RegistryError) as excinfo:
        manager.log_pyfunc_model(
            Echo(), artifact_path="pf", registered_model_name="main.default.pf_perm_denied",
            signature=mlflow.models.infer_signature([[1]], [0]),
        )
    manager.end_run()
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_finalize_wraps_a_failure_fetching_the_registered_version(
    manager, sklearn_model, monkeypatch
):
    """The final get_model_version call in _finalize is a registry read, so
    the default RegistryError applies. This exercises it in isolation: no
    alias is requested, so set_registered_model_alias (already wrapped) is
    never called, and the real registration succeeds before the patched
    get_model_version raises."""
    model, features = sklearn_model
    monkeypatch.setattr(manager.client, "get_model_version", _permission_denied)
    manager.start_run(experiment_name="exp")
    with pytest.raises(RegistryError) as excinfo:
        manager.log_model(model, artifact_path="model", flavor="sklearn",
                          registered_model_name="main.default.fetch_fails",
                          input_example=features.head(1))
    manager.end_run()
    assert isinstance(excinfo.value.__cause__, MlflowException)
