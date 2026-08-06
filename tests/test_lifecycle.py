"""Aliases, comparison, promotion and rollback."""
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import PERMISSION_DENIED

from dbkmlflow.exceptions import ModelNotFoundError, RegistryError
from dbkmlflow.lifecycle import ComparisonResult


@pytest.fixture
def versioned(manager, sklearn_model):
    """Register two versions with different metric values."""
    model, features = sklearn_model
    for score in (0.70, 0.85):
        manager.start_run(experiment_name="exp")
        manager.log_metrics({"test_r2": score})
        manager.log_model(model, artifact_path="model", flavor="sklearn",
                          registered_model_name="main.default.lifecycle_model",
                          input_example=features.head(1))
        manager.end_run()
    return "main.default.lifecycle_model"


def test_set_and_read_alias(manager, versioned):
    manager.set_alias(versioned, alias="champion", version=1)
    # ModelVersion.version is int on sqlite backends, str elsewhere; str()
    # keeps this assertion true under both.
    assert str(manager.client.get_model_version_by_alias(versioned, "champion").version) == "1"


def test_delete_alias(manager, versioned):
    manager.set_alias(versioned, alias="temp", version=1)
    manager.delete_alias(versioned, alias="temp")
    with pytest.raises(MlflowException):
        manager.client.get_model_version_by_alias(versioned, "temp")


def test_promote_moves_an_alias_between_stages(manager, versioned):
    manager.set_alias(versioned, alias="challenger", version=2)
    promoted = manager.promote(versioned, from_alias="challenger", to_alias="champion")
    # ModelVersion.version is int on sqlite backends, str elsewhere; str()
    # keeps these assertions true under both.
    assert str(promoted.version) == "2"
    assert str(manager.client.get_model_version_by_alias(versioned, "champion").version) == "2"


def test_get_model_metadata_includes_metrics(manager, versioned):
    manager.set_alias(versioned, alias="champion", version=2)
    metadata = manager.get_model_metadata(versioned, alias="champion")
    assert metadata["metrics"]["test_r2"] == 0.85
    # get_model_metadata normalizes "version" to str itself (its own return
    # contract), so this must hold with no cast on the assertion's side --
    # a cast here would paper over a regression instead of catching it.
    assert metadata["version"] == "2"
    assert isinstance(metadata["version"], str)


def test_compare_recommends_promotion_when_challenger_wins(manager, versioned):
    manager.set_alias(versioned, alias="champion", version=1)
    manager.set_alias(versioned, alias="challenger", version=2)
    result = manager.compare_models(versioned, metric="test_r2")
    assert isinstance(result, ComparisonResult)
    assert result.should_promote is True
    assert result.challenger_metric == 0.85


def test_compare_models_normalises_version_to_str(manager, versioned):
    """FINDING 2: ComparisonResult.champion_version / challenger_version are
    hinted str. On sqlite backends the raw ModelVersion.version is int, so
    the dataclass must actually normalize rather than pass the raw value
    through -- otherwise `if result.challenger_version == "2"`, exactly what
    the type hint invites, silently returns False."""
    manager.set_alias(versioned, alias="champion", version=1)
    manager.set_alias(versioned, alias="challenger", version=2)
    result = manager.compare_models(versioned, metric="test_r2")
    assert result.champion_version == "1"
    assert result.challenger_version == "2"
    assert isinstance(result.champion_version, str)
    assert isinstance(result.challenger_version, str)


def test_compare_rejects_promotion_when_champion_wins(manager, versioned):
    manager.set_alias(versioned, alias="champion", version=2)
    manager.set_alias(versioned, alias="challenger", version=1)
    assert manager.compare_models(versioned, metric="test_r2").should_promote is False


def test_lower_is_better_inverts_the_verdict(manager, versioned):
    manager.set_alias(versioned, alias="champion", version=2)
    manager.set_alias(versioned, alias="challenger", version=1)
    result = manager.compare_models(versioned, metric="test_r2", higher_is_better=False)
    assert result.should_promote is True


def test_first_model_is_promoted_when_no_champion_exists(manager, versioned):
    manager.set_alias(versioned, alias="challenger", version=1)
    result = manager.compare_models(versioned, metric="test_r2")
    assert result.should_promote is True
    assert result.champion_version is None


def test_compare_models_propagates_a_backend_failure_instead_of_promoting(
    manager, versioned, monkeypatch
):
    """FINDING 1 (safety): a backend failure while resolving the champion
    must never be silently reinterpreted as "no champion exists" -- that is
    a fail-open in a promotion decision. During a registry outage or a
    permissions problem, compare_models must raise, not return
    should_promote=True. Only a genuine, confirmed absence of the champion
    alias may promote by default."""
    manager.set_alias(versioned, alias="challenger", version=1)
    monkeypatch.setattr(manager.client, "get_registered_model", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.compare_models(versioned, metric="test_r2")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_rollback_restores_the_previous_version(manager, versioned):
    """B1: this path raised NameError on datetime and could never succeed."""
    manager.set_alias(versioned, alias="champion", version=2)
    restored = manager.rollback(versioned, reason="accuracy drift in production")
    # ModelVersion.version is int on sqlite backends, str elsewhere; str()
    # keeps these assertions true under both.
    assert str(restored.version) == "1"
    assert str(manager.client.get_model_version_by_alias(versioned, "champion").version) == "1"


def test_rollback_marks_the_defective_version(manager, versioned):
    manager.set_alias(versioned, alias="champion", version=2)
    manager.rollback(versioned, reason="drift")
    assert "DEFECTIVE" in manager.client.get_model_version(versioned, "2").description


def test_rollback_without_a_champion_raises_a_typed_error(manager, versioned):
    """B2: the raw MlflowException escaped the except clause."""
    with pytest.raises((ModelNotFoundError, RegistryError)):
        manager.rollback(versioned, reason="no champion set")


def test_rollback_with_no_earlier_version_raises(manager, versioned):
    manager.set_alias(versioned, alias="champion", version=1)
    with pytest.raises(ModelNotFoundError, match="stable"):
        manager.rollback(versioned, reason="nothing to fall back to")


def test_legacy_stage_api_is_gone(manager):
    """C6: stages are legacy in MLflow 3 and absent from Unity Catalog."""
    assert not hasattr(manager, "transition_model_stage")


def test_upload_model_train_is_gone(manager):
    assert not hasattr(manager, "upload_model_train")


def _permission_denied(*args, **kwargs):
    """A stand-in for a real backend failure: no privilege on UC, a network
    error, a backend outage. Constructed with the enum, not a string --
    MlflowException resolves an unknown string error_code to INTERNAL_ERROR
    silently, which would make these tests assert the wrong thing."""
    raise MlflowException("Permission denied.", error_code=PERMISSION_DENIED)


def test_set_alias_wraps_a_raw_mlflow_failure(manager, versioned, monkeypatch):
    """No MlflowException may cross the public boundary unwrapped."""
    monkeypatch.setattr(manager.client, "set_registered_model_alias", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.set_alias(versioned, alias="champion", version=1)
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_delete_alias_wraps_a_raw_mlflow_failure(manager, versioned, monkeypatch):
    manager.set_alias(versioned, alias="temp", version=1)
    monkeypatch.setattr(manager.client, "delete_registered_model_alias", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.delete_alias(versioned, alias="temp")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_get_model_metadata_wraps_an_alias_resolution_failure(manager, versioned, monkeypatch):
    monkeypatch.setattr(manager.client, "get_model_version_by_alias", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.get_model_metadata(versioned, alias="champion")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_get_model_metadata_wraps_a_version_lookup_failure(manager, versioned, monkeypatch):
    monkeypatch.setattr(manager.client, "get_model_version", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.get_model_metadata(versioned, version=1)
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_get_model_metadata_wraps_a_search_failure(manager, versioned, monkeypatch):
    """Neither alias nor version given: falls back to the list-style search."""
    monkeypatch.setattr(manager.client, "search_model_versions", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.get_model_metadata(versioned)
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_get_model_metadata_wraps_a_run_lookup_failure(manager, versioned, monkeypatch):
    manager.set_alias(versioned, alias="champion", version=1)
    monkeypatch.setattr(manager.client, "get_run", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.get_model_metadata(versioned, alias="champion")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_get_model_metadata_raises_clearly_when_version_has_no_run(
    manager, versioned, monkeypatch
):
    """A version can be registered without a source run (e.g. imported
    directly into Unity Catalog). ModelVersion.run_id is typed Optional for
    exactly this reason; get_model_metadata must fail with a clear message
    instead of passing None into MlflowClient.get_run()."""
    from types import SimpleNamespace

    runless = SimpleNamespace(version="1", run_id=None)
    monkeypatch.setattr(manager.client, "get_model_version", lambda *a, **kw: runless)
    with pytest.raises(RegistryError, match="no associated run"):
        manager.get_model_metadata(versioned, version=1)


def test_promote_wraps_a_failure_fetching_the_promoted_version(manager, versioned, monkeypatch):
    """promote() resolves from_alias and sets to_alias before its final
    get_model_version fetch; only that last call is patched here."""
    manager.set_alias(versioned, alias="challenger", version=2)
    monkeypatch.setattr(manager.client, "get_model_version", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.promote(versioned, from_alias="challenger", to_alias="champion")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_rollback_wraps_a_search_failure(manager, versioned, monkeypatch):
    manager.set_alias(versioned, alias="champion", version=2)
    monkeypatch.setattr(manager.client, "search_model_versions", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.rollback(versioned, reason="testing search wrap")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_rollback_wraps_an_update_model_version_failure(manager, versioned, monkeypatch):
    manager.set_alias(versioned, alias="champion", version=2)
    monkeypatch.setattr(manager.client, "update_model_version", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.rollback(versioned, reason="testing update wrap")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_rollback_wraps_a_failure_fetching_the_restored_version(manager, versioned, monkeypatch):
    """The defective version has already been marked and the alias already
    repointed by the time this last get_model_version call runs; only it is
    patched here."""
    manager.set_alias(versioned, alias="champion", version=2)
    monkeypatch.setattr(manager.client, "get_model_version", _permission_denied)
    with pytest.raises(RegistryError) as excinfo:
        manager.rollback(versioned, reason="testing final fetch wrap")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_compare_and_promote_promotes_when_better(manager, versioned):
    """If the challenger is better, it should be promoted to champion."""
    # Ensure v1 (champion) and v2 (challenger) exist with metrics
    manager.set_alias(versioned, alias="champion", version=1)
    manager.set_alias(versioned, alias="challenger", version=2)
    
    # We know v2 has better test_r2 (0.85 vs 0.70) from the versioned fixture
    promoted = manager.compare_and_promote(
        versioned,
        metric="test_r2",
        higher_is_better=True,
    )
    
    assert promoted is True
    # The champion should now be v2
    assert str(manager._version_by_alias(versioned, "champion").version) == "2"


def test_compare_and_promote_skips_when_worse(manager, versioned):
    """If the challenger is worse, it should NOT be promoted to champion."""
    # Ensure v1 (challenger) and v2 (champion) exist with metrics
    manager.set_alias(versioned, alias="champion", version=2)
    manager.set_alias(versioned, alias="challenger", version=1)
    
    # We know v1 has worse test_r2 (0.70 vs 0.85) from the versioned fixture
    promoted = manager.compare_and_promote(
        versioned,
        metric="test_r2",
        higher_is_better=True,
    )
    
    assert promoted is False
    # The champion should STILL be v2
    assert str(manager._version_by_alias(versioned, "champion").version) == "2"
