"""Precedence: explicit argument > environment variable > default."""
import dataclasses

import pytest

from dbkmlflow.config import ManagerConfig


def test_defaults_impose_no_tag_governance():
    """Tags stay opt-in: a new user's first call must not be rejected."""
    cfg = ManagerConfig.resolve()
    assert cfg.required_tags == frozenset()
    assert cfg.default_alias is None


def test_three_level_naming_is_enforced_by_default():
    """Naming is a standard, unlike tags: it applies on every backend."""
    assert ManagerConfig.resolve().uc_validation == "always"


def test_explicit_argument_beats_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://from-env")
    assert ManagerConfig.resolve(tracking_uri="http://explicit").tracking_uri == "http://explicit"


def test_environment_is_used_when_argument_is_absent(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://from-env")
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "databricks-uc")
    cfg = ManagerConfig.resolve()
    assert cfg.tracking_uri == "http://from-env"
    assert cfg.registry_uri == "databricks-uc"


def test_required_tags_parse_from_a_single_csv_variable(monkeypatch):
    monkeypatch.setenv("DBKMLFLOW_REQUIRED_TAGS", "owner, project ,stage")
    assert ManagerConfig.resolve().required_tags == frozenset({"owner", "project", "stage"})


def test_blank_entries_in_the_csv_are_dropped(monkeypatch):
    monkeypatch.setenv("DBKMLFLOW_REQUIRED_TAGS", "owner,,  ,project")
    assert ManagerConfig.resolve().required_tags == frozenset({"owner", "project"})


def test_default_alias_from_environment(monkeypatch):
    monkeypatch.setenv("DBKMLFLOW_DEFAULT_ALIAS", "challenger")
    assert ManagerConfig.resolve().default_alias == "challenger"


def test_no_implicit_developer_alias(monkeypatch):
    monkeypatch.delenv("DBKMLFLOW_DEFAULT_ALIAS", raising=False)
    assert ManagerConfig.resolve().default_alias is None


def test_config_is_immutable():
    cfg = ManagerConfig.resolve()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.tracking_uri = "http://mutated"  # type: ignore[misc]


def test_invalid_uc_validation_mode_is_rejected():
    from dbkmlflow.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="uc_validation"):
        ManagerConfig.resolve(uc_validation="sometimes")  # type: ignore[arg-type]


def test_explicit_empty_string_beats_environment_for_tracking_uri(monkeypatch):
    """An explicit falsy value must still win over the environment variable."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://from-env")
    assert ManagerConfig.resolve(tracking_uri="").tracking_uri == ""


def test_explicit_empty_string_beats_environment_for_registry_uri(monkeypatch):
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "databricks-uc")
    assert ManagerConfig.resolve(registry_uri="").registry_uri == ""


def test_explicit_empty_string_beats_environment_for_default_alias(monkeypatch):
    monkeypatch.setenv("DBKMLFLOW_DEFAULT_ALIAS", "challenger")
    assert ManagerConfig.resolve(default_alias="").default_alias == ""


def test_explicit_empty_required_tags_beats_environment(monkeypatch):
    """Regression guard: required_tags already used the correct sentinel pattern."""
    monkeypatch.setenv("DBKMLFLOW_REQUIRED_TAGS", "owner,project")
    assert ManagerConfig.resolve(required_tags=frozenset()).required_tags == frozenset()


def test_direct_construction_rejects_invalid_uc_validation():
    """ManagerConfig is public API (Task 13 exports it); direct construction must be guarded too."""
    from dbkmlflow.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="uc_validation"):
        ManagerConfig(uc_validation="sometimes")  # type: ignore[arg-type]


def test_resolve_rejects_empty_string_uc_validation():
    """An explicit falsy uc_validation must be rejected, not silently replaced by 'auto'."""
    from dbkmlflow.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="uc_validation"):
        ManagerConfig.resolve(uc_validation="")  # type: ignore[arg-type]
