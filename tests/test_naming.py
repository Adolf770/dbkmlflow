"""Three-level names are a Unity Catalog rule, not an MLflow rule."""
import pytest

from dbkmlflow.exceptions import ConfigurationError
from dbkmlflow.naming import is_unity_catalog, validate_model_name


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("databricks-uc", True),
        ("databricks-uc://profile", True),
        ("databricks", False),
        ("sqlite:///mlflow.db", False),
        ("http://localhost:5000", False),
        (None, False),
    ],
)
def test_unity_catalog_detection(uri, expected):
    assert is_unity_catalog(uri) is expected


def test_auto_mode_allows_plain_names_off_unity_catalog():
    validate_model_name("my_model", registry_uri="sqlite:///x.db", mode="auto")


def test_auto_mode_requires_three_levels_on_unity_catalog():
    with pytest.raises(ConfigurationError, match="three-level"):
        validate_model_name("my_model", registry_uri="databricks-uc", mode="auto")


def test_auto_mode_accepts_three_levels_on_unity_catalog():
    validate_model_name("cat.schema.model", registry_uri="databricks-uc", mode="auto")


def test_always_mode_requires_three_levels_anywhere():
    with pytest.raises(ConfigurationError, match="three-level"):
        validate_model_name("my_model", registry_uri="sqlite:///x.db", mode="always")


def test_never_mode_skips_validation_even_on_unity_catalog():
    validate_model_name("my_model", registry_uri="databricks-uc", mode="never")


def test_empty_segments_are_rejected():
    with pytest.raises(ConfigurationError):
        validate_model_name("cat..model", registry_uri="databricks-uc", mode="auto")


@pytest.mark.parametrize("bad", ["", "   "])
def test_blank_names_are_always_rejected(bad):
    with pytest.raises(ConfigurationError, match="non-empty"):
        validate_model_name(bad, registry_uri=None, mode="never")


# --- The three-level form is a technical standard, enforced by default ---


def test_default_mode_is_always_not_auto():
    """Registered names must be three-level on every backend, not only on UC."""
    from dbkmlflow.config import ManagerConfig

    assert ManagerConfig.resolve().uc_validation == "always"


def test_default_rejects_a_flat_name_on_a_local_backend():
    """A name production would reject must be rejected locally too."""
    with pytest.raises(ConfigurationError, match="three-level"):
        validate_model_name("my_model", registry_uri="sqlite:///local.db")


def test_manager_default_rejects_registering_a_flat_name(manager, sklearn_model):
    """The standard reaches the public API, not just the validator."""
    model, features = sklearn_model
    manager.start_run(experiment_name="policy")
    with pytest.raises(ConfigurationError, match="three-level"):
        manager.log_model(
            model,
            artifact_path="model",
            flavor="sklearn",
            registered_model_name="flat_name",
            input_example=features.head(1),
        )
    manager.end_run()


def test_auto_remains_available_as_an_opt_out():
    """Projects that have not adopted the standard can still relax it."""
    validate_model_name("my_model", registry_uri="sqlite:///local.db", mode="auto")
