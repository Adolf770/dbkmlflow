"""The flavor map must apply when writing, not only when reading."""
import pytest

from dbkmlflow.exceptions import ConfigurationError
from dbkmlflow.flavor_utils import SUPPORTED_FLAVORS, resolve_flavor


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("sklearn", "sklearn"),
        ("RandomForest", "sklearn"),
        ("GradientBoosting", "sklearn"),
        ("XGBoost", "xgboost"),
        ("LightGBM", "lightgbm"),
        ("Keras", "tensorflow"),
        ("sensor_virtual", "pyfunc"),
    ],
)
def test_known_model_types_map_to_their_flavor(value, expected):
    assert resolve_flavor(value) == expected


def test_writing_accepts_a_mapped_alias():
    """B3: upload_model_train rejected 'RandomForest', a value the map knows."""
    assert resolve_flavor("RandomForest", for_writing=True) == "sklearn"


def test_reading_falls_back_to_pyfunc_for_unknown_types():
    assert resolve_flavor("something_new") == "pyfunc"


def test_reading_falls_back_to_pyfunc_for_none():
    assert resolve_flavor(None) == "pyfunc"


def test_pyfunc_prefixed_types_resolve_to_pyfunc():
    assert resolve_flavor("pyfunc_custom_rules") == "pyfunc"


def test_writing_rejects_unknown_types_instead_of_guessing():
    """Silently writing an unknown model as pyfunc would corrupt the artifact."""
    with pytest.raises(ConfigurationError, match="something_new"):
        resolve_flavor("something_new", for_writing=True)


def test_supported_flavors_are_exposed():
    expected = {"sklearn", "xgboost", "lightgbm", "pytorch", "tensorflow", "pyfunc"}
    assert expected <= SUPPORTED_FLAVORS


class MockSklearnModel:
    __module__ = "sklearn.ensemble.forest"

class MockXGBoostModel:
    __module__ = "xgboost.core"

class MockUnknownModel:
    __module__ = "some.weird.module"


def test_infer_flavor_sklearn():
    from dbkmlflow.flavor_utils import infer_flavor
    assert infer_flavor(MockSklearnModel()) == "sklearn"

def test_infer_flavor_xgboost():
    from dbkmlflow.flavor_utils import infer_flavor
    assert infer_flavor(MockXGBoostModel()) == "xgboost"

def test_infer_flavor_unknown():
    from dbkmlflow.flavor_utils import infer_flavor
    with pytest.raises(ConfigurationError, match="Cannot automatically infer MLflow flavor"):
        infer_flavor(MockUnknownModel())
