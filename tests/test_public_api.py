"""What the package exports, and singleton reconfiguration."""
import subprocess
import sys

import pytest

import dbkmlflow
from dbkmlflow import MLflowManager, get_mlflow_manager, reset_manager


@pytest.fixture(autouse=True)
def _clean_singleton():
    reset_manager()
    yield
    reset_manager()


def test_singleton_returns_the_same_instance(tracking_uri):
    first = get_mlflow_manager(tracking_uri=tracking_uri)
    assert isinstance(first, MLflowManager)
    assert get_mlflow_manager() is first


def test_reset_allows_reconfiguration(tmp_path):
    first = get_mlflow_manager(tracking_uri=f"sqlite:///{tmp_path / 'a.db'}")
    reset_manager()
    second = get_mlflow_manager(tracking_uri=f"sqlite:///{tmp_path / 'b.db'}")
    assert first is not second
    assert second.client.tracking_uri.endswith("b.db")


def test_reset_manager_ends_the_outgoing_active_run(tracking_uri):
    """reset_manager() must not just drop its reference: MLflow's active run
    is process-global state (see _base.py), so an abandoned run would still
    be active for whatever manager comes next, colliding on start_run().
    """
    import mlflow

    first = get_mlflow_manager(tracking_uri=tracking_uri)
    first.start_run(experiment_name="reset-active-run-test")
    assert mlflow.active_run() is not None

    reset_manager()

    assert mlflow.active_run() is None

    second = get_mlflow_manager(tracking_uri=tracking_uri)
    assert second is not first
    second.start_run(experiment_name="reset-active-run-test")  # must not collide
    assert mlflow.active_run() is not None


def test_public_exports_are_complete():
    expected = {
        "MLflowManager", "ManagerConfig", "ComparisonResult",
        "get_mlflow_manager", "reset_manager",
        "DbkmlflowError", "ConfigurationError", "RunError",
        "ModelNotFoundError", "ArtifactError", "RegistryError",
    }
    assert expected <= set(dbkmlflow.__all__)


def test_every_export_actually_resolves():
    """Every name in __all__ must resolve, AND be the right kind of object.

    getattr(dbkmlflow, name) with no default already fails loudly
    (AttributeError) if the name is missing, so a plain "does it resolve"
    check adds nothing beyond what iterating __all__ already gives for
    free. What it does not catch is a present-but-wrong export -- e.g.
    MLflowManager accidentally shadowed by a submodule, or __version__
    silently becoming a non-string. This classifies each export and checks
    it is the kind of object its name promises.
    """
    exception_names = {
        "DbkmlflowError", "ConfigurationError", "RunError",
        "ModelNotFoundError", "ArtifactError", "RegistryError",
    }
    callable_names = {"get_mlflow_manager", "reset_manager"}
    class_names = {"MLflowManager", "ManagerConfig", "ComparisonResult"}

    classified = exception_names | callable_names | class_names | {"__version__"}
    assert classified == set(dbkmlflow.__all__), (
        "This test's categories are out of sync with dbkmlflow.__all__; "
        "add newly exported names to a category above."
    )

    for name in dbkmlflow.__all__:
        obj = getattr(dbkmlflow, name)
        if name == "__version__":
            assert isinstance(obj, str) and obj
        elif name in exception_names:
            assert isinstance(obj, type) and issubclass(obj, Exception)
        elif name in callable_names:
            assert callable(obj)
        elif name in class_names:
            assert isinstance(obj, type)


def test_removed_symbols_are_not_exported():
    """get_mandatory_tags (and _DEFAULT_MANDATORY_TAGS) were replaced by
    ManagerConfig.required_tags during the remediation and dropped.

    Checking only "not in __all__" is vacuous: get_mandatory_tags was never
    in __all__ even before this task (there was no __all__ prior to Task
    13), so that assertion would pass whether or not the symbol was ever
    removed from the package. __all__ also only governs
    `from dbkmlflow import *`; a symbol left importable but merely excluded
    from __all__ would still be reachable as dbkmlflow.get_mandatory_tags.
    The hasattr check below is what actually guards against that symbol
    coming back, exported or not.
    """
    assert not hasattr(dbkmlflow, "get_mandatory_tags")
    assert "get_mandatory_tags" not in dbkmlflow.__all__


def test_import_emits_no_deprecation_warnings():
    """A first-time import of dbkmlflow must not raise/emit a
    DeprecationWarning.

    This cannot be tested with importlib.reload() + recwarn, for two
    independent reasons:

    1. `from .main import ...` (and the other `from .x import y` lines in
       __init__.py) resolve through sys.modules once client.py, main.py,
       config.py etc. have already been imported during test collection.
       importlib.reload(dbkmlflow) only re-executes __init__.py itself;
       the submodules never re-run, so any warning they would emit on
       import already fired before recwarn started listening.
    2. pyproject.toml sets
       `filterwarnings = ["error::DeprecationWarning:dbkmlflow"]`, which
       turns any matching warning into an exception before recwarn could
       ever record it as a plain warning.

    A subprocess sidesteps both: it is a genuinely fresh interpreter (no
    sys.modules cache), and passing -W directly on the command line
    controls that process's warning filters independent of pytest's.
    """
    result = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", "import dbkmlflow"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"Fresh import of dbkmlflow raised a DeprecationWarning "
        f"(or otherwise failed):\n{result.stderr}"
    )
