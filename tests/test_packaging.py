"""Packaging metadata must match what the code actually requires."""
import importlib.metadata as md
from pathlib import Path

import dbkmlflow


def test_py_typed_marker_is_shipped():
    marker = Path(dbkmlflow.__file__).parent / "py.typed"
    assert marker.is_file(), "py.typed missing: consumers cannot see the type hints"


def test_requires_python_matches_pep604_syntax_used_in_source():
    # flavor_utils.py uses `str | None`, which needs Python >= 3.10 at runtime.
    assert md.metadata("dbkmlflow")["Requires-Python"] == ">=3.10"


def test_mlflow_dependency_is_pinned_to_v3():
    requires = md.requires("dbkmlflow") or []
    mlflow_req = next(r for r in requires if r.startswith("mlflow"))
    assert ">=3.1" in mlflow_req and "<4" in mlflow_req


def test_no_python_39_or_lower_in_classifiers():
    classifiers = md.metadata("dbkmlflow").get_all("Classifier") or []
    stale = [c for c in classifiers if c.endswith((":: 3.8", ":: 3.9"))]
    assert not stale, f"classifiers advertise unsupported Python versions: {stale}"


def test_version_is_bumped():
    assert dbkmlflow.__version__ == "0.3.0"
