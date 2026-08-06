"""Model-name validation, conditional on the registry backend in use."""
from __future__ import annotations

from .config import UCValidation
from .exceptions import ConfigurationError

_UC_SCHEME = "databricks-uc"


def is_unity_catalog(registry_uri: str | None) -> bool:
    """True when the registry URI targets Databricks Unity Catalog."""
    return registry_uri is not None and registry_uri.startswith(_UC_SCHEME)


def validate_model_name(
    name: str,
    *,
    registry_uri: str | None = None,
    mode: UCValidation = "always",
) -> None:
    """
    Validate a registered model name against the configured policy.

    The three-level `catalog.schema.model` form is enforced by default on
    every backend ("always"), because it is a naming standard rather than a
    Unity Catalog technicality: if a local run accepts a name that Databricks
    will reject, local runs stop predicting what production does.

    "auto" relaxes the check to Unity Catalog registries only, and "never"
    disables the structural check. Both remain available for projects that
    do not adopt the standard.

    Raises ConfigurationError when the name is unusable.
    """
    if not name or not name.strip():
        raise ConfigurationError("Model name must be a non-empty string.")

    if mode == "never":
        return
    if mode == "auto" and not is_unity_catalog(registry_uri):
        return

    segments = name.split(".")
    if len(segments) != 3 or not all(segment.strip() for segment in segments):
        raise ConfigurationError(
            f"Model name {name!r} must use the three-level Unity Catalog form "
            f"'catalog.schema.model'."
        )
