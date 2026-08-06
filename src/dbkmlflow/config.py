"""Immutable configuration for MLflowManager."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, get_args

from .exceptions import ConfigurationError

UCValidation = Literal["auto", "always", "never"]

ENV_TRACKING_URI = "MLFLOW_TRACKING_URI"
ENV_REGISTRY_URI = "MLFLOW_REGISTRY_URI"
ENV_REQUIRED_TAGS = "DBKMLFLOW_REQUIRED_TAGS"
ENV_DEFAULT_ALIAS = "DBKMLFLOW_DEFAULT_ALIAS"


def _parse_tags(raw: str | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(tag.strip() for tag in raw.split(",") if tag.strip())


# Single source of truth for the naming policy. The dataclass field default
# and resolve()'s fallback must never drift apart: they did once, and the
# dataclass default silently had no effect because resolve() hardcoded its own.
_DEFAULT_UC_VALIDATION: UCValidation = "always"


@dataclass(frozen=True)
class ManagerConfig:
    """
    Resolved settings for one MLflowManager instance.

    required_tags is empty by default on purpose: a public library must not
    reject a user's first call over tag names that mean nothing to them.
    Governance is opt-in.

    uc_validation defaults to "always": every registered model must use the
    three-level `catalog.schema.model` form, on every backend. This is a
    naming standard, not a Unity Catalog technicality, so it is enforced
    identically in local development and in production — a name that is
    rejected on Databricks must be rejected on SQLite too, or local runs
    stop predicting what production will accept. Use "auto" to relax it to
    Unity Catalog registries only, or "never" to disable the structural
    check entirely.
    """

    tracking_uri: str | None = None
    registry_uri: str | None = None
    required_tags: frozenset[str] = frozenset()
    default_alias: str | None = None
    uc_validation: UCValidation = _DEFAULT_UC_VALIDATION

    def __post_init__(self) -> None:
        """Validate invariants that must hold for every path into this type."""
        if self.uc_validation not in get_args(UCValidation):
            raise ConfigurationError(
                f"Invalid uc_validation {self.uc_validation!r}. "
                f"Expected one of {get_args(UCValidation)}."
            )

    @classmethod
    def resolve(
        cls,
        *,
        tracking_uri: str | None = None,
        registry_uri: str | None = None,
        required_tags: frozenset[str] | set[str] | None = None,
        default_alias: str | None = None,
        uc_validation: UCValidation | None = None,
    ) -> ManagerConfig:
        """Build a config with precedence: explicit argument > env var > default.

        A falsy-but-explicit value (empty string, empty frozenset) still counts
        as "explicit" and must win over the environment: only an omitted
        (``None``) argument falls through to the environment variable.
        """
        tags = (
            frozenset(required_tags)
            if required_tags is not None
            else _parse_tags(os.getenv(ENV_REQUIRED_TAGS))
        )

        return cls(
            tracking_uri=(
                tracking_uri if tracking_uri is not None else os.getenv(ENV_TRACKING_URI)
            ),
            registry_uri=(
                registry_uri if registry_uri is not None else os.getenv(ENV_REGISTRY_URI)
            ),
            required_tags=tags,
            default_alias=(
                default_alias if default_alias is not None else os.getenv(ENV_DEFAULT_ALIAS)
            ),
            uc_validation=(
                uc_validation if uc_validation is not None else _DEFAULT_UC_VALIDATION
            ),
        )
