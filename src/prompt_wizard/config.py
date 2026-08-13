"""Configuration loading with 3-layer merging (base → run overrides → snapshot).

Typical usage::

    base = load_config("config.yaml")
    snapshot = apply_overrides(base, RunOverrides(target_score=90))
"""

from __future__ import annotations

import os
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Env-var resolution helper
# ---------------------------------------------------------------------------

_ENV_VAR_RE = re.compile(r"^\$\{?(\w+)\}?$")


def _resolve_env(value: str | None) -> str | None:
    """Resolve ``${VAR}`` or ``$VAR`` from environment variables.

    If *value* matches ``${VAR}`` or ``$VAR``, the named environment
    variable is looked up.  If the var is not set, an empty string is
    returned (matching shell convention).  Non-matching values are
    returned unchanged.

    Args:
        value: Raw string to resolve.

    Returns:
        Resolved value, or ``None`` if *value* was ``None``.
    """
    if value is None:
        return None
    m = _ENV_VAR_RE.match(value)
    if m:
        return os.environ.get(m.group(1), "")
    return value


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ModelProfile:
    """LLM model profile — model name, base URL, and API key.

    All fields are optional; when ``None``, the ``LLMRegistry``
    falls back to environment variables and sensible defaults.

    Attributes:
        model: Model name (e.g. ``"gpt-4o"``).  Defaults to ``"gpt-4o"``.
        base_url: API base URL (e.g. ``"https://api.openai.com/v1"``).
            Defaults to ``OPENAI_BASE_URL`` env var.
        api_key: API key.  Supports ``${VAR}`` / ``$VAR`` syntax for
            referencing environment variables.  Defaults to
            ``OPENAI_API_KEY`` env var.
    """

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None


@dataclass
class ProviderConfig:
    """Provider (LLM API) settings.

    Attributes:
        max_retries: Maximum number of retries per LLM API call.
    """

    max_retries: int = 3


@dataclass
class ReviewerConfig:
    """Reviewer (scoring) settings.

    Attributes:
        samples: Number of scoring samples collected per iteration.
        temperature: Temperature for reviewer LLM calls.
        max_retries_per_sample: Max retries per individual scoring sample.
        model: Optional model profile for the reviewer role.
    """

    samples: int = 3
    temperature: float = 0.0
    max_retries_per_sample: int = 2
    model: ModelProfile | None = None


@dataclass
class ImplementerConfig:
    """Implementer (prompt generation) settings.

    Attributes:
        max_retries: Maximum number of retries for prompt generation calls.
        model: Optional model profile for the implementer role.
    """

    max_retries: int = 1
    model: ModelProfile | None = None


@dataclass
class TargetConfig:
    """Target (prompt execution) settings.

    Attributes:
        model: Optional model profile for the target role.
    """

    model: ModelProfile | None = None


@dataclass
class RunDefaults:
    """Default parameters for a prompt-wizard run.

    Attributes:
        target_score: Score (0–100) that stops iteration when reached.
        max_iterations: Maximum number of iterations per run.
        max_failed_iterations: Max failed iterations before aborting.
            Defaults to *max_iterations* if not explicitly set.
        tie_break: Tie-breaking strategy — ``"oldest"`` picks the earliest
            iteration when scores are equal.
    """

    target_score: int = 85
    max_iterations: int = 5
    max_failed_iterations: int | None = None
    tie_break: str = "oldest"

    def __post_init__(self) -> None:
        if self.max_failed_iterations is None:
            self.max_failed_iterations = self.max_iterations


@dataclass
class AppConfig:
    """Top-level application configuration.

    Attributes:
        provider: Provider (LLM API) settings.
        reviewer: Reviewer (scoring) settings.
        implementer: Implementer (prompt generation) settings.
        run_defaults: Default run parameters.
        target: Target (prompt execution) model settings.
    """

    provider: ProviderConfig
    reviewer: ReviewerConfig
    implementer: ImplementerConfig
    run_defaults: RunDefaults
    target: TargetConfig | None = None


# ---------------------------------------------------------------------------
# RunOverrides — per-run overrides
# ---------------------------------------------------------------------------


@dataclass
class RunOverrides:
    """Per-run overrides applied on top of the base configuration.

    Attributes:
        target_score: Override the run's target score (``None`` = keep base).
        max_iterations: Override the run's max iterations (``None`` = keep base).
    """

    target_score: int | None = None
    max_iterations: int | None = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> AppConfig:
    """Load configuration from a YAML file.

    Reads the YAML file at *path* and returns an ``AppConfig`` instance.
    Any missing section or field falls back to the dataclass defaults.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Populated ``AppConfig`` instance.

    Raises:
        FileNotFoundError: If *path* does not exist.
        yaml.YAMLError: If the file contains malformed YAML.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open() as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    return _parse_config(raw)


def apply_overrides(config: AppConfig, overrides: RunOverrides) -> AppConfig:
    """Apply per-run overrides to a base config and return a **new** snapshot.

    The returned object is a deep copy — mutating it never affects the
    original *config* or any other snapshot created from the same base.

    When *overrides.max_iterations* is provided, *max_failed_iterations* is
    also reclamped to the same value (preserving the invariant that
    ``max_failed_iterations == max_iterations`` by default).

    Args:
        config: Base ``AppConfig`` (from ``load_config``).
        overrides: Per-run overrides to merge.

    Returns:
        A new ``AppConfig`` with overrides applied.
    """
    snapshot = deepcopy(config)

    if overrides.target_score is not None:
        snapshot.run_defaults.target_score = overrides.target_score
    if overrides.max_iterations is not None:
        snapshot.run_defaults.max_iterations = overrides.max_iterations
        snapshot.run_defaults.max_failed_iterations = overrides.max_iterations

    return snapshot


# ---------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------

def _parse_config(raw: dict[str, Any]) -> AppConfig:
    """Parse a raw YAML dict into an ``AppConfig`` dataclass tree."""
    provider_raw = raw.get("provider", {})
    reviewer_raw = raw.get("reviewer", {})
    implementer_raw = raw.get("implementer", {})
    target_raw = raw.get("target")
    run_raw = raw.get("run", {})

    provider = ProviderConfig(
        max_retries=provider_raw.get("max_retries", 3),
    )

    reviewer_model_raw = reviewer_raw.get("model")
    reviewer = ReviewerConfig(
        samples=reviewer_raw.get("samples", 3),
        temperature=reviewer_raw.get("temperature", 0.0),
        max_retries_per_sample=reviewer_raw.get("max_retries_per_sample", 2),
        model=_parse_model_profile(reviewer_model_raw) if reviewer_model_raw else None,
    )

    implementer_model_raw = implementer_raw.get("model")
    implementer = ImplementerConfig(
        max_retries=implementer_raw.get("max_retries", 1),
        model=_parse_model_profile(implementer_model_raw) if implementer_model_raw else None,
    )

    target: TargetConfig | None = None
    if isinstance(target_raw, dict):
        target_model_raw = target_raw.get("model")
        target = TargetConfig(
            model=_parse_model_profile(target_model_raw) if target_model_raw else None,
        )

    run_defaults = RunDefaults(
        target_score=run_raw.get("target_score", 85),
        max_iterations=run_raw.get("max_iterations", 5),
        max_failed_iterations=run_raw.get("max_failed_iterations"),
        tie_break=raw.get("tie_break", "oldest"),
    )

    return AppConfig(
        provider=provider,
        reviewer=reviewer,
        implementer=implementer,
        run_defaults=run_defaults,
        target=target,
    )


def _parse_model_profile(raw: dict[str, Any]) -> ModelProfile:
    """Parse a YAML model section into a ``ModelProfile``.

    Environment variables in ``api_key`` (``${VAR}`` / ``$VAR``) are
    resolved during parsing.
    """
    return ModelProfile(
        model=raw.get("model"),
        base_url=raw.get("base_url"),
        api_key=_resolve_env(raw.get("api_key")),
    )