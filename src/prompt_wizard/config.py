"""Configuration loading with 3-layer merging (base → run overrides → snapshot).

Typical usage::

    base = load_config("config.yaml")
    snapshot = apply_overrides(base, RunOverrides(target_score=90))
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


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
    """

    samples: int = 3
    temperature: float = 0.0
    max_retries_per_sample: int = 2


@dataclass
class ImplementerConfig:
    """Implementer (prompt generation) settings.

    Attributes:
        max_retries: Maximum number of retries for prompt generation calls.
    """

    max_retries: int = 1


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
    """

    provider: ProviderConfig
    reviewer: ReviewerConfig
    implementer: ImplementerConfig
    run_defaults: RunDefaults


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
    run_raw = raw.get("run", {})

    provider = ProviderConfig(
        max_retries=provider_raw.get("max_retries", 3),
    )

    reviewer = ReviewerConfig(
        samples=reviewer_raw.get("samples", 3),
        temperature=reviewer_raw.get("temperature", 0.0),
        max_retries_per_sample=reviewer_raw.get("max_retries_per_sample", 2),
    )

    implementer = ImplementerConfig(
        max_retries=implementer_raw.get("max_retries", 1),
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
    )