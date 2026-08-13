"""Tests for prompt_wizard.config module."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from prompt_wizard.config import (
    ImplementerConfig,
    ModelProfile,
    ProviderConfig,
    ReviewerConfig,
    RunDefaults,
    RunOverrides,
    TargetConfig,
    apply_overrides,
    load_config,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    """Write a YAML dict to *path* and return it."""
    with path.open("w") as f:
        yaml.dump(data, f)
    return path


# ---------------------------------------------------------------------------
# load_config — valid file
# ---------------------------------------------------------------------------

class TestLoadConfig:
    """Tests for ``load_config()``."""

    def test_load_full_config(self, tmp_path: Path) -> None:
        """Load a complete valid YAML config and verify all fields."""
        cfg_file = _write_yaml(tmp_path / "config.yaml", {
            "provider": {
                "max_retries": 5,
            },
            "reviewer": {
                "samples": 7,
                "temperature": 0.5,
                "max_retries_per_sample": 3,
            },
            "implementer": {
                "max_retries": 2,
            },
            "run": {
                "target_score": 90,
                "max_iterations": 10,
                "max_failed_iterations": 5,
            },
            "tie_break": "newest",
        })
        config = load_config(cfg_file)

        assert config.provider.max_retries == 5

        assert config.reviewer.samples == 7
        assert config.reviewer.temperature == 0.5
        assert config.reviewer.max_retries_per_sample == 3

        assert config.implementer.max_retries == 2

        assert config.run_defaults.target_score == 90
        assert config.run_defaults.max_iterations == 10
        assert config.run_defaults.max_failed_iterations == 5
        assert config.run_defaults.tie_break == "newest"

    def test_defaults_when_fields_absent(self, tmp_path: Path) -> None:
        """Fields omitted from YAML fall back to sensible defaults."""
        cfg_file = _write_yaml(tmp_path / "minimal.yaml", {})
        config = load_config(cfg_file)

        # Provider defaults
        assert config.provider.max_retries == 3

        # Reviewer defaults
        assert config.reviewer.samples == 3
        assert config.reviewer.temperature == 0.0
        assert config.reviewer.max_retries_per_sample == 2

        # Implementer defaults
        assert config.implementer.max_retries == 1

        # Run defaults
        assert config.run_defaults.target_score == 85
        assert config.run_defaults.max_iterations == 5
        assert config.run_defaults.tie_break == "oldest"

    def test_max_failed_iterations_defaults_to_max_iterations(
        self, tmp_path: Path,
    ) -> None:
        """When max_failed_iterations is omitted, it equals max_iterations."""
        cfg_file = _write_yaml(tmp_path / "cfg.yaml", {
            "run": {"max_iterations": 8},
        })
        config = load_config(cfg_file)
        assert config.run_defaults.max_failed_iterations == 8

    def test_partial_section(self, tmp_path: Path) -> None:
        """Partial sections fill missing sub-fields with defaults."""
        cfg_file = _write_yaml(tmp_path / "partial.yaml", {
            "reviewer": {"samples": 5},
            "run": {"target_score": 70},
        })
        config = load_config(cfg_file)

        # Provided
        assert config.reviewer.samples == 5
        assert config.run_defaults.target_score == 70

        # Defaults for missing
        assert config.reviewer.temperature == 0.0
        assert config.reviewer.max_retries_per_sample == 2
        assert config.run_defaults.max_iterations == 5

    def test_canonical_spec_section_3(self, tmp_path: Path) -> None:
        """Load the exact YAML block from spec section 3 and verify all values."""
        # Exact YAML from the consolidated plan, section 3
        cfg_file = _write_yaml(tmp_path / "canonical.yaml", {
            "provider": {"max_retries": 3},
            "implementer": {"max_retries": 1},
            "reviewer": {
                "samples": 3,
                "temperature": 0.0,
                "max_retries_per_sample": 2,
            },
            "run": {
                "target_score": 85,
                "max_iterations": 5,
                "max_failed_iterations": 5,
            },
            "tie_break": "oldest",
        })
        config = load_config(cfg_file)

        assert config.provider.max_retries == 3
        assert config.implementer.max_retries == 1
        assert config.reviewer.samples == 3
        assert config.reviewer.temperature == 0.0
        assert config.reviewer.max_retries_per_sample == 2
        assert config.run_defaults.target_score == 85
        assert config.run_defaults.max_iterations == 5
        assert config.run_defaults.max_failed_iterations == 5
        assert config.run_defaults.tie_break == "oldest"


# ---------------------------------------------------------------------------
# load_config — errors
# ---------------------------------------------------------------------------

class TestLoadConfigErrors:
    """Error handling for ``load_config()``."""

    def test_file_not_found(self) -> None:
        """Non-existent path raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_invalid_yaml(self, tmp_path: Path) -> None:
        """Malformed YAML raises YAMLError."""
        bad_file = tmp_path / "bad.yaml"
        bad_file.write_text("{{ unbalanced: [ }")
        with pytest.raises(yaml.YAMLError):
            load_config(bad_file)


# ---------------------------------------------------------------------------
# apply_overrides — merge de 3 camadas
# ---------------------------------------------------------------------------

class TestApplyOverrides:
    """Tests for ``apply_overrides()`` — layer 2 (run overrides)."""

    def test_overrides_merge(self, tmp_path: Path) -> None:
        """Run overrides overwrite base config values."""
        cfg_file = _write_yaml(tmp_path / "base.yaml", {
            "run": {
                "target_score": 85,
                "max_iterations": 5,
                "max_failed_iterations": 5,
            },
            "tie_break": "oldest",
        })
        base = load_config(cfg_file)
        overrides = RunOverrides(target_score=95, max_iterations=3)
        snapshot = apply_overrides(base, overrides)

        assert snapshot.run_defaults.target_score == 95
        assert snapshot.run_defaults.max_iterations == 3

    def test_overrides_preserve_unset_fields(self, tmp_path: Path) -> None:
        """Fields not in overrides keep their base config values."""
        cfg_file = _write_yaml(tmp_path / "base.yaml", {
            "run": {
                "target_score": 85,
                "max_iterations": 5,
                "max_failed_iterations": 5,
            },
            "tie_break": "oldest",
        })
        base = load_config(cfg_file)
        overrides = RunOverrides(target_score=90)  # only target_score
        snapshot = apply_overrides(base, overrides)

        assert snapshot.run_defaults.target_score == 90
        assert snapshot.run_defaults.max_iterations == 5
        assert snapshot.run_defaults.max_failed_iterations == 5
        assert snapshot.run_defaults.tie_break == "oldest"

    def test_overrides_reclamps_max_failed_iterations(self, tmp_path: Path) -> None:
        """When max_iterations is overridden, max_failed_iterations follows."""
        cfg_file = _write_yaml(tmp_path / "base.yaml", {
            "run": {
                "target_score": 85,
                "max_iterations": 10,
                "max_failed_iterations": 10,
            },
            "tie_break": "oldest",
        })
        base = load_config(cfg_file)
        overrides = RunOverrides(max_iterations=3)
        snapshot = apply_overrides(base, overrides)

        # max_failed_iterations must be reclamped to match the new max_iterations
        assert snapshot.run_defaults.max_iterations == 3
        assert snapshot.run_defaults.max_failed_iterations == 3

    def test_snapshot_immutable_per_run(self, tmp_path: Path) -> None:
        """Snapshot is a deep copy; mutating it does not affect base."""
        cfg_file = _write_yaml(tmp_path / "base.yaml", {
            "run": {
                "target_score": 85,
                "max_iterations": 5,
            },
            "tie_break": "oldest",
        })
        base = load_config(cfg_file)

        # Create first snapshot
        snap1 = apply_overrides(base, RunOverrides(target_score=90))
        # Create second snapshot with different override
        snap2 = apply_overrides(base, RunOverrides(target_score=95))

        # snap1 should still have its original override — it wasn't mutated
        assert snap1.run_defaults.target_score == 90
        assert snap2.run_defaults.target_score == 95

        # Base must never change
        assert base.run_defaults.target_score == 85

    def test_snapshot_independent_from_other_snapshot(
        self, tmp_path: Path,
    ) -> None:
        """Two snapshots from the same base do not share state."""
        cfg_file = _write_yaml(tmp_path / "base.yaml", {
            "run": {
                "target_score": 80,
                "max_iterations": 4,
            },
            "tie_break": "oldest",
        })
        base = load_config(cfg_file)
        snap_a = apply_overrides(base, RunOverrides(target_score=88))
        snap_b = apply_overrides(base, RunOverrides(target_score=92))

        assert snap_a.run_defaults.target_score == 88
        assert snap_b.run_defaults.target_score == 92
        # Mutating one snapshot's inner object shouldn't touch the other
        snap_a.run_defaults.target_score = 50
        assert snap_b.run_defaults.target_score == 92


# ---------------------------------------------------------------------------
# RunOverrides — validation
# ---------------------------------------------------------------------------

class TestRunOverrides:
    """Tests for ``RunOverrides`` dataclass."""

    def test_defaults(self) -> None:
        """All fields default to None."""
        overrides = RunOverrides()
        assert overrides.target_score is None
        assert overrides.max_iterations is None


# ---------------------------------------------------------------------------
# load_config — model profiles per role
# ---------------------------------------------------------------------------

class TestLoadConfigModelProfiles:
    """Per-role ``model:`` sections in YAML."""

    def test_parses_implementer_model(self, tmp_path: Path) -> None:
        """``implementer.model.{model,base_url,api_key}`` is parsed."""
        cfg_file = _write_yaml(tmp_path / "cfg.yaml", {
            "implementer": {
                "max_retries": 2,
                "model": {
                    "model": "impl-model",
                    "base_url": "https://impl.example.com",
                    "api_key": "impl-key",
                },
            },
        })
        config = load_config(cfg_file)
        impl = config.implementer.model
        assert impl is not None
        assert isinstance(impl, ModelProfile)
        assert impl.model == "impl-model"
        assert impl.base_url == "https://impl.example.com"
        assert impl.api_key == "impl-key"

    def test_parses_reviewer_model(self, tmp_path: Path) -> None:
        """``reviewer.model.{model,base_url,api_key}`` is parsed."""
        cfg_file = _write_yaml(tmp_path / "cfg.yaml", {
            "reviewer": {
                "samples": 5,
                "model": {
                    "model": "rev-model",
                    "base_url": "https://rev.example.com",
                    "api_key": "rev-key",
                },
            },
        })
        config = load_config(cfg_file)
        rev = config.reviewer.model
        assert rev is not None
        assert rev.model == "rev-model"
        assert rev.base_url == "https://rev.example.com"
        assert rev.api_key == "rev-key"
        # Other reviewer fields still parsed
        assert config.reviewer.samples == 5

    def test_parses_target_model(self, tmp_path: Path) -> None:
        """``target.model.{model,base_url,api_key}`` is parsed."""
        cfg_file = _write_yaml(tmp_path / "cfg.yaml", {
            "target": {
                "model": {
                    "model": "tgt-model",
                    "base_url": "https://tgt.example.com",
                    "api_key": "tgt-key",
                },
            },
        })
        config = load_config(cfg_file)
        assert config.target is not None
        assert isinstance(config.target, TargetConfig)
        tgt = config.target.model
        assert tgt is not None
        assert tgt.model == "tgt-model"
        assert tgt.base_url == "https://tgt.example.com"
        assert tgt.api_key == "tgt-key"

    def test_model_none_when_section_absent(self, tmp_path: Path) -> None:
        """No ``model:`` sections → ``ModelProfile`` is ``None``."""
        cfg_file = _write_yaml(tmp_path / "cfg.yaml", {})
        config = load_config(cfg_file)

        assert config.implementer.model is None
        assert config.reviewer.model is None
        assert config.target is None

    def test_model_none_when_only_max_retries(self, tmp_path: Path) -> None:
        """A section without ``model:`` yields ``model is None``."""
        cfg_file = _write_yaml(tmp_path / "cfg.yaml", {
            "implementer": {"max_retries": 2},
            "reviewer": {"samples": 4},
        })
        config = load_config(cfg_file)
        assert config.implementer.model is None
        assert config.reviewer.model is None

    def test_partial_model_section(self, tmp_path: Path) -> None:
        """A partial ``model:`` section fills missing fields with ``None``."""
        cfg_file = _write_yaml(tmp_path / "cfg.yaml", {
            "target": {"model": {"model": "tgt-model"}},
        })
        config = load_config(cfg_file)
        assert config.target is not None
        assert config.target.model is not None
        assert config.target.model.model == "tgt-model"
        assert config.target.model.base_url is None
        assert config.target.model.api_key is None

    def test_api_key_env_var_resolved_during_parse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``api_key: ${VAR}`` is resolved to the env value at parse time."""
        monkeypatch.setenv("MY_ROUTER_KEY", "router-secret")
        cfg_file = _write_yaml(tmp_path / "cfg.yaml", {
            "target": {
                "model": {
                    "model": "tgt-model",
                    "base_url": "https://tgt.example.com",
                    "api_key": "${MY_ROUTER_KEY}",
                },
            },
        })
        config = load_config(cfg_file)
        assert config.target is not None
        assert config.target.model is not None
        assert config.target.model.api_key == "router-secret"


# ---------------------------------------------------------------------------
# Config example validity
# ---------------------------------------------------------------------------

class TestConfigExample:
    """The bundled ``config.example.yaml`` must be parseable."""

    def test_example_is_valid(self) -> None:
        """``config.example.yaml`` loads without errors and has expected keys."""
        example = Path(__file__).parents[1] / "src" / "prompt_wizard" / "config.example.yaml"
        config = load_config(example)

        assert isinstance(config.provider, ProviderConfig)
        assert isinstance(config.reviewer, ReviewerConfig)
        assert isinstance(config.implementer, ImplementerConfig)
        assert isinstance(config.run_defaults, RunDefaults)

        # Spot-check expected values from the example
        assert config.reviewer.samples == 3
        assert config.run_defaults.target_score == 85
        assert config.run_defaults.max_iterations == 5
        # tie_break in the example is top-level in YAML
        assert config.run_defaults.tie_break == "oldest"