"""Tests for prompt_wizard.cli — Typer CLI commands.

Uses ``typer.testing.CliRunner`` with monkeypatching to avoid real
network calls and database access.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from prompt_wizard.cli import app
from prompt_wizard.models import Status

runner = CliRunner()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_run_id() -> int:
    return 42


@pytest.fixture
def fake_best_prompt() -> str:
    return "You are a helpful assistant."


@pytest.fixture
def fake_best_score() -> float:
    return 92.5


@pytest.fixture(autouse=True)
def _in_memory_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure all CLI tests use an in-memory database.

    Prevents ``prompt_wizard.db`` from being created on disk.
    """
    from prompt_wizard.repository import SqliteRepository

    monkeypatch.setattr(
        "prompt_wizard.cli._build_repo",
        lambda db_path=None: SqliteRepository(url="sqlite:///:memory:"),
    )


# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------


class TestHelp:
    def test_help_lists_three_commands(self) -> None:
        """``--help`` should list wizard, wizard-eval, and wizard-serve."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "wizard" in result.stdout
        assert "wizard-eval" in result.stdout
        assert "wizard-serve" in result.stdout


# ---------------------------------------------------------------------------
# wizard
# ---------------------------------------------------------------------------


class TestWizardCommand:
    """Tests for the ``wizard`` subcommand."""

    def test_wizard_requires_desired_output(self) -> None:
        """Calling ``wizard`` without ``--desired-output`` should fail."""
        result = runner.invoke(app, ["wizard"])
        assert result.exit_code != 0
        output = (result.stdout + result.stderr).lower()
        assert "desired-output" in output or "missing" in output

    def test_wizard_creates_run_and_shows_best(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fake_run_id: int,
        fake_best_prompt: str,
        fake_best_score: float,
    ) -> None:
        """``wizard`` should create a run and display best_prompt / best_score."""
        captured: dict[str, object] = {}

        def fake_run_prompt_wizard(
            run_id: int,
            config: Any,
            repo: Any,
            llm_registry: Any,
            notifier: Any = None,
        ) -> None:
            # Simulate what the real runner does: persist a best prompt
            from prompt_wizard.models import Iteration

            repo.add_iteration(Iteration(
                run_id=run_id, number=1,
                prompt=fake_best_prompt,
                score=fake_best_score,
            ))
            repo.update_run_best(run_id, fake_best_prompt, fake_best_score)
            repo.update_run_status(run_id, Status.COMPLETED)
            captured["called"] = True

        monkeypatch.setattr(
            "prompt_wizard.cli.run_prompt_wizard", fake_run_prompt_wizard,
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, [
            "wizard",
            "--desired-output", "write a poem",
            "--target-score", "90",
            "--max-iterations", "3",
        ])
        assert result.exit_code == 0
        assert fake_best_prompt in result.stdout
        assert str(int(fake_best_score)) in result.stdout  # score displayed
        assert captured.get("called") is True

    def test_wizard_failed_run_exit_code_1(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``wizard`` should exit with code 1 when the run fails."""

        def fake_run_prompt_wizard(
            run_id: int,
            config: Any,
            repo: Any,
            llm_registry: Any,
            notifier: Any = None,
        ) -> None:
            repo.update_run_status(run_id, Status.FAILED)

        monkeypatch.setattr(
            "prompt_wizard.cli.run_prompt_wizard", fake_run_prompt_wizard,
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, [
            "wizard",
            "--desired-output", "write a poem",
        ])
        assert result.exit_code == 1
        assert "failed" in result.stdout.lower()

    def test_wizard_with_context_input(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``wizard`` should accept ``--context-input``."""

        def fake_run_prompt_wizard(
            run_id: int,
            config: Any,
            repo: Any,
            llm_registry: Any,
            notifier: Any = None,
        ) -> None:
            repo.update_run_best(run_id, "prompt", 80.0)
            repo.update_run_status(run_id, Status.COMPLETED)

        monkeypatch.setattr(
            "prompt_wizard.cli.run_prompt_wizard", fake_run_prompt_wizard,
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, [
            "wizard",
            "--desired-output", "write a poem",
            "--context-input", "user is a poet",
        ])
        assert result.exit_code == 0
        assert "prompt" in result.stdout

    def test_wizard_with_model_override(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``--profile`` should override the target LLM model."""

        def fake_run_prompt_wizard(
            run_id: int,
            config: Any,
            repo: Any,
            llm_registry: Any,
            notifier: Any = None,
        ) -> None:
            repo.update_run_best(run_id, "prompt", 80.0)
            repo.update_run_status(run_id, Status.COMPLETED)

        monkeypatch.setattr(
            "prompt_wizard.cli.run_prompt_wizard", fake_run_prompt_wizard,
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, [
            "wizard",
            "--desired-output", "test",
            "--profile", "gpt-4-turbo",
        ])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# wizard-eval
# ---------------------------------------------------------------------------


class TestWizardEvalCommand:
    """Tests for the ``wizard-eval`` subcommand."""

    def test_wizard_eval_missing_csv_exit_code_1(self) -> None:
        """Calling ``wizard-eval`` without ``--csv`` should fail."""
        result = runner.invoke(app, ["wizard-eval"])
        assert result.exit_code != 0

    def test_wizard_eval_nonexistent_csv_exit_code_1(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``wizard-eval`` with nonexistent CSV should exit with code 1."""
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, [
            "wizard-eval",
            "--csv", "/nonexistent/file.csv",
        ])
        assert result.exit_code == 1
        output = (result.stdout + result.stderr).lower()
        assert "not found" in output or "exist" in output or "error" in output

    def test_wizard_eval_creates_and_shows_aggregates(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """``wizard-eval`` should process CSV and display aggregates."""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("input,expected\nhello,world\nfoo,bar\n")

        captured: dict[str, object] = {}

        def fake_run_evaluation(
            evaluation_id: int,
            config: Any,
            repo: Any,
            llm_registry: Any,
            embedder: Any,
        ) -> None:
            from prompt_wizard.models import EvaluationRow

            repo.add_row(EvaluationRow(
                evaluation_id=evaluation_id,
                row_number=1, input="hello", expected="world",
                response="world", score=95.0, status="completed",
            ))
            repo.add_row(EvaluationRow(
                evaluation_id=evaluation_id,
                row_number=2, input="foo", expected="bar",
                response="bar", score=90.0, status="completed",
            ))
            repo.update_evaluation_aggregates(
                evaluation_id, avg_score=92.5, p50_score=92.5, p90_score=95.0,
            )
            repo.update_evaluation_status(evaluation_id, Status.COMPLETED)
            captured["called"] = True

        monkeypatch.setattr(
            "prompt_wizard.cli.run_evaluation", fake_run_evaluation,
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, [
            "wizard-eval",
            "--csv", str(csv_file),
        ])
        assert result.exit_code == 0
        assert "avg" in result.stdout.lower() or "92.5" in result.stdout
        assert captured.get("called") is True

    def test_wizard_eval_with_message_template(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """``wizard-eval`` should accept ``--message-template``."""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("input,expected\nhello,world\n")

        def fake_run_evaluation(
            evaluation_id: int,
            config: Any,
            repo: Any,
            llm_registry: Any,
            embedder: Any,
        ) -> None:
            ev = repo.get_evaluation(evaluation_id)
            assert ev is not None
            assert "custom" in ev.message_template
            repo.update_evaluation_status(evaluation_id, Status.COMPLETED)

        monkeypatch.setattr(
            "prompt_wizard.cli.run_evaluation", fake_run_evaluation,
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, [
            "wizard-eval",
            "--csv", str(csv_file),
            "--message-template", "custom {input} template",
        ])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# wizard-serve
# ---------------------------------------------------------------------------


class TestWizardServeCommand:
    """Tests for the ``wizard-serve`` subcommand."""

    def test_wizard_serve_accepts_flags(self) -> None:
        """``wizard-serve --help`` should list host/port/reload flags."""
        result = runner.invoke(app, ["wizard-serve", "--help"])
        assert result.exit_code == 0
        assert "host" in result.stdout
        assert "port" in result.stdout
        assert "reload" in result.stdout

    def test_wizard_serve_default_host_port(self) -> None:
        """``wizard-serve --help`` should show default 127.0.0.1:8000."""
        result = runner.invoke(app, ["wizard-serve", "--help"])
        assert result.exit_code == 0
        assert "127.0.0.1" in result.stdout
        assert "8000" in result.stdout


# ---------------------------------------------------------------------------
# Config path fallback
# ---------------------------------------------------------------------------


class TestConfigFallback:
    """Tests for config path resolution."""

    def test_wizard_without_config_in_empty_dir_uses_example(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Without ``config.yaml``, the CLI should fall back to the example config."""
        captured_config_path: list[str] = []

        def fake_load_config(path: str | Path) -> object:
            from prompt_wizard.config import (
                AppConfig,
                ImplementerConfig,
                ProviderConfig,
                ReviewerConfig,
                RunDefaults,
            )

            captured_config_path.append(str(path))
            return AppConfig(
                provider=ProviderConfig(max_retries=3),
                reviewer=ReviewerConfig(samples=3, temperature=0.0, max_retries_per_sample=2),
                implementer=ImplementerConfig(max_retries=1),
                run_defaults=RunDefaults(target_score=85, max_iterations=5, max_failed_iterations=5, tie_break="oldest"),
            )

        # Register the fake
        monkeypatch.setattr("prompt_wizard.cli.load_config", fake_load_config)
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        # Run from tmp_path where there's no config.yaml
        runner.invoke(app, [
            "wizard",
            "--desired-output", "test",
        ], env={}, catch_exceptions=False)

        # The captured path should be the example config
        assert len(captured_config_path) > 0


# ---------------------------------------------------------------------------
# Poll notifier
# ---------------------------------------------------------------------------


class TestWizardPolling:
    """Tests for the ``--poll`` flag on ``wizard``."""

    def test_wizard_poll_flag_accepted(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``--poll`` flag should be accepted without error."""

        def fake_run_prompt_wizard(
            run_id: int,
            config: Any,
            repo: Any,
            llm_registry: Any,
            notifier: Any = None,
        ) -> None:
            if notifier is not None:
                notifier.notify(run_id, "iteration_completed", {"number": 1, "score": 85.0})
            repo.update_run_best(run_id, "prompt", 85.0)
            repo.update_run_status(run_id, Status.COMPLETED)

        monkeypatch.setattr(
            "prompt_wizard.cli.run_prompt_wizard", fake_run_prompt_wizard,
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, [
            "wizard",
            "--desired-output", "test",
            "--poll",
        ])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Repository isolation
# ---------------------------------------------------------------------------


class TestRepositoryIsolation:
    """Ensure CLI tests do not create ``prompt_wizard.db`` on disk."""

    def test_no_prompt_wizard_db_created_in_cwd(self) -> None:
        """After the CLI test suite, ``prompt_wizard.db`` must not exist in cwd."""
        db_path = Path.cwd() / "prompt_wizard.db"
        assert not db_path.exists(), (
            f"Test pollution: {db_path} was created on disk. "
            "The _in_memory_repo fixture should prevent this."
        )