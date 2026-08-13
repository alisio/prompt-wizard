"""Tests for prompt_wizard.engine.batch — CSV evaluation engine.

Tests use an in-memory repository and mock LLM/Embedder to verify
the evaluation cycle without network calls.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from prompt_wizard.config import (
    AppConfig,
    ImplementerConfig,
    ProviderConfig,
    ReviewerConfig,
    RunDefaults,
)
from prompt_wizard.embedder import DeterministicEmbedder, Embedder
from prompt_wizard.engine.batch import run_evaluation
from prompt_wizard.llm_client import Message
from prompt_wizard.models import Evaluation, Status
from prompt_wizard.repository import Repository, SqliteRepository
from tests.conftest import FakeLLMRegistry

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def repo() -> Repository:
    return SqliteRepository(url="sqlite://", echo=False)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(
        provider=ProviderConfig(max_retries=1),
        reviewer=ReviewerConfig(samples=1, temperature=0.0, max_retries_per_sample=1),
        implementer=ImplementerConfig(max_retries=1),
        run_defaults=RunDefaults(),
    )


@pytest.fixture
def embedder() -> Embedder:
    return DeterministicEmbedder(dimension=8, seed=42)


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    """Create a simple CSV with 3 rows."""
    p = tmp_path / "eval.csv"
    p.write_text("input,expected\nhello,world\nfoo,bar\nerror_input,expected_for_error\n")
    return p


# ---------------------------------------------------------------------------
# Fake LLM
# ---------------------------------------------------------------------------


class _EvalLLM:
    """Fake LLM for batch evaluation."""

    def __init__(self, fail_row: int | None = None) -> None:
        self.fail_row = fail_row
        self.call_count = 0

    def complete(self, profile: str | None, messages: list[Message]) -> str:
        self.call_count += 1
        if self.fail_row is not None and self.call_count == self.fail_row:
            raise RuntimeError("LLM call failed")
        # Return the input as response for predictability
        last_msg = messages[-1].content if messages else ""
        return last_msg


# ---------------------------------------------------------------------------
# T11 — run_evaluation
# ---------------------------------------------------------------------------


class TestRunEvaluation:
    """Batch CSV evaluation."""

    def test_happy_path_three_rows(
        self, repo: Repository, config: AppConfig,
        csv_path: Path, embedder: Embedder,
    ) -> None:
        """3 rows → all processed successfully."""
        ev = repo.add_evaluation(Evaluation(
            csv_path=str(csv_path),
            target_profile="gpt-4o",
        ))
        assert ev.id is not None

        llm = _EvalLLM()

        run_evaluation(
            evaluation_id=ev.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(llm),
            embedder=embedder,
        )

        # Check evaluation status
        updated = repo.get_evaluation(ev.id)
        assert updated is not None
        assert updated.status == Status.COMPLETED

        # Check rows
        rows = repo.list_rows(ev.id)
        assert len(rows) == 3
        for row in rows:
            assert row.status == "completed"
            assert row.response is not None

    def test_rows_have_correct_metrics(
        self, repo: Repository, config: AppConfig,
        csv_path: Path, embedder: Embedder,
    ) -> None:
        """Each row has levenshtein, cosine, rouge_l, and score computed."""
        ev = repo.add_evaluation(Evaluation(
            csv_path=str(csv_path),
            target_profile="gpt-4o",
        ))
        assert ev.id is not None

        llm = _EvalLLM()

        run_evaluation(
            evaluation_id=ev.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(llm),
            embedder=embedder,
        )

        rows = repo.list_rows(ev.id)
        for row in rows:
            # Row 1: input="hello", expected="world", response="hello" → different
            # Row 2: input="foo", expected="bar", response="foo" → different
            # Row 3: input="error_input", expected="expected_for_error", response="error_input"
            assert row.levenshtein is not None
            assert row.cosine is not None
            assert row.rouge_l is not None
            assert row.score is not None
            assert 0.0 <= row.score <= 100.0

    def test_row_failure_does_not_abort(
        self, repo: Repository, config: AppConfig,
        csv_path: Path, embedder: Embedder,
    ) -> None:
        """A single row failure does not abort the entire evaluation."""
        ev = repo.add_evaluation(Evaluation(
            csv_path=str(csv_path),
            target_profile="gpt-4o",
        ))
        assert ev.id is not None

        # Fail on the 2nd row (LLM call #2)
        llm = _EvalLLM(fail_row=2)

        run_evaluation(
            evaluation_id=ev.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(llm),
            embedder=embedder,
        )

        rows = repo.list_rows(ev.id)
        assert len(rows) == 3

        # Row 1: success
        assert rows[0].status == "completed"
        assert rows[0].score is not None

        # Row 2: failed
        assert rows[1].status == "failed"
        assert rows[1].score is None

        # Row 3: success
        assert rows[2].status == "completed"
        assert rows[2].score is not None

    def test_aggregates_calculated(
        self, repo: Repository, config: AppConfig,
        csv_path: Path, embedder: Embedder,
    ) -> None:
        """avg, p50, p90 aggregates are computed correctly."""
        ev = repo.add_evaluation(Evaluation(
            csv_path=str(csv_path),
            target_profile="gpt-4o",
        ))
        assert ev.id is not None

        llm = _EvalLLM()

        run_evaluation(
            evaluation_id=ev.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(llm),
            embedder=embedder,
        )

        updated = repo.get_evaluation(ev.id)
        assert updated is not None
        assert updated.total_rows == 3
        assert updated.processed_rows == 3

        # All rows have the same score since response == input
        rows = repo.list_rows(ev.id)
        scores = [r.score for r in rows if r.score is not None]
        assert len(scores) == 3

        avg = sum(scores) / len(scores)
        sorted_scores = sorted(scores)
        p50 = sorted_scores[1]  # median of 3
        p90 = sorted_scores[2]  # 90th percentile of 3 = last

        assert updated.avg_score is not None
        assert updated.avg_score == pytest.approx(avg)
        assert updated.p50_score == pytest.approx(p50)
        assert updated.p90_score == pytest.approx(p90)

    def test_processed_rows_incremented(
        self, repo: Repository, config: AppConfig,
        csv_path: Path, embedder: Embedder,
    ) -> None:
        """processed_rows is incremented as rows are processed."""
        ev = repo.add_evaluation(Evaluation(
            csv_path=str(csv_path),
            target_profile="gpt-4o",
        ))
        assert ev.id is not None

        llm = _EvalLLM()

        run_evaluation(
            evaluation_id=ev.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(llm),
            embedder=embedder,
        )

        updated = repo.get_evaluation(ev.id)
        assert updated is not None
        assert updated.processed_rows == 3
        assert updated.total_rows == 3

    def test_evaluation_not_found(
        self, repo: Repository, config: AppConfig,
        embedder: Embedder,
    ) -> None:
        """Non-existent evaluation_id raises ValueError."""
        llm = _EvalLLM()
        with pytest.raises(ValueError, match="not found"):
            run_evaluation(
                evaluation_id=999,
                config=config,
                repo=repo,
                llm_registry=FakeLLMRegistry(llm),
                embedder=embedder,
            )

    def test_custom_message_template(
        self, repo: Repository, config: AppConfig,
        tmp_path: Path, embedder: Embedder,
    ) -> None:
        """Custom message_template is used."""
        p = tmp_path / "custom.csv"
        p.write_text("input,expected\ntest,output\n")

        ev = repo.add_evaluation(Evaluation(
            csv_path=str(p),
            target_profile="gpt-4o",
            message_template="Please process: {input}",
        ))
        assert ev.id is not None

        captured: list[str] = []

        class _CaptureLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                captured.append(messages[-1].content if messages else "")
                return "response"

        run_evaluation(
            evaluation_id=ev.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(_CaptureLLM()),
            embedder=embedder,
        )

        assert len(captured) == 1
        assert "Please process: test" in captured[0]


# ---------------------------------------------------------------------------
# S3 — Fix: validate_transition in batch.py
# ---------------------------------------------------------------------------


class TestS3BatchValidateTransition:
    """S3: batch.run_evaluation must validate transition before RUNNING."""

    def test_completed_evaluation_cannot_be_restarted(
        self, repo: Repository, config: AppConfig,
        embedder: Embedder,
    ) -> None:
        """COMPLETED evaluation raises ValueError on start."""
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/nonexistent.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        repo.update_evaluation_status(ev.id, Status.COMPLETED)

        with pytest.raises(ValueError, match="Invalid transition"):
            run_evaluation(
                evaluation_id=ev.id,
                config=config,
                repo=repo,
                llm_registry=FakeLLMRegistry(_EvalLLM()),
                embedder=embedder,
            )