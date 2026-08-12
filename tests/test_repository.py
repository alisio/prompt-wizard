"""Tests for prompt_wizard.repository — SqliteRepository CRUD."""

from datetime import datetime

import pytest

from prompt_wizard.models import (
    Evaluation,
    EvaluationRow,
    Iteration,
    Run,
    Snapshot,
    Status,
)
from prompt_wizard.repository import Repository, SqliteRepository

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def repo() -> Repository:
    """Provide a SqliteRepository backed by an in-memory database."""
    return SqliteRepository(url="sqlite://", echo=False)


# ---------------------------------------------------------------------------
# Repository Protocol
# ---------------------------------------------------------------------------


class TestRepositoryProtocol:
    """Structural subtyping via Protocol."""

    def test_sqlite_is_repository(self) -> None:
        repo = SqliteRepository(url="sqlite://")
        assert isinstance(repo, Repository)


# ---------------------------------------------------------------------------
# Run CRUD
# ---------------------------------------------------------------------------


class TestRunCRUD:
    """Run create, read, list, status update."""

    def test_add_and_get_run(self, repo: Repository) -> None:
        run = Run(
            desired_output="test output",
            target_profile="gpt-4o",
        )
        saved = repo.add_run(run)
        assert saved.id is not None

        loaded = repo.get_run(saved.id)
        assert loaded is not None
        assert loaded.desired_output == "test output"
        assert loaded.status == Status.PENDING

    def test_get_run_not_found(self, repo: Repository) -> None:
        assert repo.get_run(999) is None

    def test_list_runs_empty(self, repo: Repository) -> None:
        assert repo.list_runs() == []

    def test_list_runs_returns_all(self, repo: Repository) -> None:
        r1 = repo.add_run(Run(desired_output="a", target_profile="gpt-4o"))
        r2 = repo.add_run(Run(desired_output="b", target_profile="gpt-4o"))
        runs = repo.list_runs()
        assert len(runs) == 2
        assert runs[0].id == r1.id
        assert runs[1].id == r2.id

    def test_update_run_status(self, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="x", target_profile="gpt-4o"))
        assert run.id is not None
        updated = repo.update_run_status(run.id, Status.RUNNING)
        assert updated is not None
        assert updated.status == Status.RUNNING

        loaded = repo.get_run(run.id)
        assert loaded is not None
        assert loaded.status == Status.RUNNING

    def test_update_run_status_not_found(self, repo: Repository) -> None:
        assert repo.update_run_status(999, Status.RUNNING) is None


# ---------------------------------------------------------------------------
# Iteration CRUD
# ---------------------------------------------------------------------------


class TestIterationCRUD:
    """Iteration create, list."""

    def test_add_and_list_iterations(self, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="x", target_profile="gpt-4o"))
        assert run.id is not None
        it = repo.add_iteration(
            Iteration(run_id=run.id, number=1, prompt="Be helpful.")
        )
        assert it.id is not None
        assert it.number == 1

        items = repo.list_iterations(run.id)
        assert len(items) == 1
        assert items[0].prompt == "Be helpful."

    def test_list_iterations_empty(self, repo: Repository) -> None:
        assert repo.list_iterations(999) == []

    def test_update_iteration(self, repo: Repository) -> None:
        """Update score / feedback / actual_output on an iteration."""
        run = repo.add_run(Run(desired_output="x", target_profile="gpt-4o"))
        assert run.id is not None
        it = repo.add_iteration(
            Iteration(run_id=run.id, number=1, prompt="Be helpful.")
        )
        assert it.id is not None

        updated = repo.update_iteration(
            it.id,
            score=85.0,
            feedback="Good job",
            actual_output="nice output",
        )
        assert updated is not None
        assert updated.score == 85.0
        assert updated.feedback == "Good job"
        assert updated.actual_output == "nice output"

        # Verify persisted
        items = repo.list_iterations(run.id)
        assert len(items) == 1
        assert items[0].score == 85.0
        assert items[0].feedback == "Good job"

    def test_update_iteration_not_found(self, repo: Repository) -> None:
        assert repo.update_iteration(999, score=50.0) is None

    def test_update_iteration_partial(self, repo: Repository) -> None:
        """Only provided fields are updated; others remain None."""
        run = repo.add_run(Run(desired_output="x", target_profile="gpt-4o"))
        assert run.id is not None
        it = repo.add_iteration(
            Iteration(run_id=run.id, number=1, prompt="Be helpful.")
        )
        assert it.id is not None

        # Only update score
        updated = repo.update_iteration(it.id, score=90.0)
        assert updated is not None
        assert updated.score == 90.0
        assert updated.feedback is None
        assert updated.actual_output is None

    def test_multiple_iterations_ordered(self, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="x", target_profile="gpt-4o"))
        assert run.id is not None
        repo.add_iteration(Iteration(run_id=run.id, number=2, prompt="P2"))
        repo.add_iteration(Iteration(run_id=run.id, number=1, prompt="P1"))
        items = repo.list_iterations(run.id)
        assert len(items) == 2
        # Should be ordered by number
        assert items[0].number == 1
        assert items[1].number == 2


# ---------------------------------------------------------------------------
# Evaluation CRUD
# ---------------------------------------------------------------------------


class TestEvaluationCRUD:
    """Evaluation create, read, list, status update, aggregate update."""

    def test_add_and_get_evaluation(self, repo: Repository) -> None:
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/test.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None

        loaded = repo.get_evaluation(ev.id)
        assert loaded is not None
        assert loaded.csv_path == "/tmp/test.csv"

    def test_get_evaluation_not_found(self, repo: Repository) -> None:
        assert repo.get_evaluation(999) is None

    def test_list_evaluations(self, repo: Repository) -> None:
        repo.add_evaluation(
            Evaluation(csv_path="/tmp/a.csv", target_profile="gpt-4o")
        )
        repo.add_evaluation(
            Evaluation(csv_path="/tmp/b.csv", target_profile="gpt-4o")
        )
        evals = repo.list_evaluations()
        assert len(evals) == 2

    def test_update_evaluation_status(self, repo: Repository) -> None:
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        updated = repo.update_evaluation_status(ev.id, Status.RUNNING)
        assert updated is not None
        assert updated.status == Status.RUNNING

    def test_update_evaluation_status_not_found(self, repo: Repository) -> None:
        assert repo.update_evaluation_status(999, Status.RUNNING) is None

    def test_update_evaluation_aggregates(self, repo: Repository) -> None:
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        updated = repo.update_evaluation_aggregates(
            ev.id, avg_score=75.0, p50_score=80.0, p90_score=95.0,
        )
        assert updated is not None
        assert updated.avg_score == 75.0
        assert updated.p50_score == 80.0
        assert updated.p90_score == 95.0

        loaded = repo.get_evaluation(ev.id)
        assert loaded is not None
        assert loaded.avg_score == 75.0

    def test_update_evaluation_progress(self, repo: Repository) -> None:
        """Processed rows and total rows can be updated."""
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None

        # Update progress
        updated = repo.update_evaluation_progress(
            ev.id, processed_rows=5, total_rows=10,
        )
        assert updated is not None
        assert updated.processed_rows == 5
        assert updated.total_rows == 10

        # Increment again
        repo.update_evaluation_progress(ev.id, processed_rows=8)
        loaded = repo.get_evaluation(ev.id)
        assert loaded is not None
        assert loaded.processed_rows == 8
        assert loaded.total_rows == 10  # preserved

    def test_update_evaluation_progress_not_found(
        self, repo: Repository,
    ) -> None:
        assert repo.update_evaluation_progress(999, processed_rows=1) is None


# ---------------------------------------------------------------------------
# EvaluationRow CRUD
# ---------------------------------------------------------------------------


class TestEvaluationRowCRUD:
    """Row create, list."""

    def test_add_and_list_rows(self, repo: Repository) -> None:
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        row = repo.add_row(
            EvaluationRow(
                evaluation_id=ev.id, row_number=1,
                input="hi", expected="hello",
            )
        )
        assert row.id is not None

        rows = repo.list_rows(ev.id)
        assert len(rows) == 1
        assert rows[0].input == "hi"
        assert rows[0].expected == "hello"

    def test_list_rows_empty(self, repo: Repository) -> None:
        assert repo.list_rows(999) == []


# ---------------------------------------------------------------------------
# Snapshot CRUD
# ---------------------------------------------------------------------------


class TestSnapshotCRUD:
    """Snapshot save."""

    def test_save_snapshot(self, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="x", target_profile="gpt-4o"))
        snap = repo.save_snapshot(
            Snapshot(run_id=run.id, config='{"key": "val"}')
        )
        assert snap.id is not None
        assert 'key' in snap.config

    def test_save_snapshot_has_created_at(self, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="x", target_profile="gpt-4o"))
        snap = repo.save_snapshot(
            Snapshot(run_id=run.id, config='{}')
        )
        assert isinstance(snap.created_at, datetime)


# ---------------------------------------------------------------------------
# Full round-trip
# ---------------------------------------------------------------------------


class TestFullRoundTrip:
    """Complete CRUD cycle in one flow."""

    def test_full_cycle(self, repo: Repository) -> None:
        """Create run → iteration → evaluation → row → snapshot → read back."""
        # Run
        run = repo.add_run(Run(
            desired_output="summarize", target_profile="gpt-4o",
        ))
        assert run.id is not None

        # Iteration
        it = repo.add_iteration(Iteration(
            run_id=run.id, number=1, prompt="You summarize.",
        ))
        assert it.id is not None

        # Start run
        repo.update_run_status(run.id, Status.RUNNING)

        # Evaluation
        ev = repo.add_evaluation(Evaluation(
            csv_path="/tmp/eval.csv", target_profile="gpt-4o",
        ))
        assert ev.id is not None

        # Row
        row = repo.add_row(EvaluationRow(
            evaluation_id=ev.id, row_number=1,
            input="hello", expected="world",
        ))
        assert row.id is not None

        # Snapshot
        snap = repo.save_snapshot(Snapshot(
            run_id=run.id, config='{"target_score": 85}',
        ))
        assert snap.id is not None

        # Verify reads
        assert repo.get_run(run.id) is not None
        assert len(repo.list_iterations(run.id)) == 1
        assert repo.get_evaluation(ev.id) is not None
        assert len(repo.list_rows(ev.id)) == 1
        runs = repo.list_runs()
        evals = repo.list_evaluations()
        assert any(r.id == run.id for r in runs)
        assert any(e.id == ev.id for e in evals)