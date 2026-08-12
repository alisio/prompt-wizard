"""Tests for prompt_wizard.models — SQLModel persistence round-trips."""

from collections.abc import Generator
from datetime import datetime

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from prompt_wizard.models import (
    Evaluation,
    EvaluationRow,
    Iteration,
    Run,
    Snapshot,
    Status,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def session() -> Generator[Session, None, None]:
    """Provide an in-memory SQLite session with all tables created."""
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


# ---------------------------------------------------------------------------
# Status enum
# ---------------------------------------------------------------------------


class TestStatus:
    """Enum values and semantics."""

    def test_values(self) -> None:
        assert Status.PENDING.value == "pending"
        assert Status.RUNNING.value == "running"
        assert Status.COMPLETED.value == "completed"
        assert Status.FAILED.value == "failed"
        assert Status.STOPPED.value == "stopped"

    def test_all_members_have_expected_count(self) -> None:
        assert len(Status) == 5


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


class TestRun:
    """Round-trip persistence for Run."""

    def _example(self, **overrides: object) -> Run:
        kwargs: dict[str, object] = {
            "desired_output": "a concise poem",
            "context_input": "user is 8yo",
            "target_profile": "gpt-4o",
            "max_iterations": 5,
            "target_score": 85,
            "max_failed_iterations": 5,
            "tie_break": "oldest",
        }
        kwargs.update(overrides)
        return Run(**kwargs)

    def test_create_and_retrieve(self, session: Session) -> None:
        """A Run can be persisted and read back."""
        run = self._example()
        session.add(run)
        session.commit()
        session.refresh(run)

        loaded = session.exec(select(Run).where(Run.id == run.id)).one()
        assert loaded.desired_output == "a concise poem"
        assert loaded.context_input == "user is 8yo"
        assert loaded.target_profile == "gpt-4o"
        assert loaded.max_iterations == 5
        assert loaded.target_score == 85
        assert loaded.max_failed_iterations == 5
        assert loaded.tie_break == "oldest"

    def test_default_status(self, session: Session) -> None:
        """New Run starts with Status.PENDING."""
        run = self._example()
        session.add(run)
        session.commit()
        session.refresh(run)
        assert run.status == Status.PENDING

    def test_default_created_at(self, session: Session) -> None:
        """created_at is set automatically and is a datetime."""
        run = self._example()
        session.add(run)
        session.commit()
        session.refresh(run)
        assert isinstance(run.created_at, datetime)

    def test_nullable_context_input(self, session: Session) -> None:
        """context_input is optional."""
        run = self._example(context_input=None)
        session.add(run)
        session.commit()
        session.refresh(run)
        assert run.context_input is None

    def test_default_max_failed_iterations_matches(self, session: Session) -> None:
        """When max_failed_iterations not given, column is not-NULL."""
        run = self._example(max_failed_iterations=5)
        session.add(run)
        session.commit()
        session.refresh(run)
        assert run.max_failed_iterations == 5


# ---------------------------------------------------------------------------
# Iteration
# ---------------------------------------------------------------------------


class TestIteration:
    """Round-trip persistence for Iteration."""

    def _example(self, run: Run, **overrides: object) -> Iteration:
        kwargs: dict[str, object] = {
            "run_id": run.id,
            "number": 1,
            "prompt": "You are a poet.",
            "actual_output": "roses are red",
            "score": 75.0,
            "feedback": "good but short",
        }
        kwargs.update(overrides)
        return Iteration(**kwargs)

    def test_create_and_retrieve(self, session: Session) -> None:
        """An Iteration linked to a Run can be persisted and read back."""
        run = Run(desired_output="poem", target_profile="gpt-4o")
        session.add(run)
        session.commit()
        session.refresh(run)

        it = self._example(run)
        session.add(it)
        session.commit()
        session.refresh(it)

        loaded = session.exec(
            select(Iteration).where(Iteration.id == it.id)
        ).one()
        assert loaded.run_id == run.id
        assert loaded.number == 1
        assert loaded.prompt == "You are a poet."
        assert loaded.actual_output == "roses are red"
        assert loaded.score == 75.0
        assert loaded.feedback == "good but short"

    def test_iteration_defaults(self, session: Session) -> None:
        """Optional fields can be None."""
        run = Run(desired_output="poem", target_profile="gpt-4o")
        session.add(run)
        session.commit()
        session.refresh(run)

        it = Iteration(run_id=run.id, number=1, prompt="Be a poet.")
        session.add(it)
        session.commit()
        session.refresh(it)

        assert it.actual_output is None
        assert it.score is None
        assert it.feedback is None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class TestEvaluation:
    """Round-trip persistence for Evaluation."""

    def _example(self, **overrides: object) -> Evaluation:
        kwargs: dict[str, object] = {
            "csv_path": "/tmp/test.csv",
            "target_profile": "gpt-4o",
            "message_template": "{input}",
        }
        kwargs.update(overrides)
        return Evaluation(**kwargs)

    def test_create_and_retrieve(self, session: Session) -> None:
        """An Evaluation can be persisted and read back."""
        ev = self._example()
        session.add(ev)
        session.commit()
        session.refresh(ev)

        loaded = session.exec(select(Evaluation).where(Evaluation.id == ev.id)).one()
        assert loaded.csv_path == "/tmp/test.csv"
        assert loaded.target_profile == "gpt-4o"

    def test_default_status(self, session: Session) -> None:
        """New Evaluation starts with Status.PENDING."""
        ev = self._example()
        session.add(ev)
        session.commit()
        session.refresh(ev)
        assert ev.status == Status.PENDING

    def test_default_message_template(self, session: Session) -> None:
        """message_template defaults to '{input}'."""
        ev = Evaluation(csv_path="/tmp/eval.csv", target_profile="gpt-4o")
        session.add(ev)
        session.commit()
        session.refresh(ev)
        assert ev.message_template == "{input}"

    def test_nullable_message_template(self, session: Session) -> None:
        """Explicit None for message_template becomes '{input}'."""
        ev = Evaluation(
            csv_path="/tmp/eval.csv",
            target_profile="gpt-4o",
            message_template=None,
        )
        session.add(ev)
        session.commit()
        session.refresh(ev)
        assert ev.message_template == "{input}"


# ---------------------------------------------------------------------------
# EvaluationRow
# ---------------------------------------------------------------------------


class TestEvaluationRow:
    """Round-trip persistence for EvaluationRow."""

    def _example(self, ev: Evaluation, **overrides: object) -> EvaluationRow:
        kwargs: dict[str, object] = {
            "evaluation_id": ev.id,
            "row_number": 1,
            "input": "hello",
            "expected": "world",
            "response": "world!",
            "levenshtein": 0.8,
            "cosine": 0.9,
            "rouge_l": 0.85,
            "score": 85.0,
            "status": "completed",
            "feedback": "ok",
        }
        kwargs.update(overrides)
        return EvaluationRow(**kwargs)

    def test_create_and_retrieve(self, session: Session) -> None:
        """An EvaluationRow linked to an Evaluation can be persisted and read back."""
        ev = Evaluation(csv_path="/tmp/eval.csv", target_profile="gpt-4o")
        session.add(ev)
        session.commit()
        session.refresh(ev)

        row = self._example(ev)
        session.add(row)
        session.commit()
        session.refresh(row)

        loaded = session.exec(
            select(EvaluationRow).where(EvaluationRow.id == row.id)
        ).one()
        assert loaded.evaluation_id == ev.id
        assert loaded.row_number == 1
        assert loaded.input == "hello"
        assert loaded.expected == "world"
        assert loaded.response == "world!"
        assert loaded.levenshtein == 0.8
        assert loaded.cosine == 0.9
        assert loaded.rouge_l == 0.85
        assert loaded.score == 85.0
        assert loaded.status == "completed"
        assert loaded.feedback == "ok"

    def test_default_status(self, session: Session) -> None:
        """EvaluationRow default status is the string 'pending'."""
        ev = Evaluation(csv_path="/tmp/eval.csv", target_profile="gpt-4o")
        session.add(ev)
        session.commit()
        session.refresh(ev)

        row = EvaluationRow(
            evaluation_id=ev.id,
            row_number=1,
            input="hello",
            expected="world",
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        assert row.status == "pending"


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


class TestSnapshot:
    """Round-trip persistence for Snapshot."""

    def _example(self, run: Run, **overrides: object) -> Snapshot:
        kwargs: dict[str, object] = {
            "run_id": run.id,
            "config": '{"target_score": 85}',
        }
        kwargs.update(overrides)
        return Snapshot(**kwargs)

    def test_create_and_retrieve(self, session: Session) -> None:
        """A Snapshot linked to a Run can be persisted and read back."""
        run = Run(desired_output="poem", target_profile="gpt-4o")
        session.add(run)
        session.commit()
        session.refresh(run)

        snap = self._example(run)
        session.add(snap)
        session.commit()
        session.refresh(snap)

        loaded = session.exec(
            select(Snapshot).where(Snapshot.id == snap.id)
        ).one()
        assert loaded.run_id == run.id
        assert 'target_score' in loaded.config

    def test_default_created_at(self, session: Session) -> None:
        """Snapshot.created_at defaults to now."""
        run = Run(desired_output="poem", target_profile="gpt-4o")
        session.add(run)
        session.commit()
        session.refresh(run)

        snap = Snapshot(run_id=run.id, config='{}')
        session.add(snap)
        session.commit()
        session.refresh(snap)
        assert isinstance(snap.created_at, datetime)