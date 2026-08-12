"""Repository interface and SQLite implementation for Prompt Wizard.

Provides the ``Repository`` protocol for data access and
``SqliteRepository`` backed by SQLModel/SQLAlchemy (sync).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from sqlmodel import Session, SQLModel, asc, create_engine, select

from prompt_wizard.models import (
    Evaluation,
    EvaluationRow,
    Iteration,
    Run,
    Snapshot,
    Status,
)

# ---------------------------------------------------------------------------
# Repository Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Repository(Protocol):
    """Data access protocol for Prompt Wizard persistence.

    All methods operate synchronously.
    """

    def add_run(self, run: Run) -> Run:
        """Persist a new Run and return it with an assigned id."""
        ...

    def get_run(self, run_id: int) -> Run | None:
        """Retrieve a Run by id, or None if not found."""
        ...

    def list_runs(self) -> list[Run]:
        """Return all runs."""
        ...

    def update_run_status(self, run_id: int, status: Status) -> Run | None:
        """Update the status of a run and return it, or None if not found."""
        ...

    def update_run_best(
        self, run_id: int, best_prompt: str, best_score: float,
    ) -> Run | None:
        """Update the best_prompt and best_score on a run."""
        ...

    def add_iteration(self, iteration: Iteration) -> Iteration:
        """Persist a new Iteration and return it."""
        ...

    def update_iteration(
        self,
        iteration_id: int,
        score: float | None = None,
        feedback: str | None = None,
        actual_output: str | None = None,
    ) -> Iteration | None:
        """Update score / feedback / actual_output of an iteration."""
        ...

    def list_iterations(self, run_id: int) -> list[Iteration]:
        """Return all iterations for a run, ordered by number."""
        ...

    def add_evaluation(self, evaluation: Evaluation) -> Evaluation:
        """Persist a new Evaluation and return it."""
        ...

    def get_evaluation(self, evaluation_id: int) -> Evaluation | None:
        """Retrieve an Evaluation by id, or None if not found."""
        ...

    def list_evaluations(self) -> list[Evaluation]:
        """Return all evaluations."""
        ...

    def update_evaluation_status(
        self, evaluation_id: int, status: Status,
    ) -> Evaluation | None:
        """Update evaluation status and return it, or None if not found."""
        ...

    def update_evaluation_aggregates(
        self,
        evaluation_id: int,
        avg_score: float | None = None,
        p50_score: float | None = None,
        p90_score: float | None = None,
    ) -> Evaluation | None:
        """Update aggregate scores for an evaluation."""
        ...

    def update_evaluation_progress(
        self,
        evaluation_id: int,
        processed_rows: int,
        total_rows: int | None = None,
    ) -> Evaluation | None:
        """Update processed_rows (and optionally total_rows) in an evaluation.

        This is used by the batch engine (T11) to report progress
        without rewriting every aggregate score.
        """
        ...

    def add_row(self, row: EvaluationRow) -> EvaluationRow:
        """Persist a new EvaluationRow and return it."""
        ...

    def list_rows(self, evaluation_id: int) -> list[EvaluationRow]:
        """Return all rows for an evaluation, ordered by row_number."""
        ...

    def save_snapshot(self, snapshot: Snapshot) -> Snapshot:
        """Persist a new Snapshot and return it."""
        ...


# ---------------------------------------------------------------------------
# SqliteRepository
# ---------------------------------------------------------------------------


class SqliteRepository:
    """SQLite-backed repository using SQLModel (sync).

    Creates tables on first use if they do not exist.

    Attributes:
        url: SQLAlchemy database URL (e.g. ``"sqlite:///data.db"`` or
            ``"sqlite://"`` for in-memory).
    """

    def __init__(self, url: str = "sqlite:///prompt_wizard.db", echo: bool = False) -> None:
        """Initialize the repository.

        Args:
            url: SQLAlchemy database URL.
            echo: Enable SQLAlchemy echo logging.
        """
        self.engine = create_engine(url, echo=echo)
        SQLModel.metadata.create_all(self.engine)

    def _session(self) -> Session:
        """Return a new session for this engine."""
        return Session(self.engine)

    # -- Run --

    def add_run(self, run: Run) -> Run:
        with self._session() as s:
            s.add(run)
            s.commit()
            s.refresh(run)
            return run

    def get_run(self, run_id: int) -> Run | None:
        with self._session() as s:
            return s.exec(select(Run).where(Run.id == run_id)).one_or_none()

    def list_runs(self) -> list[Run]:
        with self._session() as s:
            return list(s.exec(select(Run).order_by(asc(Run.id))).all())

    def update_run_status(self, run_id: int, status: Status) -> Run | None:
        with self._session() as s:
            run = s.exec(select(Run).where(Run.id == run_id)).one_or_none()
            if run is None:
                return None
            run.status = status
            s.add(run)
            s.commit()
            s.refresh(run)
            return run

    def update_run_best(
        self, run_id: int, best_prompt: str, best_score: float,
    ) -> Run | None:
        with self._session() as s:
            run = s.exec(select(Run).where(Run.id == run_id)).one_or_none()
            if run is None:
                return None
            run.best_prompt = best_prompt
            run.best_score = best_score
            s.add(run)
            s.commit()
            s.refresh(run)
            return run

    # -- Iteration --

    def add_iteration(self, iteration: Iteration) -> Iteration:
        with self._session() as s:
            s.add(iteration)
            s.commit()
            s.refresh(iteration)
            return iteration

    def update_iteration(
        self,
        iteration_id: int,
        score: float | None = None,
        feedback: str | None = None,
        actual_output: str | None = None,
    ) -> Iteration | None:
        with self._session() as s:
            it = s.exec(
                select(Iteration).where(Iteration.id == iteration_id)
            ).one_or_none()
            if it is None:
                return None
            if score is not None:
                it.score = score
            if feedback is not None:
                it.feedback = feedback
            if actual_output is not None:
                it.actual_output = actual_output
            s.add(it)
            s.commit()
            s.refresh(it)
            return it

    def list_iterations(self, run_id: int) -> list[Iteration]:
        with self._session() as s:
            return list(
                s.exec(
                    select(Iteration)
                    .where(Iteration.run_id == run_id)
                    .order_by(asc(Iteration.number))
                ).all()
            )

    # -- Evaluation --

    def add_evaluation(self, evaluation: Evaluation) -> Evaluation:
        with self._session() as s:
            s.add(evaluation)
            s.commit()
            s.refresh(evaluation)
            return evaluation

    def get_evaluation(self, evaluation_id: int) -> Evaluation | None:
        with self._session() as s:
            return s.exec(
                select(Evaluation).where(Evaluation.id == evaluation_id)
            ).one_or_none()

    def list_evaluations(self) -> list[Evaluation]:
        with self._session() as s:
            return list(
                s.exec(select(Evaluation).order_by(asc(Evaluation.id))).all()
            )

    def update_evaluation_status(
        self, evaluation_id: int, status: Status,
    ) -> Evaluation | None:
        with self._session() as s:
            ev = s.exec(
                select(Evaluation).where(Evaluation.id == evaluation_id)
            ).one_or_none()
            if ev is None:
                return None
            ev.status = status
            s.add(ev)
            s.commit()
            s.refresh(ev)
            return ev

    def update_evaluation_aggregates(
        self,
        evaluation_id: int,
        avg_score: float | None = None,
        p50_score: float | None = None,
        p90_score: float | None = None,
    ) -> Evaluation | None:
        with self._session() as s:
            ev = s.exec(
                select(Evaluation).where(Evaluation.id == evaluation_id)
            ).one_or_none()
            if ev is None:
                return None
            if avg_score is not None:
                ev.avg_score = avg_score
            if p50_score is not None:
                ev.p50_score = p50_score
            if p90_score is not None:
                ev.p90_score = p90_score
            s.add(ev)
            s.commit()
            s.refresh(ev)
            return ev

    def update_evaluation_progress(
        self,
        evaluation_id: int,
        processed_rows: int,
        total_rows: int | None = None,
    ) -> Evaluation | None:
        with self._session() as s:
            ev = s.exec(
                select(Evaluation).where(Evaluation.id == evaluation_id)
            ).one_or_none()
            if ev is None:
                return None
            ev.processed_rows = processed_rows
            if total_rows is not None:
                ev.total_rows = total_rows
            s.add(ev)
            s.commit()
            s.refresh(ev)
            return ev

    # -- Row --

    def add_row(self, row: EvaluationRow) -> EvaluationRow:
        with self._session() as s:
            s.add(row)
            s.commit()
            s.refresh(row)
            return row

    def list_rows(self, evaluation_id: int) -> list[EvaluationRow]:
        with self._session() as s:
            return list(
                s.exec(
                    select(EvaluationRow)
                    .where(EvaluationRow.evaluation_id == evaluation_id)
                    .order_by(asc(EvaluationRow.row_number))
                ).all()
            )

    # -- Snapshot --

    def save_snapshot(self, snapshot: Snapshot) -> Snapshot:
        with self._session() as s:
            s.add(snapshot)
            s.commit()
            s.refresh(snapshot)
            return snapshot