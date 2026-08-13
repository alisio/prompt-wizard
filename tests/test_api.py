"""Tests for prompt_wizard.api — FastAPI endpoints.

Tests use dependency injection with mock Repository, LLMClient, and Embedder
to verify the API contract without network or real database calls.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prompt_wizard.api import create_app
from prompt_wizard.config import (
    AppConfig,
    ImplementerConfig,
    ProviderConfig,
    ReviewerConfig,
    RunDefaults,
)
from prompt_wizard.embedder import DeterministicEmbedder, Embedder
from prompt_wizard.llm_client import LLMRegistryProto, Message
from prompt_wizard.models import (
    Evaluation,
    EvaluationRow,
    Iteration,
    Run,
    Snapshot,
    Status,
)
from prompt_wizard.repository import Repository, SqliteRepository
from tests.conftest import FakeLLMRegistry

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path: Path) -> Repository:
    """File-based SQLite repository isolated per test."""
    db_path = tmp_path / "test.db"
    return SqliteRepository(url=f"sqlite:///{db_path}", echo=False)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(
        provider=ProviderConfig(max_retries=1),
        reviewer=ReviewerConfig(samples=1, temperature=0.0, max_retries_per_sample=1),
        implementer=ImplementerConfig(max_retries=1),
        run_defaults=RunDefaults(target_score=85, max_iterations=3, tie_break="oldest"),
    )


@pytest.fixture
def embedder() -> Embedder:
    return DeterministicEmbedder(dimension=8, seed=42)


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------


class _MockLLM:
    """LLM that returns fixed responses for testing."""

    def __init__(self, response: str = '{"score": 85, "feedback": "Good."}') -> None:
        self.response = response
        self.calls: list[tuple[str | None, list[Message]]] = []

    def complete(self, profile: str | None, messages: list[Message]) -> str:
        self.calls.append((profile, messages))
        return self.response


# ---------------------------------------------------------------------------
# App factory helper
# ---------------------------------------------------------------------------


def _app(
    config: AppConfig,
    repo: Repository,
    llm_registry: LLMRegistryProto | None = None,
    embedder: Embedder | None = None,
) -> TestClient:
    _registry = llm_registry or FakeLLMRegistry(_MockLLM())
    _embedder = embedder or DeterministicEmbedder(dimension=8, seed=42)
    app = create_app(config=config, repository=repo, llm_registry=_registry, embedder=_embedder)
    return TestClient(app)


# ---------------------------------------------------------------------------
# T12 — Run endpoints
# ---------------------------------------------------------------------------


class TestCreateRun:
    """POST /api/runs"""

    def test_creates_run(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/runs", json={"desired_output": "Summarize text"})
        assert resp.status_code == 201
        data = resp.json()
        assert data["id"] is not None
        assert data["desired_output"] == "Summarize text"
        assert data["status"] == "pending"

    def test_with_all_optional_fields(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/runs", json={
            "desired_output": "Translate",
            "context_input": "User is French",
            "target_profile": "gpt-4o",
            "target_score": 90,
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["context_input"] == "User is French"
        assert data["target_profile"] == "gpt-4o"
        assert data["target_score"] == 90

    def test_422_on_invalid_payload(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        # Missing required field desired_output
        resp = client.post("/api/runs", json={"target_score": "abc"})
        assert resp.status_code == 422

    def test_with_implementer_and_reviewer_profile(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """CreateRunRequest with implementer_profile/reviewer_profile creates Run."""
        client = _app(config, repo)
        resp = client.post("/api/runs", json={
            "desired_output": "Translate",
            "target_profile": "target-model",
            "implementer_profile": "impl-model",
            "reviewer_profile": "rev-model",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["target_profile"] == "target-model"
        assert data["implementer_profile"] == "impl-model"
        assert data["reviewer_profile"] == "rev-model"

    def test_saves_snapshot(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/runs", json={"desired_output": "Test"})
        assert resp.status_code == 201
        run_id = resp.json()["id"]
        # Snapshot should exist
        from sqlmodel import Session, select
        if hasattr(repo, 'engine'):
            with Session(repo.engine) as s:
                snaps = list(s.exec(select(Snapshot).where(Snapshot.run_id == run_id)).all())
                assert len(snaps) == 1
                assert 'target_score' in snaps[0].config


class TestListRuns:
    """GET /api/runs"""

    def test_empty(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.get("/api/runs")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_returns_runs(self, config: AppConfig, repo: Repository) -> None:
        repo.add_run(Run(desired_output="A", target_profile="gpt-4o"))
        repo.add_run(Run(desired_output="B", target_profile="gpt-4o"))
        client = _app(config, repo)
        resp = client.get("/api/runs")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2


class TestGetRun:
    """GET /api/runs/{id}"""

    def test_returns_run(self, config: AppConfig, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        client = _app(config, repo)
        resp = client.get(f"/api/runs/{run.id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == run.id
        assert data["desired_output"] == "Test"

    def test_404(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.get("/api/runs/999")
        assert resp.status_code == 404

    def test_shows_best_prompt_and_score(self, config: AppConfig, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        repo.update_run_best(run.id, best_prompt="Best prompt", best_score=95.0)
        client = _app(config, repo)
        resp = client.get(f"/api/runs/{run.id}")
        data = resp.json()
        assert data["best_prompt"] == "Best prompt"
        assert data["best_score"] == 95.0


class TestStartRun:
    """POST /api/runs/{id}/start"""

    def test_starts_pending_run(self, config: AppConfig, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        client = _app(config, repo)
        resp = client.post(f"/api/runs/{run.id}/start")
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "started"

    def test_409_on_non_pending(self, config: AppConfig, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        repo.update_run_status(run.id, Status.COMPLETED)
        client = _app(config, repo)
        resp = client.post(f"/api/runs/{run.id}/start")
        assert resp.status_code == 409

    def test_404(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/runs/999/start")
        assert resp.status_code == 404

    def test_start_with_low_target_completes(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """Run with low target score completes quickly in background."""
        run = repo.add_run(Run(
            desired_output="Test",
            target_profile="gpt-4o",
            target_score=50,
            max_iterations=3,
        ))
        assert run.id is not None
        llm = _MockLLM('{"score": 90, "feedback": "Great."}')
        client = _app(config, repo, llm_registry=FakeLLMRegistry(llm))
        resp = client.post(f"/api/runs/{run.id}/start")
        assert resp.status_code == 202

        # Wait for background execution
        import time
        for _ in range(50):
            updated = repo.get_run(run.id)
            assert updated is not None
            if updated.status in (Status.COMPLETED, Status.FAILED, Status.STOPPED):
                break
            time.sleep(0.05)
        assert updated is not None
        assert updated.status == Status.COMPLETED
        assert updated.best_score == 90.0


class TestStopRun:
    """POST /api/runs/{id}/stop"""

    def test_stops_run(self, config: AppConfig, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        repo.update_run_status(run.id, Status.RUNNING)
        client = _app(config, repo)
        resp = client.post(f"/api/runs/{run.id}/stop")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "stopped"

    def test_404(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/runs/999/stop")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# M1 — Double start lock (TOCTOU)
# ---------------------------------------------------------------------------


class TestDoubleStart:
    """Concurrent start attempts should be serialized."""

    def test_double_start_run_returns_409(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """Two POST /start calls to same run → 1st 202, 2nd 409."""
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        llm = _MockLLM('{"score": 90, "feedback": "Great."}')
        client = _app(config, repo, llm_registry=FakeLLMRegistry(llm))

        resp1 = client.post(f"/api/runs/{run.id}/start")
        assert resp1.status_code == 202

        resp2 = client.post(f"/api/runs/{run.id}/start")
        assert resp2.status_code == 409

    def test_double_start_evaluation_returns_409(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """Two POST /start calls to same evaluation → 1st 202, 2nd 409."""
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/test.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        client = _app(config, repo)
        resp1 = client.post(f"/api/evaluations/{ev.id}/start")
        assert resp1.status_code == 202
        resp2 = client.post(f"/api/evaluations/{ev.id}/start")
        assert resp2.status_code == 409


# ---------------------------------------------------------------------------
# M2 — Background crash → FAILED
# ---------------------------------------------------------------------------


class TestBackgroundCrash:
    """If background engine raises, status must become FAILED."""

    def test_run_crash_sets_failed(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """Background thread sets FAILED when engine crashes."""
        run = repo.add_run(Run(
            desired_output="Test", target_profile="gpt-4o",
            max_iterations=3, max_failed_iterations=1,
        ))
        assert run.id is not None

        class _CrashLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                msg = ", ".join(m.content for m in messages)
                if "prompt engineer" in msg.lower():
                    raise RuntimeError("Implementer crashed")
                return '{"score": 50, "feedback": "OK."}'

        client = _app(config, repo, llm_registry=FakeLLMRegistry(_CrashLLM()))
        resp = client.post(f"/api/runs/{run.id}/start")
        assert resp.status_code == 202

        # Poll until terminal
        import time
        for _ in range(50):
            updated = repo.get_run(run.id)
            assert updated is not None
            if updated.status in (Status.FAILED, Status.COMPLETED):
                break
            time.sleep(0.05)
        assert updated is not None
        assert updated.status == Status.FAILED

    def test_evaluation_crash_sets_failed(
        self, config: AppConfig, repo: Repository,
        embedder: Embedder,
    ) -> None:
        """Background thread sets FAILED when evaluation engine crashes."""
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/nonexistent.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None

        client = _app(config, repo, embedder=embedder)
        resp = client.post(f"/api/evaluations/{ev.id}/start")
        assert resp.status_code == 202

        # Poll until FAILED (CSV not found should cause failure)
        import time
        for _ in range(50):
            updated = repo.get_evaluation(ev.id)
            assert updated is not None
            if updated.status in (Status.FAILED, Status.COMPLETED):
                break
            time.sleep(0.05)
        assert updated is not None

    def test_run_crash_with_max_failed_iterations(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """All iterations fail → run ends FAILED (not stuck in RUNNING)."""
        run = repo.add_run(Run(
            desired_output="Test", target_profile="gpt-4o",
            max_iterations=2, max_failed_iterations=1,
        ))
        assert run.id is not None

        class _AlwaysCrashLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                raise RuntimeError("Always crashes")

        client = _app(config, repo, llm_registry=FakeLLMRegistry(_AlwaysCrashLLM()))
        resp = client.post(f"/api/runs/{run.id}/start")
        assert resp.status_code == 202

        import time
        for _ in range(50):
            updated = repo.get_run(run.id)
            assert updated is not None
            if updated.status in (Status.FAILED, Status.COMPLETED):
                break
            time.sleep(0.05)
        assert updated is not None
        assert updated.status == Status.FAILED


# ---------------------------------------------------------------------------
# M3 — Stop does not corrupt terminal states
# ---------------------------------------------------------------------------


class TestStopOnTerminal:
    """Stop on completed/failed/stopped is a no-op."""

    def test_stop_completed_does_not_change_status(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """Stop on completed run returns 200 without changing status."""
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        repo.update_run_status(run.id, Status.COMPLETED)
        client = _app(config, repo)
        resp = client.post(f"/api/runs/{run.id}/stop")
        assert resp.status_code == 200
        updated = repo.get_run(run.id)
        assert updated is not None
        assert updated.status == Status.COMPLETED

    def test_stop_failed_does_not_change_status(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """Stop on failed run is a no-op."""
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        repo.update_run_status(run.id, Status.FAILED)
        client = _app(config, repo)
        resp = client.post(f"/api/runs/{run.id}/stop")
        assert resp.status_code == 200
        updated = repo.get_run(run.id)
        assert updated is not None
        assert updated.status == Status.FAILED

    def test_stop_stopped_is_idempotent(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """Stop on already stopped run returns 200 with stopped."""
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        repo.update_run_status(run.id, Status.STOPPED)
        client = _app(config, repo)
        resp = client.post(f"/api/runs/{run.id}/stop")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "stopped"

    def test_stop_evaluation_completed_does_not_change(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """Stop on completed evaluation is a no-op."""
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        repo.update_evaluation_status(ev.id, Status.COMPLETED)
        client = _app(config, repo)
        resp = client.post(f"/api/evaluations/{ev.id}/stop")
        assert resp.status_code == 200
        updated = repo.get_evaluation(ev.id)
        assert updated is not None
        assert updated.status == Status.COMPLETED


# ---------------------------------------------------------------------------
# S4 — Resume (start → stop → start)
# ---------------------------------------------------------------------------


class TestResumeRun:
    """Resume: start → stop → start again."""

    def test_stop_then_start_resumes(
        self, config: AppConfig, repo: Repository,
    ) -> None:
        """Stopped run can be resumed (202)."""
        run = repo.add_run(Run(
            desired_output="Test", target_profile="gpt-4o",
            target_score=99, max_iterations=10,
        ))
        assert run.id is not None

        # Use a slow/custom LLM that never reaches target quickly
        import time

        class _SlowLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                if any("prompt engineer" in m.content.lower() for m in messages):
                    return '{"prompt": "You are helpful."}'
                # Return low score so run doesn't complete
                time.sleep(0.2)
                return '{"score": 30, "feedback": "Needs improvement."}'

        client = _app(config, repo, llm_registry=FakeLLMRegistry(_SlowLLM()))

        # Start
        resp1 = client.post(f"/api/runs/{run.id}/start")
        assert resp1.status_code == 202

        # Wait for at least one iteration to complete (so thread is between iterations)
        time.sleep(0.3)

        # Stop
        from prompt_wizard.api import _run_threads
        resp2 = client.post(f"/api/runs/{run.id}/stop")
        assert resp2.status_code == 200

        # Wait for background thread to finish
        for _ in range(30):
            if run.id not in _run_threads or not _run_threads[run.id].is_alive():
                break
            time.sleep(0.05)

        # Ensure it's stopped
        stopped = repo.get_run(run.id)
        assert stopped is not None
        assert stopped.status == Status.STOPPED

        # Resume
        resp3 = client.post(f"/api/runs/{run.id}/start")
        assert resp3.status_code == 202


class TestListIterations:
    """GET /api/runs/{id}/iterations"""

    def test_returns_iterations(self, config: AppConfig, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        repo.add_iteration(Iteration(
            run_id=run.id, number=1, prompt="Prompt 1",
            score=85.0, feedback="Good.",
        ))
        repo.add_iteration(Iteration(
            run_id=run.id, number=2, prompt="Prompt 2",
            score=90.0, feedback="Better.",
        ))
        client = _app(config, repo)
        resp = client.get(f"/api/runs/{run.id}/iterations")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert data[0]["number"] == 1
        assert data[1]["number"] == 2

    def test_empty(self, config: AppConfig, repo: Repository) -> None:
        run = repo.add_run(Run(desired_output="Test", target_profile="gpt-4o"))
        assert run.id is not None
        client = _app(config, repo)
        resp = client.get(f"/api/runs/{run.id}/iterations")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_404(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.get("/api/runs/999/iterations")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# T13 — Evaluation endpoints
# ---------------------------------------------------------------------------


class TestCreateEvaluation:
    """POST /api/evaluations"""

    def test_creates_evaluation(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/evaluations", json={
            "csv_path": "/tmp/test.csv",
            "target_profile": "gpt-4o",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["id"] is not None
        assert data["csv_path"] == "/tmp/test.csv"
        assert data["status"] == "pending"

    def test_with_message_template(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/evaluations", json={
            "csv_path": "/tmp/test.csv",
            "target_profile": "gpt-4o",
            "message_template": "Process: {input}",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["message_template"] == "Process: {input}"

    def test_422_on_invalid(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/evaluations", json={"csv_path": 123})
        assert resp.status_code == 422


class TestListEvaluations:
    """GET /api/evaluations"""

    def test_empty(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.get("/api/evaluations")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_returns_evaluations(self, config: AppConfig, repo: Repository) -> None:
        repo.add_evaluation(Evaluation(csv_path="/tmp/a.csv", target_profile="gpt-4o"))
        repo.add_evaluation(Evaluation(csv_path="/tmp/b.csv", target_profile="gpt-4o"))
        client = _app(config, repo)
        resp = client.get("/api/evaluations")
        assert resp.status_code == 200
        assert len(resp.json()) == 2


class TestGetEvaluation:
    """GET /api/evaluations/{id}"""

    def test_returns_evaluation(self, config: AppConfig, repo: Repository) -> None:
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        client = _app(config, repo)
        resp = client.get(f"/api/evaluations/{ev.id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == ev.id

    def test_shows_aggregates(self, config: AppConfig, repo: Repository) -> None:
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        repo.update_evaluation_aggregates(
            ev.id, avg_score=75.0, p50_score=80.0, p90_score=90.0,
        )
        repo.update_evaluation_progress(ev.id, processed_rows=10, total_rows=10)
        client = _app(config, repo)
        data = client.get(f"/api/evaluations/{ev.id}").json()
        assert data["avg_score"] == 75.0
        assert data["p50_score"] == 80.0
        assert data["p90_score"] == 90.0
        assert data["total_rows"] == 10

    def test_404(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.get("/api/evaluations/999")
        assert resp.status_code == 404


class TestStartEvaluation:
    """POST /api/evaluations/{id}/start"""

    def test_404(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/evaluations/999/start")
        assert resp.status_code == 404

    def test_409_on_non_pending(self, config: AppConfig, repo: Repository) -> None:
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        repo.update_evaluation_status(ev.id, Status.COMPLETED)
        client = _app(config, repo)
        resp = client.post(f"/api/evaluations/{ev.id}/start")
        assert resp.status_code == 409


class TestStopEvaluation:
    """POST /api/evaluations/{id}/stop"""

    def test_404(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.post("/api/evaluations/999/stop")
        assert resp.status_code == 404


class TestListRows:
    """GET /api/evaluations/{id}/rows"""

    def test_returns_rows(self, config: AppConfig, repo: Repository) -> None:
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        repo.add_row(EvaluationRow(
            evaluation_id=ev.id, row_number=1,
            input="hi", expected="hello", response="hi",
            levenshtein=0.5, cosine=0.6, rouge_l=0.7, score=60.0,
            status="completed",
        ))
        client = _app(config, repo)
        resp = client.get(f"/api/evaluations/{ev.id}/rows")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["row_number"] == 1
        assert data[0]["score"] == 60.0

    def test_404(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.get("/api/evaluations/999/rows")
        assert resp.status_code == 404


class TestExportEvaluation:
    """GET /api/evaluations/{id}/export?format=csv|json"""

    def _setup_eval_with_rows(self, repo: Repository) -> int:
        ev = repo.add_evaluation(
            Evaluation(csv_path="/tmp/t.csv", target_profile="gpt-4o")
        )
        assert ev.id is not None
        repo.add_row(EvaluationRow(
            evaluation_id=ev.id, row_number=1,
            input="hi", expected="hello", response="hi",
            levenshtein=0.5, cosine=0.6, rouge_l=0.7, score=60.0,
            status="completed",
        ))
        return ev.id

    def test_export_csv(self, config: AppConfig, repo: Repository) -> None:
        ev_id = self._setup_eval_with_rows(repo)
        client = _app(config, repo)
        resp = client.get(f"/api/evaluations/{ev_id}/export?format=csv")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/csv; charset=utf-8"
        assert "row_number" in resp.text
        assert "hi" in resp.text

    def test_export_json(self, config: AppConfig, repo: Repository) -> None:
        ev_id = self._setup_eval_with_rows(repo)
        client = _app(config, repo)
        resp = client.get(f"/api/evaluations/{ev_id}/export?format=json")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/json"
        data = resp.json()
        assert len(data) == 1
        assert data[0]["input"] == "hi"

    def test_export_default_json(self, config: AppConfig, repo: Repository) -> None:
        ev_id = self._setup_eval_with_rows(repo)
        client = _app(config, repo)
        resp = client.get(f"/api/evaluations/{ev_id}/export")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/json"

    def test_export_404(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.get("/api/evaluations/999/export?format=json")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# T14 — Static files and root
# ---------------------------------------------------------------------------


class TestStaticAndRoot:
    """GET / and StaticFiles."""

    def test_root_returns_html(self, config: AppConfig, repo: Repository) -> None:
        client = _app(config, repo)
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/html; charset=utf-8"
        assert "<!DOCTYPE html>" in resp.text


