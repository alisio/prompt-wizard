"""E2E tests for Prompt Wizard — full HTTP API flow with fake LLM.

Tests cover:
- Scenario A: create run → start → poll until completed → verify best_prompt.
- Scenario B: create evaluation with CSV → start → poll → rows → export.

Both scenarios use a fake LLM (no network), SQLite in a temp file,
and the real FastAPI app with background threads.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from prompt_wizard.api import (
    _eval_locks,
    _eval_threads,
    _run_locks,
    _run_threads,
    create_app,
)
from prompt_wizard.config import AppConfig, load_config
from prompt_wizard.embedder import DeterministicEmbedder, Embedder
from prompt_wizard.llm_client import LLMRegistryProto, Message
from prompt_wizard.models import Evaluation, Run, Status
from prompt_wizard.repository import Repository, SqliteRepository
from tests.conftest import FakeLLMRegistry

# ---------------------------------------------------------------------------
# Fake LLM — deterministic, no network
# ---------------------------------------------------------------------------


class FakeLLM:
    """Deterministic LLM that returns fixed responses based on caller role.

    Inspects message contents to distinguish implementer
    (``"prompt engineer"``), reviewer (``"prompt evaluator"``),
    and target-execution calls.
    """

    def complete(self, profile: str | None, messages: list[Message]) -> str:
        combined = " ".join(m.content.lower() for m in messages)

        if "prompt engineer" in combined:
            return '{"prompt": "You are a helpful assistant that generates text."}'

        if "prompt evaluator" in combined:
            return '{"score": 90, "feedback": "Candidate prompt is excellent."}'

        return "Output from target model."


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    """Path to a temporary SQLite database file."""
    return tmp_path / "e2e.db"


@pytest.fixture
def repo(tmp_db: Path) -> Repository:
    """File-based SQLite repository isolated per test."""
    return SqliteRepository(url=f"sqlite:///{tmp_db}", echo=False)


@pytest.fixture
def fake_llm() -> FakeLLM:
    """A fake LLM that never makes network calls."""
    return FakeLLM()


@pytest.fixture
def fake_llm_registry(fake_llm: FakeLLM) -> LLMRegistryProto:
    """A fake registry returning the same FakeLLM for every role."""
    return FakeLLMRegistry(fake_llm)


@pytest.fixture
def embedder() -> Embedder:
    """Deterministic embedder — no network."""
    return DeterministicEmbedder(dimension=8, seed=42)


@pytest.fixture
def cfg() -> AppConfig:
    """Load the example config and adjust for fast convergence."""
    cfg_path = Path(__file__).parent.parent / "src" / "prompt_wizard" / "config.example.yaml"
    return load_config(str(cfg_path))


# ---------------------------------------------------------------------------
# Global-state cleanup (module-level thread/lock dicts)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _cleanup_global_state() -> None:
    """Clear ALL module-level thread/lock state before each test.

    The ``api.py`` module keeps ``_run_threads``, ``_run_locks``,
    ``_eval_threads``, and ``_eval_locks`` as module-level dicts keyed
    by run/evaluation ID.  Since SQLite auto-increment starts from 1
    in every fresh database, a background thread from a previous test
    with the same numeric ID can trigger a false 409 "already in
    progress".  We clear all entries regardless of thread aliveness
    because each test creates its own repository with independent IDs.
    """
    _run_threads.clear()
    _run_locks.clear()
    _eval_threads.clear()
    _eval_locks.clear()


# ---------------------------------------------------------------------------
# Poll helpers
# ---------------------------------------------------------------------------


def _poll_run(repo: Repository, run_id: int, timeout: float = 5.0) -> Run:
    """Poll a run until terminal or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = repo.get_run(run_id)
        assert run is not None, f"Run {run_id} disappeared"
        if run.status in (Status.COMPLETED, Status.FAILED, Status.STOPPED):
            return run
        time.sleep(0.05)
    pytest.fail(f"Run {run_id} did not reach terminal status within {timeout}s")


def _poll_evaluation(repo: Repository, eval_id: int, timeout: float = 5.0) -> Evaluation:
    """Poll an evaluation until terminal or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ev = repo.get_evaluation(eval_id)
        assert ev is not None, f"Evaluation {eval_id} disappeared"
        if ev.status in (Status.COMPLETED, Status.FAILED, Status.STOPPED):
            return ev
        time.sleep(0.05)
    pytest.fail(f"Evaluation {eval_id} did not reach terminal status within {timeout}s")


# ---------------------------------------------------------------------------
# Scenario A — Run (implementer + reviewer loop)
# ---------------------------------------------------------------------------


class TestRunE2E:
    """End-to-end run: create → start → poll → verify results."""

    def test_full_run_completes_with_best_prompt(
        self,
        cfg: AppConfig,
        repo: Repository,
        fake_llm_registry: LLMRegistryProto,
        embedder: Embedder,
    ) -> None:
        """A run with target_score=50 should converge in 1 iteration."""
        client = TestClient(create_app(
            config=cfg,
            repository=repo,
            llm_registry=fake_llm_registry,
            embedder=embedder,
        ))

        # --- Create run -------------------------------------------------
        resp = client.post("/api/runs", json={
            "desired_output": "Generate a short story about a robot.",
            "context_input": "The story must be in Portuguese.",
            "target_profile": "target",
            "target_score": 50,
            "max_iterations": 3,
        })
        assert resp.status_code == 201, resp.text
        run_data = resp.json()
        run_id: int = run_data["id"]
        assert run_data["status"] == "pending"

        # --- Start run --------------------------------------------------
        resp = client.post(f"/api/runs/{run_id}/start")
        assert resp.status_code == 202, resp.text
        assert resp.json()["status"] == "started"

        # --- Poll until terminal ----------------------------------------
        run = _poll_run(repo, run_id)

        assert run.status == Status.COMPLETED, (
            f"Expected COMPLETED, got {run.status}"
        )
        assert run.best_prompt is not None and run.best_prompt.strip(), (
            f"best_prompt should be non-empty, got {run.best_prompt!r}"
        )
        assert run.best_score is not None, "best_score should be set"
        assert run.best_score >= 50, (
            f"best_score should be >= 50, got {run.best_score}"
        )

        # --- Verify iteration was persisted -----------------------------
        iters_resp = client.get(f"/api/runs/{run_id}/iterations")
        assert iters_resp.status_code == 200
        iters = iters_resp.json()
        assert len(iters) >= 1, "At least one iteration should exist"
        assert iters[0]["score"] == 90.0
        assert iters[0]["actual_output"] == "Output from target model."


# ---------------------------------------------------------------------------
# Scenario B — Evaluation (batch CSV processing)
# ---------------------------------------------------------------------------


class TestEvaluationE2E:
    """End-to-end evaluation: create → start → poll → rows → export."""

    @pytest.fixture
    def csv_path(self, tmp_path: Path) -> Path:
        """Write a temporary CSV with 2 rows."""
        path = tmp_path / "test_input.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["input", "expected"])
            writer.writerow(["Hello world", "Olá mundo"])
            writer.writerow(["How are you?", "Como vai você?"])
        return path

    def test_full_evaluation_completes(
        self,
        cfg: AppConfig,
        repo: Repository,
        fake_llm_registry: LLMRegistryProto,
        embedder: Embedder,
        csv_path: Path,
    ) -> None:
        """An evaluation with 2 rows should process all rows."""
        client = TestClient(create_app(
            config=cfg,
            repository=repo,
            llm_registry=fake_llm_registry,
            embedder=embedder,
        ))

        # --- Create evaluation ------------------------------------------
        resp = client.post("/api/evaluations", json={
            "csv_path": str(csv_path),
            "target_profile": "target",
            "message_template": "Translate to Portuguese: {input}",
        })
        assert resp.status_code == 201, resp.text
        eval_data = resp.json()
        eval_id: int = eval_data["id"]
        assert eval_data["status"] == "pending"

        # --- Start evaluation -------------------------------------------
        resp = client.post(f"/api/evaluations/{eval_id}/start")
        assert resp.status_code == 202, resp.text
        assert resp.json()["status"] == "started"

        # --- Poll until terminal ----------------------------------------
        ev = _poll_evaluation(repo, eval_id)

        assert ev.status == Status.COMPLETED, (
            f"Expected COMPLETED, got {ev.status}"
        )
        assert ev.total_rows == 2, f"Expected 2 total_rows, got {ev.total_rows}"
        assert ev.processed_rows == 2, (
            f"Expected 2 processed_rows, got {ev.processed_rows}"
        )
        assert ev.avg_score is not None, "avg_score should be set"
        assert ev.p50_score is not None, "p50_score should be set"

        # --- Verify rows ------------------------------------------------
        rows_resp = client.get(f"/api/evaluations/{eval_id}/rows")
        assert rows_resp.status_code == 200
        rows = rows_resp.json()
        assert len(rows) == 2, f"Expected 2 rows, got {len(rows)}"

        for i, row in enumerate(rows):
            assert row["row_number"] == i + 1
            assert row["score"] is not None, (
                f"Row {i + 1} score should not be None"
            )
            assert isinstance(row["score"], (int, float))
            assert row["response"] is not None and row["response"].strip(), (
                f"Row {i + 1} response should be non-empty"
            )
            assert row["status"] == "completed"

        # --- Export CSV --------------------------------------------------
        csv_resp = client.get(f"/api/evaluations/{eval_id}/export?format=csv")
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.headers["content-type"]
        csv_lines = csv_resp.text.strip().split("\n")
        assert len(csv_lines) == 3, (
            f"Expected 3 CSV lines (header + 2 rows), got {len(csv_lines)}"
        )
        assert "row_number" in csv_lines[0]
        assert "input" in csv_lines[0]

        # --- Export JSON ------------------------------------------------
        json_resp = client.get(f"/api/evaluations/{eval_id}/export?format=json")
        assert json_resp.status_code == 200
        assert "application/json" in json_resp.headers["content-type"]
        exported = json_resp.json()
        assert len(exported) == 2
        assert exported[0]["input"] == "Hello world"
        assert exported[1]["input"] == "How are you?"

    def test_evaluation_default_template(
        self,
        cfg: AppConfig,
        repo: Repository,
        fake_llm_registry: LLMRegistryProto,
        embedder: Embedder,
        tmp_path: Path,
    ) -> None:
        """Evaluation without message_template uses default '{input}'."""
        csv_path = tmp_path / "simple.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["input", "expected"])
            writer.writerow(["test", "TEST"])

        client = TestClient(create_app(
            config=cfg,
            repository=repo,
            llm_registry=fake_llm_registry,
            embedder=embedder,
        ))

        resp = client.post("/api/evaluations", json={
            "csv_path": str(csv_path),
            "target_profile": "target",
        })
        assert resp.status_code == 201
        eval_id = resp.json()["id"]

        resp = client.post(f"/api/evaluations/{eval_id}/start")
        assert resp.status_code == 202

        ev = _poll_evaluation(repo, eval_id)
        assert ev.status == Status.COMPLETED
        assert ev.total_rows == 1
        assert ev.processed_rows == 1