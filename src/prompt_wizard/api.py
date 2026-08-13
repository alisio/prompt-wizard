"""FastAPI application for Prompt Wizard.

Provides REST API endpoints for runs and evaluations, serves the SPA
frontend, and delegates background execution to the synchronous engine.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from prompt_wizard.config import AppConfig, RunOverrides, apply_overrides
from prompt_wizard.embedder import DeterministicEmbedder, Embedder
from prompt_wizard.engine.batch import run_evaluation
from prompt_wizard.engine.orchestrator import validate_transition
from prompt_wizard.engine.runner import run_prompt_wizard
from prompt_wizard.llm_client import LLMRegistryProto
from prompt_wizard.models import Evaluation, Run, Snapshot, Status
from prompt_wizard.notifier import NoopNotifier
from prompt_wizard.parsers import export_csv, export_json
from prompt_wizard.repository import Repository

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic request schemas
# ---------------------------------------------------------------------------


class CreateRunRequest(BaseModel):
    """Request body for POST /api/runs."""

    desired_output: str = Field(min_length=1, max_length=5000)
    context_input: str | None = None
    target_profile: str | None = None
    implementer_profile: str | None = None
    reviewer_profile: str | None = None
    target_score: int | None = None
    max_iterations: int | None = None


class CreateEvaluationRequest(BaseModel):
    """Request body for POST /api/evaluations."""

    csv_path: str = Field(min_length=1, max_length=2000)
    target_profile: str = Field(min_length=1, max_length=200)
    implementer_profile: str | None = None
    reviewer_profile: str | None = None
    message_template: str | None = None


# ---------------------------------------------------------------------------
# Background task tracking (thread-safe)
# ---------------------------------------------------------------------------

_run_threads: dict[int, threading.Thread] = {}
_run_locks: dict[int, threading.Lock] = {}

_eval_threads: dict[int, threading.Thread] = {}
_eval_locks: dict[int, threading.Lock] = {}


def _get_lock(d: dict[int, threading.Lock], key: int) -> threading.Lock:
    if key not in d:
        d[key] = threading.Lock()
    return d[key]


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    config: AppConfig,
    repository: Repository,
    llm_registry: LLMRegistryProto,
    embedder: Embedder | None = None,
) -> FastAPI:
    """Create a configured FastAPI application.

    Args:
        config: Application configuration.
        repository: Data repository.
        llm_registry: LLM registry providing a client per role.
        embedder: Embedder instance (default: DeterministicEmbedder).

    Returns:
        Configured FastAPI application.
    """
    app = FastAPI(title="Prompt Wizard")
    _embedder = embedder or DeterministicEmbedder()

    # Store dependencies in app.state
    app.state.config = config
    app.state.repo = repository
    app.state.llm_registry = llm_registry
    app.state.embedder = _embedder

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def _run_to_dict(run: Run) -> dict[str, Any]:
        return {
            "id": run.id,
            "status": run.status.value if isinstance(run.status, Status) else run.status,
            "desired_output": run.desired_output,
            "context_input": run.context_input,
            "target_profile": run.target_profile,
            "implementer_profile": run.implementer_profile,
            "reviewer_profile": run.reviewer_profile,
            "max_iterations": run.max_iterations,
            "target_score": run.target_score,
            "max_failed_iterations": run.max_failed_iterations,
            "tie_break": run.tie_break,
            "best_prompt": run.best_prompt,
            "best_score": run.best_score,
            "created_at": run.created_at.isoformat() if run.created_at else None,
        }

    def _evaluation_to_dict(ev: Evaluation) -> dict[str, Any]:
        return {
            "id": ev.id,
            "status": ev.status.value if isinstance(ev.status, Status) else ev.status,
            "csv_path": ev.csv_path,
            "target_profile": ev.target_profile,
            "implementer_profile": ev.implementer_profile,
            "reviewer_profile": ev.reviewer_profile,
            "message_template": ev.message_template,
            "avg_score": ev.avg_score,
            "p50_score": ev.p50_score,
            "p90_score": ev.p90_score,
            "total_rows": ev.total_rows,
            "processed_rows": ev.processed_rows,
            "created_at": ev.created_at.isoformat() if ev.created_at else None,
        }

    # ------------------------------------------------------------------
    # Run endpoints
    # ------------------------------------------------------------------

    @app.post("/api/runs", status_code=201)
    def create_run(payload: CreateRunRequest) -> dict[str, Any]:
        repo: Repository = app.state.repo
        cfg: AppConfig = app.state.config

        profile = payload.target_profile or "gpt-4o"
        target = payload.target_score or cfg.run_defaults.target_score
        max_iter = payload.max_iterations or cfg.run_defaults.max_iterations

        run = Run(
            desired_output=payload.desired_output,
            context_input=payload.context_input,
            target_profile=profile,
            implementer_profile=payload.implementer_profile,
            reviewer_profile=payload.reviewer_profile,
            target_score=target,
            max_iterations=max_iter,
        )
        saved = repo.add_run(run)
        assert saved.id is not None

        # Save config snapshot
        overrides = RunOverrides(target_score=target, max_iterations=max_iter)
        snapshot_cfg = apply_overrides(cfg, overrides)
        snap_config = json.dumps({
            "target_score": snapshot_cfg.run_defaults.target_score,
            "max_iterations": snapshot_cfg.run_defaults.max_iterations,
            "max_failed_iterations": snapshot_cfg.run_defaults.max_failed_iterations,
            "tie_break": snapshot_cfg.run_defaults.tie_break,
            "reviewer_samples": snapshot_cfg.reviewer.samples,
            "reviewer_temperature": snapshot_cfg.reviewer.temperature,
            "implementer_max_retries": snapshot_cfg.implementer.max_retries,
            "provider_max_retries": snapshot_cfg.provider.max_retries,
        })
        repo.save_snapshot(Snapshot(run_id=saved.id, config=snap_config))

        return _run_to_dict(saved)

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        repo: Repository = app.state.repo
        return [_run_to_dict(r) for r in repo.list_runs()]

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: int) -> dict[str, Any]:
        repo: Repository = app.state.repo
        run = repo.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return _run_to_dict(run)

    @app.post("/api/runs/{run_id}/start", status_code=202)
    def start_run(run_id: int) -> dict[str, str]:
        repo: Repository = app.state.repo
        cfg: AppConfig = app.state.config
        llm_registry: LLMRegistryProto = app.state.llm_registry

        lock = _get_lock(_run_locks, run_id)
        with lock:
            run = repo.get_run(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")

            try:
                validate_transition(run.status, Status.RUNNING)
            except ValueError:
                raise HTTPException(
                    status_code=409,
                    detail=f"Run status is {run.status.value}, cannot start",
                )

            # M1: Prevent double-start of the same run
            if run_id in _run_threads and _run_threads[run_id].is_alive():
                raise HTTPException(
                    status_code=409,
                    detail="Run already in progress",
                )

            repo.update_run_status(run_id, Status.RUNNING)

            def _bg_run() -> None:
                try:
                    run_prompt_wizard(
                        run_id=run_id,
                        config=cfg,
                        repo=repo,
                        llm_registry=llm_registry,
                        notifier=NoopNotifier(),
                    )
                except Exception:
                    logger.exception("Background run %d failed", run_id)
                    try:
                        repo.update_run_status(run_id, Status.FAILED)
                    except Exception:
                        logger.exception(
                            "Failed to mark run %d as FAILED", run_id,
                        )
                finally:
                    _run_threads.pop(run_id, None)
                    _run_locks.pop(run_id, None)

            t = threading.Thread(target=_bg_run, daemon=True)
            _run_threads[run_id] = t
            t.start()

        return {"status": "started"}

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: int) -> dict[str, Any]:
        repo: Repository = app.state.repo
        run = repo.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")

        # M3: validate transition; if invalid (e.g. COMPLETED→STOPPED),
        # return current status as no-op (200)
        try:
            validate_transition(run.status, Status.STOPPED)
        except ValueError:
            return {"status": run.status.value if isinstance(run.status, Status) else run.status}

        repo.update_run_status(run_id, Status.STOPPED)
        return {"status": "stopped"}

    @app.get("/api/runs/{run_id}/iterations")
    def list_iterations(run_id: int) -> list[dict[str, Any]]:
        repo: Repository = app.state.repo
        run = repo.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        iters = repo.list_iterations(run_id)
        return [
            {
                "id": it.id,
                "number": it.number,
                "prompt": it.prompt,
                "actual_output": it.actual_output,
                "score": it.score,
                "feedback": it.feedback,
            }
            for it in iters
        ]

    # ------------------------------------------------------------------
    # Evaluation endpoints
    # ------------------------------------------------------------------

    @app.post("/api/evaluations", status_code=201)
    def create_evaluation(payload: CreateEvaluationRequest) -> dict[str, Any]:
        repo: Repository = app.state.repo
        ev = Evaluation(
            csv_path=payload.csv_path,
            target_profile=payload.target_profile,
            implementer_profile=payload.implementer_profile,
            reviewer_profile=payload.reviewer_profile,
            message_template=payload.message_template or "{input}",
        )
        saved = repo.add_evaluation(ev)
        return _evaluation_to_dict(saved)

    @app.get("/api/evaluations")
    def list_evaluations() -> list[dict[str, Any]]:
        repo: Repository = app.state.repo
        return [_evaluation_to_dict(ev) for ev in repo.list_evaluations()]

    @app.get("/api/evaluations/{evaluation_id}")
    def get_evaluation(evaluation_id: int) -> dict[str, Any]:
        repo: Repository = app.state.repo
        ev = repo.get_evaluation(evaluation_id)
        if ev is None:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        return _evaluation_to_dict(ev)

    @app.post("/api/evaluations/{evaluation_id}/start", status_code=202)
    def start_evaluation(evaluation_id: int) -> dict[str, str]:
        repo: Repository = app.state.repo
        cfg: AppConfig = app.state.config
        llm_registry: LLMRegistryProto = app.state.llm_registry
        embedder: Embedder = app.state.embedder

        lock = _get_lock(_eval_locks, evaluation_id)
        with lock:
            ev = repo.get_evaluation(evaluation_id)
            if ev is None:
                raise HTTPException(status_code=404, detail="Evaluation not found")

            try:
                validate_transition(ev.status, Status.RUNNING)
            except ValueError:
                raise HTTPException(
                    status_code=409,
                    detail=f"Evaluation status is {ev.status.value}, cannot start",
                )

            # M1: Prevent double-start
            if evaluation_id in _eval_threads and _eval_threads[evaluation_id].is_alive():
                raise HTTPException(
                    status_code=409,
                    detail="Evaluation already in progress",
                )

            repo.update_evaluation_status(evaluation_id, Status.RUNNING)

            def _bg_eval() -> None:
                try:
                    run_evaluation(
                        evaluation_id=evaluation_id,
                        config=cfg,
                        repo=repo,
                        llm_registry=llm_registry,
                        embedder=embedder,
                    )
                except Exception:
                    logger.exception(
                        "Background evaluation %d failed", evaluation_id,
                    )
                    try:
                        repo.update_evaluation_status(evaluation_id, Status.FAILED)
                    except Exception:
                        logger.exception(
                            "Failed to mark evaluation %d as FAILED",
                            evaluation_id,
                        )
                finally:
                    _eval_threads.pop(evaluation_id, None)
                    _eval_locks.pop(evaluation_id, None)

            t = threading.Thread(target=_bg_eval, daemon=True)
            _eval_threads[evaluation_id] = t
            t.start()

        return {"status": "started"}

    @app.post("/api/evaluations/{evaluation_id}/stop")
    def stop_evaluation(evaluation_id: int) -> dict[str, str]:
        repo: Repository = app.state.repo
        ev = repo.get_evaluation(evaluation_id)
        if ev is None:
            raise HTTPException(status_code=404, detail="Evaluation not found")

        # M3: validate transition; if invalid, return current status as no-op
        try:
            validate_transition(ev.status, Status.STOPPED)
        except ValueError:
            return {"status": ev.status.value if isinstance(ev.status, Status) else ev.status}

        repo.update_evaluation_status(evaluation_id, Status.STOPPED)
        return {"status": "stopped"}

    @app.get("/api/evaluations/{evaluation_id}/rows")
    def list_rows(evaluation_id: int) -> list[dict[str, Any]]:
        repo: Repository = app.state.repo
        ev = repo.get_evaluation(evaluation_id)
        if ev is None:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        rows = repo.list_rows(evaluation_id)
        return [
            {
                "id": r.id,
                "row_number": r.row_number,
                "input": r.input,
                "expected": r.expected,
                "response": r.response,
                "levenshtein": r.levenshtein,
                "cosine": r.cosine,
                "rouge_l": r.rouge_l,
                "score": r.score,
                "status": r.status,
                "feedback": r.feedback,
            }
            for r in rows
        ]

    @app.get("/api/evaluations/{evaluation_id}/export")
    def export_evaluation(
        evaluation_id: int,
        format: str = Query("json", pattern="^(csv|json)$"),
    ) -> Response:
        repo: Repository = app.state.repo
        ev = repo.get_evaluation(evaluation_id)
        if ev is None:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        rows = repo.list_rows(evaluation_id)
        row_dicts = [
            {
                "row_number": r.row_number,
                "input": r.input,
                "expected": r.expected,
                "response": r.response,
                "levenshtein": r.levenshtein,
                "cosine": r.cosine,
                "rouge_l": r.rouge_l,
                "score": r.score,
                "status": r.status,
            }
            for r in rows
        ]
        if format == "csv":
            content = export_csv(row_dicts)
            return PlainTextResponse(
                content=content,
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": "attachment; filename=export.csv"},
            )
        content = export_json(row_dicts)
        return Response(
            content=content,
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=export.json"},
        )

    # ------------------------------------------------------------------
    # Static files
    # ------------------------------------------------------------------

    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(static_dir / "index.html"))

    return app