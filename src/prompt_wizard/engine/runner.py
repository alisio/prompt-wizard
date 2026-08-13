"""Run execution loop — cycles implementer + reviewer until stop condition.

Runs are executed synchronously (or in a threadpool when called from an
async context).  Each iteration:
1. Implementer generates a candidate prompt.
2. LLM target is called to produce actual output (optional).
3. Reviewer scores the prompt.
4. If stop condition is met, the run is marked completed.
5. If the run was manually stopped, the loop exits.
"""

from __future__ import annotations

import logging

from prompt_wizard.config import AppConfig
from prompt_wizard.engine.agents import (
    _best_iteration,
    coletar_scores,
    implementar_prompt,
)
from prompt_wizard.engine.orchestrator import should_stop, validate_transition
from prompt_wizard.llm_client import LLMRegistryProto, Message
from prompt_wizard.models import Iteration, Status
from prompt_wizard.notifier import NoopNotifier, Notifier
from prompt_wizard.repository import Repository

logger = logging.getLogger(__name__)


def run_prompt_wizard(
    run_id: int,
    config: AppConfig,
    repo: Repository,
    llm_registry: LLMRegistryProto,
    notifier: Notifier | None = None,
) -> None:
    """Execute a prompt-wizard run in the foreground (blocking).

    The run must exist in *repo* with ``status == PENDING``.
    The function loops through iterations until a stop condition is met.

    Args:
        run_id: ID of the run to execute.
        config: Application configuration snapshot.
        repo: Repository for persistence.
        llm_registry: LLM registry providing a client per role.
        notifier: Lifecycle notifier (default ``NoopNotifier``).

    Raises:
        ValueError: If *run_id* does not exist in *repo*.
    """
    run = repo.get_run(run_id)
    if run is None:
        raise ValueError(f"Run {run_id} not found")

    notifier = notifier or NoopNotifier()

    target = run.target_score
    max_iter = run.max_iterations
    max_failed = run.max_failed_iterations
    tie_break = run.tie_break

    # Transition to running
    validate_transition(run.status, Status.RUNNING)
    repo.update_run_status(run_id, Status.RUNNING)
    run.status = Status.RUNNING  # keep local in sync

    failed_count = 0

    for iteration_num in range(1, max_iter + 1):
        # Check for manual stop before each iteration
        current = repo.get_run(run_id)
        if current is None:
            logger.warning("Run %d deleted during execution", run_id)
            return
        if current.status == Status.STOPPED:
            logger.info("Run %d was manually stopped", run_id)
            _finalize_run(repo, run_id, tie_break)
            return

        # --- Implementer ---
        logger.info("Run %d: iteration %d/%d — implementer", run_id, iteration_num, max_iter)
        try:
            prompt = implementar_prompt(
                llm=llm_registry.for_role("implementer"),
                profile=run.implementer_profile or None,
                desired_output=run.desired_output,
                context_input=run.context_input,
                feedback_anterior=_get_last_feedback(repo, run_id),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Run %d: iteration %d implementer failed: %s",
                run_id, iteration_num, exc,
            )
            _persist_failed_iteration(repo, run_id, iteration_num, str(exc))
            failed_count += 1
            if failed_count >= max_failed:
                logger.warning(
                    "Run %d: aborting after %d failed iterations",
                    run_id, failed_count,
                )
                repo.update_run_status(run_id, Status.FAILED)
                notifier.notify(run_id, "run_failed", {"reason": "max_failed_iterations"})
                return
            continue

        # --- Execute prompt on target ---
        actual_output: str | None = None
        try:
            actual_output = llm_registry.for_role("target").complete(
                profile=run.target_profile or None,
                messages=[Message(role="system", content=prompt)],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Run %d: iteration %d target execution failed: %s",
                run_id, iteration_num, exc,
            )

        # --- Reviewer ---
        score: float | None = None
        feedback: str | None = None
        try:
            score, feedback = coletar_scores(
                llm=llm_registry.for_role("reviewer"),
                profile=run.reviewer_profile or None,
                prompt=prompt,
                desired_output=run.desired_output,
                context_input=run.context_input,
                samples=config.reviewer.samples,
                temperature=config.reviewer.temperature,
                max_retries_per_sample=config.reviewer.max_retries_per_sample,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Run %d: iteration %d reviewer failed: %s",
                run_id, iteration_num, exc,
            )

        # --- Check reviewer failure ---
        if score is None:
            failed_count += 1
            if failed_count >= max_failed:
                logger.warning(
                    "Run %d: aborting after %d failed iterations",
                    run_id, failed_count,
                )
                _finalize_run(repo, run_id, tie_break)
                repo.update_run_status(run_id, Status.FAILED)
                notifier.notify(run_id, "run_failed", {"reason": "max_failed_iterations"})
                return

        # --- Persist iteration ---
        _ = repo.add_iteration(Iteration(
            run_id=run_id,
            number=iteration_num,
            prompt=prompt,
            actual_output=actual_output,
            score=score,
            feedback=feedback,
        ))
        notifier.notify(run_id, "iteration_completed")

        # --- Stop check ---
        if score is not None and should_stop(
            score=score, target=float(target),
            iteration=iteration_num, max_iter=max_iter,
        ):
            logger.info(
                "Run %d: stop at iteration %d (score=%.1f, target=%d)",
                run_id, iteration_num, score, target,
            )
            _finalize_run(repo, run_id, tie_break)
            repo.update_run_status(run_id, Status.COMPLETED)
            notifier.notify(run_id, "run_completed")
            return

    # Ran out of iterations without reaching target
    _finalize_run(repo, run_id, tie_break)
    repo.update_run_status(run_id, Status.COMPLETED)
    notifier.notify(run_id, "run_completed")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_last_feedback(repo: Repository, run_id: int) -> str | None:
    """Get the feedback from the last iteration, if any."""
    iters = repo.list_iterations(run_id)
    if not iters:
        return None
    return iters[-1].feedback


def _persist_failed_iteration(
    repo: Repository, run_id: int, number: int, error: str,
) -> None:
    """Persist a failed iteration with a placeholder prompt."""
    repo.add_iteration(Iteration(
        run_id=run_id,
        number=number,
        prompt=f"<failed: {error}>",
    ))


def _finalize_run(repo: Repository, run_id: int, tie_break: str) -> None:
    """Update best_prompt and best_score on the run."""
    iters = repo.list_iterations(run_id)
    best = _best_iteration(iters, tie_break=tie_break)
    if best is not None and best.score is not None and best.prompt is not None:
        repo.update_run_best(run_id, best_prompt=best.prompt, best_score=best.score)