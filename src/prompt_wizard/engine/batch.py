"""Batch evaluation engine — processes CSV rows through an LLM and computes metrics.

Each row of a CSV file is sent to the LLM, the response is compared
against the expected output using Levenshtein ratio, cosine similarity,
and ROUGE-L, and the composite score is stored.
"""

from __future__ import annotations

import logging
import math
import statistics
from pathlib import Path

from prompt_wizard.config import AppConfig
from prompt_wizard.embedder import Embedder
from prompt_wizard.engine.orchestrator import validate_transition
from prompt_wizard.llm_client import LLMRegistryProto, Message
from prompt_wizard.metrics import (
    cosine_similarity,
    levenshtein_ratio,
    rouge_l,
    score_ponderado,
)
from prompt_wizard.models import EvaluationRow, Status
from prompt_wizard.parsers import read_expected_csv
from prompt_wizard.repository import Repository

logger = logging.getLogger(__name__)


def run_evaluation(
    evaluation_id: int,
    config: AppConfig,
    repo: Repository,
    llm_registry: LLMRegistryProto,
    embedder: Embedder,
) -> None:
    """Execute a batch CSV evaluation.

    Reads the CSV file referenced by the evaluation, processes each
    row through the LLM, computes similarity metrics, and persists
    the results.

    A single row failure does **not** abort the evaluation — the row
    is marked as ``"failed"`` with an empty response, and processing
    continues.

    Args:
        evaluation_id: ID of the evaluation in *repo*.
        config: Application configuration.
        repo: Repository for persistence.
        llm_registry: LLM registry providing a client per role.
        embedder: Embedder for cosine similarity.

    Raises:
        ValueError: If *evaluation_id* does not exist in *repo*.
    """
    ev = repo.get_evaluation(evaluation_id)
    if ev is None:
        raise ValueError(f"Evaluation {evaluation_id} not found")

    # Transition to running
    validate_transition(ev.status, Status.RUNNING)
    repo.update_evaluation_status(evaluation_id, Status.RUNNING)

    # Read CSV
    csv_path = Path(ev.csv_path)
    try:
        rows_data = read_expected_csv(str(csv_path))
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to read CSV %s: %s", csv_path, exc)
        repo.update_evaluation_status(evaluation_id, Status.FAILED)
        return

    total_rows = len(rows_data)
    repo.update_evaluation_progress(
        evaluation_id, processed_rows=0, total_rows=total_rows,
    )

    scores: list[float] = []
    template = ev.message_template or "{input}"

    for i, (input_text, expected) in enumerate(rows_data):
        # Build prompt from template
        prompt = template.replace("{input}", input_text)

        response: str | None = None
        status = "completed"
        feedback: str | None = None

        try:
            response = llm_registry.for_role("target").complete(
                profile=ev.target_profile or None,
                messages=[Message(role="user", content=prompt)],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Evaluation %d row %d failed: %s",
                evaluation_id, i + 1, exc,
            )
            status = "failed"
            response = ""  # empty response for failed rows
            feedback = str(exc)

        # Compute metrics
        levenshtein_val: float | None = None
        cosine_val: float | None = None
        rouge_val: float | None = None
        composite_score: float | None = None

        if status == "completed" and response is not None:
            levenshtein_val = levenshtein_ratio(expected, response)
            rouge_val = rouge_l(expected, response)

            try:
                emb_expected = embedder.embed(expected)
                emb_response = embedder.embed(response)
                cosine_val = cosine_similarity(emb_expected, emb_response)
            except Exception:  # noqa: BLE001
                cosine_val = 0.0

            try:
                composite_score = score_ponderado(
                    levenshtein=levenshtein_val,
                    cosine=cosine_val,
                    rouge_l=rouge_val,
                )
                scores.append(composite_score)
            except Exception:  # noqa: BLE001
                composite_score = 0.0

        # Persist row
        repo.add_row(EvaluationRow(
            evaluation_id=evaluation_id,
            row_number=i + 1,
            input=input_text,
            expected=expected,
            response=response or "",
            levenshtein=levenshtein_val,
            cosine=cosine_val,
            rouge_l=rouge_val,
            score=composite_score,
            status=status,
            feedback=feedback,
        ))

        # Update progress
        repo.update_evaluation_progress(
            evaluation_id, processed_rows=i + 1,
        )

    # Compute aggregates
    if scores:
        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        avg_score = sum(sorted_scores) / n
        p50_score = statistics.median(sorted_scores)
        # P90: 90th percentile, rounded up index
        p90_idx = max(0, min(n - 1, int(math.ceil(0.9 * n) - 1)))
        p90_score = sorted_scores[p90_idx]

        repo.update_evaluation_aggregates(
            evaluation_id,
            avg_score=avg_score,
            p50_score=p50_score,
            p90_score=p90_score,
        )

    # Mark completed
    repo.update_evaluation_status(evaluation_id, Status.COMPLETED)