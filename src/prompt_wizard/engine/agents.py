"""Engine agents — implementer, reviewer (N-sample scoring), best-iteration selection.

All functions accept a seam-injectable ``LLMClient`` for testability.
"""

from __future__ import annotations

import logging
import statistics
from typing import Any, cast

from prompt_wizard.llm_client import LLMClient, Message
from prompt_wizard.models import Iteration
from prompt_wizard.parsers import parse_implementer_output, parse_reviewer_output

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Implementer
# ---------------------------------------------------------------------------


def implementar_prompt(
    llm: LLMClient,
    profile: str | None,
    desired_output: str,
    context_input: str | None,
    feedback_anterior: str | None,
) -> str:
    """Generate a candidate prompt via the implementer LLM.

    Builds a system-prompt describing the task and calls *llm* to
    produce a candidate prompt.  Previous iteration feedback is
    included when available.

    Args:
        llm: LLM client for completions.
        profile: Model profile (e.g. ``"gpt-4o"``), or ``None`` to use
            the client's default model.
        desired_output: Description of what the prompt should achieve.
        context_input: Optional user/context description.
        feedback_anterior: Feedback from the previous iteration (if any).

    Returns:
        The candidate prompt string.
    """
    messages: list[Message] = [
        Message(
            role="system",
            content=(
                "You are an expert prompt engineer. "
                "Generate a system prompt that achieves the desired output. "
                "Output valid JSON with a single key 'prompt' containing the prompt text."
            ),
        ),
        Message(
            role="user",
            content=f"Desired output: {desired_output}",
        ),
    ]

    if context_input:
        messages.append(
            Message(role="user", content=f"Context: {context_input}")
        )

    if feedback_anterior:
        messages.append(
            Message(
                role="user",
                content=(
                    f"Previous iteration feedback to address: {feedback_anterior}"
                ),
            )
        )

    raw = llm.complete(profile=profile, messages=messages)
    result = parse_implementer_output(raw)
    return result["prompt"]


# ---------------------------------------------------------------------------
# Reviewer (N-sample scoring)
# ---------------------------------------------------------------------------


def _call_reviewer(
    llm: LLMClient,
    profile: str | None,
    prompt: str,
    desired_output: str,
    context_input: str | None,
    temperature: float,
    max_retries: int,
) -> dict[str, Any] | None:
    """Call the reviewer once and return parsed ``{score, feedback}``.

    Retries up to *max_retries* times on failure.  Returns ``None``
    if all attempts fail.
    """
    messages: list[Message] = [
        Message(
            role="system",
            content=(
                "You are an expert prompt evaluator. "
                "Score the given prompt on a scale of 0-100 based on how well "
                "it achieves the desired output. "
                "Output valid JSON with keys 'score' (int 0-100) and 'feedback' (string)."
            ),
        ),
        Message(
            role="user",
            content=f"Prompt: {prompt}",
        ),
        Message(
            role="user",
            content=f"Desired output: {desired_output}",
        ),
    ]

    if context_input:
        messages.append(
            Message(role="user", content=f"Context: {context_input}")
        )

    for attempt in range(max_retries + 1):
        try:
            raw = llm.complete(profile=profile, messages=messages)
            return parse_reviewer_output(raw)
        except Exception:  # noqa: BLE001
            if attempt == max_retries:
                return None
            logger.debug("Reviewer attempt %d failed, retrying", attempt + 1)

    return None


def coletar_scores(
    llm: LLMClient,
    profile: str | None,
    prompt: str,
    desired_output: str,
    context_input: str | None,
    samples: int,
    temperature: float,
    max_retries_per_sample: int,
) -> tuple[float | None, str | None]:
    """Collect *samples* reviewer scores and compute the aggregate result.

    The aggregate score is the **median** of all successful samples.
    The feedback is taken from the sample whose score equals the median;
    if multiple samples share the median, their feedbacks are concatenated
    (unique entries only).

    If **all** samples fail, returns ``(None, None)`` — the caller
    should mark the iteration as failed but **not** abort the run.

    Args:
        llm: LLM client.
        profile: Model profile, or ``None`` to use the client's default model.
        prompt: Candidate prompt to evaluate.
        desired_output: What the prompt should achieve.
        context_input: Optional context.
        samples: Number of scoring samples.
        temperature: Temperature for reviewer calls (unused by some clients).
        max_retries_per_sample: Max retries per individual sample.

    Returns:
        ``(median_score, composite_feedback)`` or ``(None, None)`` on total failure.
    """
    results: list[dict[str, Any]] = []

    for i in range(samples):
        result = _call_reviewer(
            llm=llm,
            profile=profile,
            prompt=prompt,
            desired_output=desired_output,
            context_input=context_input,
            temperature=temperature,
            max_retries=max_retries_per_sample,
        )
        if result is not None:
            results.append(result)

    if not results:
        logger.warning("All %d reviewer samples failed", samples)
        return (None, None)

    if len(results) < samples:
        logger.warning(
            "Only %d/%d reviewer samples succeeded; using partial results",
            len(results),
            samples,
        )

    # Median score
    scores = [r["score"] for r in results]
    score_mediana = statistics.median(scores)

    # Collect unique feedbacks from samples whose score == median
    median_feedbacks: list[str] = []
    seen: set[str] = set()
    for r in results:
        if r["score"] == score_mediana:
            fb = r.get("feedback", "")
            if fb and fb not in seen:
                median_feedbacks.append(fb)
                seen.add(fb)

    # S2 fix: for even N, when no sample has exact median score,
    # select the 1-2 middle samples (after sorting) and use their feedbacks
    if not median_feedbacks:
        sorted_results = sorted(results, key=lambda r: r["score"])
        mid = len(sorted_results) // 2
        if len(sorted_results) % 2 == 0:
            candidates = [sorted_results[mid - 1], sorted_results[mid]]
        else:
            candidates = [sorted_results[mid]]
        for r in candidates:
            fb = r.get("feedback", "")
            if fb and fb not in seen:
                median_feedbacks.append(fb)
                seen.add(fb)

    feedback_composto = " | ".join(median_feedbacks) if median_feedbacks else None
    return (score_mediana, feedback_composto)


# ---------------------------------------------------------------------------
# Best-iteration selection
# ---------------------------------------------------------------------------


def _best_iteration(
    iteracoes: list[Iteration],
    tie_break: str = "oldest",
) -> Iteration | None:
    """Select the best iteration from a list.

    The best iteration is the one with the highest ``score``.
    Ties are broken according to *tie_break*:

    - ``"oldest"`` — pick the iteration with the lowest number (earliest).
    - ``"newest"`` — pick the iteration with the highest number (latest).

    Iterations with ``None`` scores are ignored.

    Args:
        iteracoes: List of iterations to compare.
        tie_break: Tie-breaking strategy.

    Returns:
        The best iteration, or ``None`` if the list is empty.
    """
    scored: list[Iteration] = [it for it in iteracoes if it.score is not None]
    if not scored:
        return None

    # Sort by score descending, then by number according to tie_break
    # "oldest" → lower number wins (ascending), "newest" → higher number wins (descending)
    # Scores are guaranteed non-None after the filter above
    if tie_break == "newest":
        scored.sort(key=lambda it: (-cast(float, it.score), -it.number))
    else:
        scored.sort(key=lambda it: (-cast(float, it.score), it.number))
    return scored[0]