"""Run state machine — transition validation and stop-decision logic.

Provides pure, testable helper functions for the run lifecycle:

- ``should_stop`` — decides whether to stop based on score/iteration limits.
- ``validate_transition`` — checks whether a status transition is legal.
- ``TRANSITIONS`` — the canonical transition table (source → set[target]).
"""

from __future__ import annotations

from prompt_wizard.models import Status

# ---------------------------------------------------------------------------
# Transition table
# ---------------------------------------------------------------------------

TRANSITIONS: dict[Status, set[Status]] = {
    Status.PENDING: {Status.RUNNING, Status.STOPPED},
    Status.RUNNING: {Status.COMPLETED, Status.FAILED, Status.STOPPED, Status.RUNNING},
    Status.COMPLETED: {Status.COMPLETED},  # idempotent
    Status.FAILED: {Status.FAILED},  # idempotent
    Status.STOPPED: {Status.RUNNING, Status.STOPPED},  # resume allowed
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def should_stop(
    score: float,
    target: float,
    iteration: int,
    max_iter: int,
) -> bool:
    """Decide whether the run should stop.

    The run stops when *score* reaches or exceeds *target*, **or**
    when *iteration* reaches or exceeds *max_iter*.

    Args:
        score: Current iteration score (0–100).
        target: Target score threshold.
        iteration: Current 1-based iteration number.
        max_iter: Maximum allowed iterations.

    Returns:
        ``True`` if the stop condition is met.
    """
    return score >= target or iteration >= max_iter


def validate_transition(current: Status, next_status: Status) -> None:
    """Validate a status transition.

    Args:
        current: The current status.
        next_status: The desired new status.

    Raises:
        ValueError: If the transition is not allowed by the state machine.
    """
    allowed = TRANSITIONS.get(current, set())
    if next_status not in allowed:
        raise ValueError(
            f"Invalid transition: {current.value!r} → {next_status.value!r}. "
            f"Allowed targets from {current.value!r}: "
            f"{sorted(s.value for s in allowed) or '<none>'}"
        )