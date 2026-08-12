"""Tests for prompt_wizard.engine.orchestrator — state machine logic."""
from __future__ import annotations

import pytest

from prompt_wizard.engine.orchestrator import (
    TRANSITIONS,
    should_stop,
    validate_transition,
)
from prompt_wizard.models import Status

# ---------------------------------------------------------------------------
# should_stop
# ---------------------------------------------------------------------------


class TestShouldStop:
    """Decision function: should the run stop?"""

    def test_score_equals_target_stops(self) -> None:
        """score == target_score → True."""
        assert should_stop(score=85, target=85, iteration=1, max_iter=5) is True

    def test_score_exceeds_target_stops(self) -> None:
        """score > target_score → True."""
        assert should_stop(score=90, target=85, iteration=1, max_iter=5) is True

    def test_score_below_target_does_not_stop(self) -> None:
        """score < target_score → False (when iteration < max_iter)."""
        assert should_stop(score=70, target=85, iteration=1, max_iter=5) is False

    def test_iteration_equals_max_stops_even_below_target(self) -> None:
        """iter == max_iter → True regardless of score."""
        assert should_stop(score=50, target=85, iteration=5, max_iter=5) is True

    def test_iteration_exceeds_max_stops(self) -> None:
        """iter > max_iter → True."""
        assert should_stop(score=50, target=85, iteration=6, max_iter=5) is True

    def test_both_conditions(self) -> None:
        """Both satisfied at the same time → True."""
        assert should_stop(score=90, target=85, iteration=5, max_iter=5) is True

    def test_zero_iteration_no_stop(self) -> None:
        """At iteration 0 with max_iter > 0 → False."""
        assert should_stop(score=0, target=85, iteration=0, max_iter=5) is False


# ---------------------------------------------------------------------------
# validate_transition
# ---------------------------------------------------------------------------


class TestValidateTransition:
    """Valid and invalid status transitions."""

    def test_pending_to_running_valid(self) -> None:
        validate_transition(Status.PENDING, Status.RUNNING)

    def test_running_to_completed_valid(self) -> None:
        validate_transition(Status.RUNNING, Status.COMPLETED)

    def test_running_to_failed_valid(self) -> None:
        validate_transition(Status.RUNNING, Status.FAILED)

    def test_running_to_stopped_valid(self) -> None:
        validate_transition(Status.RUNNING, Status.STOPPED)

    def test_pending_to_stopped_valid(self) -> None:
        """pending can be stopped before starting."""
        validate_transition(Status.PENDING, Status.STOPPED)

    def test_completed_to_running_invalid(self) -> None:
        """completed → running is not allowed."""
        with pytest.raises(ValueError, match="Invalid transition"):
            validate_transition(Status.COMPLETED, Status.RUNNING)

    def test_failed_to_running_invalid(self) -> None:
        with pytest.raises(ValueError, match="Invalid transition"):
            validate_transition(Status.FAILED, Status.RUNNING)

    def test_stopped_to_completed_invalid(self) -> None:
        with pytest.raises(ValueError, match="Invalid transition"):
            validate_transition(Status.STOPPED, Status.COMPLETED)

    def test_pending_to_completed_invalid(self) -> None:
        """Cannot skip RUNNING."""
        with pytest.raises(ValueError, match="Invalid transition"):
            validate_transition(Status.PENDING, Status.COMPLETED)

    def test_stop_is_idempotent(self) -> None:
        """Stopping an already-stopped entity is not an error."""
        # These transitions should not raise for "idempotent stop"
        validate_transition(Status.STOPPED, Status.STOPPED)

    def test_completed_to_completed_is_idempotent(self) -> None:
        """Setting to same terminal state is allowed."""
        validate_transition(Status.COMPLETED, Status.COMPLETED)

    def test_failed_to_failed_is_idempotent(self) -> None:
        validate_transition(Status.FAILED, Status.FAILED)

    def test_transitions_table_contains_all_states(self) -> None:
        """Every Status appears at least once as a source in TRANSITIONS."""
        for st in Status:
            assert st in TRANSITIONS, f"Missing source state {st} in TRANSITIONS"

    def test_stopped_to_running_is_valid(self) -> None:
        """STOPPED→RUNNING should be valid for resume (decision a)."""
        validate_transition(Status.STOPPED, Status.RUNNING)

    def test_running_to_running_is_valid(self) -> None:
        """RUNNING→RUNNING should be idempotent."""
        validate_transition(Status.RUNNING, Status.RUNNING)