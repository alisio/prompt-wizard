"""Tests for prompt_wizard.engine.agents — implementer, reviewer, best-iteration.

Tests use seam-injectable mock ``LLMClient`` functions (no network).
"""
from __future__ import annotations

import logging
from typing import Any

import pytest

from prompt_wizard.engine.agents import (
    _best_iteration,
    coletar_scores,
    implementar_prompt,
)
from prompt_wizard.llm_client import LLMClient, Message
from prompt_wizard.models import Iteration

# ---------------------------------------------------------------------------
# Fake LLM client helpers
# ---------------------------------------------------------------------------


def _make_fake_llm(response: str) -> LLMClient:
    """Return an ``LLMClient`` (Protocol) that always returns *response*."""
    class _FakeLLM:
        def complete(self, profile: str | None, messages: list[Message]) -> str:
            return response
    return _FakeLLM()


def _make_fake_llm_sequence(responses: list[str]) -> LLMClient:
    """Return an ``LLMClient`` that returns responses in order, then raises."""
    class _SeqLLM:
        def __init__(self) -> None:
            self._idx = 0

        def complete(self, profile: str | None, messages: list[Message]) -> str:
            if self._idx >= len(responses):
                raise RuntimeError("No more responses")
            val = responses[self._idx]
            self._idx += 1
            return val
    return _SeqLLM()


def _make_fake_llm_fail(error: Exception | None = None) -> LLMClient:
    """Return an ``LLMClient`` that always raises."""
    class _FailLLM:
        def complete(self, profile: str | None, messages: list[Message]) -> str:
            raise error or RuntimeError("LLM failed")
    return _FailLLM()


# ---------------------------------------------------------------------------
# T9 — implementar_prompt
# ---------------------------------------------------------------------------


class TestImplementarPrompt:
    """Implementer agent generates a candidate prompt."""

    def test_returns_prompt_from_json(self) -> None:
        """Implementer returns prompt extracted from JSON response."""
        llm = _make_fake_llm('{"prompt": "You are a helpful bot."}')
        result = implementar_prompt(
            llm=llm,
            profile="gpt-4o",
            desired_output="A poem",
            context_input="User is 8",
            feedback_anterior=None,
        )
        assert result == "You are a helpful bot."

    def test_returns_raw_text_when_not_json(self) -> None:
        """Non-JSON response is used directly as the prompt."""
        llm = _make_fake_llm("Just be helpful.")
        result = implementar_prompt(
            llm=llm,
            profile="gpt-4o",
            desired_output="Help",
            context_input=None,
            feedback_anterior=None,
        )
        assert result == "Just be helpful."

    def test_passes_previous_feedback(self) -> None:
        """Previous feedback is included in the messages."""
        captured_messages: list[list[Message]] = []

        class _CaptureLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                captured_messages.append(messages)
                return '{"prompt": "Improved prompt."}'

        implementar_prompt(
            llm=_CaptureLLM(),
            profile="gpt-4o",
            desired_output="Summarize",
            context_input="Long text",
            feedback_anterior="Make it shorter.",
        )
        assert len(captured_messages) == 1
        combined = " ".join(m.content for m in captured_messages[0])
        assert "Summarize" in combined
        assert "Long text" in combined
        assert "Make it shorter" in combined


# ---------------------------------------------------------------------------
# T9 — coletar_scores (reviewer N=3)
# ---------------------------------------------------------------------------


class TestColetarScores:
    """Reviewer collects N scoring samples and returns median score + feedback."""

    def test_median_of_three(self) -> None:
        """3 samples → median score is correctly computed."""
        # Scores: 70, 85, 90 → median = 85
        llm = _make_fake_llm_sequence([
            '{"score": 70, "feedback": "Too vague."}',
            '{"score": 85, "feedback": "Good balance."}',
            '{"score": 90, "feedback": "Excellent!"}',
        ])
        score_mediana, feedback_composto = coletar_scores(
            llm=llm, profile="gpt-4o",
            prompt="Be concise.",
            desired_output="A haiku",
            context_input=None,
            samples=3, temperature=0.0, max_retries_per_sample=2,
        )
        assert score_mediana == pytest.approx(85.0)
        # Feedback should be the one from the sample with median score
        assert feedback_composto is not None
        assert "Good balance." in feedback_composto

    def test_all_samples_identical_score(self) -> None:
        """All identical → median is that score, feedback from median sample."""
        llm = _make_fake_llm('{"score": 80, "feedback": "OK."}')
        score_m, feedback = coletar_scores(
            llm=llm, profile="gpt-4o",
            prompt="Hi", desired_output="Hello",
            context_input=None,
            samples=3, temperature=0.0, max_retries_per_sample=2,
        )
        assert score_m == pytest.approx(80.0)
        assert feedback is not None
        assert "OK." in feedback

    def test_tie_in_median_feedback_concatenates_unique(self) -> None:
        """When multiple samples share the median score, feedbacks are concatenated."""
        # Scores: 70, 85, 85 → median = 85, two samples share it
        llm = _make_fake_llm_sequence([
            '{"score": 70, "feedback": "Too vague."}',
            '{"score": 85, "feedback": "Better."}',
            '{"score": 85, "feedback": "Better."}',  # duplicate
        ])
        score_m, feedback = coletar_scores(
            llm=llm, profile="gpt-4o",
            prompt="P", desired_output="O",
            context_input=None,
            samples=3, temperature=0.0, max_retries_per_sample=2,
        )
        assert score_m == pytest.approx(85.0)
        assert feedback is not None
        # "Better." appears once (unique concatenation)
        assert feedback.count("Better.") == 1

    def test_all_samples_fail_returns_none(self) -> None:
        """All samples raise → returns (None, None)."""
        llm = _make_fake_llm_fail(RuntimeError("API down"))
        result = coletar_scores(
            llm=llm, profile="gpt-4o",
            prompt="P", desired_output="O",
            context_input=None,
            samples=3, temperature=0.0, max_retries_per_sample=2,
        )
        assert result == (None, None)

    def test_some_failures_with_warning(self, caplog: Any) -> None:
        """Some samples fail, others succeed → warning logged."""
        call_count = [0]

        class _PartialFailLLM:
            def __init__(self) -> None:
                self._sample_calls: dict[int, int] = {}

            def complete(self, profile: str | None, messages: list[Message]) -> str:
                call_count[0] += 1
                # Make the second sample always fail (exhaust all retries)
                # sample 2 starts when call_count == 2 (after sample 1 took 1 call)
                # With max_retries_per_sample=2, sample 2 gets 3 attempts
                # So if call_count is 2, 3, or 4 → fail all of them
                if call_count[0] in (2, 3, 4):
                    raise RuntimeError("Always fails for this sample")
                return '{"score": 80, "feedback": "OK."}'

        with caplog.at_level(logging.WARNING):
            score_m, _feedback = coletar_scores(
                llm=_PartialFailLLM(),
                profile="gpt-4o",
                prompt="P", desired_output="O",
                context_input=None,
                samples=3, temperature=0.0, max_retries_per_sample=2,
            )
        assert score_m == pytest.approx(80.0)
        assert _feedback is not None
        assert "OK." in _feedback
        # Warning about partial results should be logged
        assert caplog.records

    def test_odd_number_of_samples(self) -> None:
        """5 samples → median calculated correctly."""
        llm = _make_fake_llm_sequence([
            '{"score": 10, "feedback": "Bad."}',
            '{"score": 30, "feedback": "Poor."}',
            '{"score": 50, "feedback": "Mid."}',
            '{"score": 70, "feedback": "Good."}',
            '{"score": 90, "feedback": "Great."}',
        ])
        score_m, feedback = coletar_scores(
            llm=llm, profile="gpt-4o",
            prompt="P", desired_output="O",
            context_input=None,
            samples=5, temperature=0.0, max_retries_per_sample=2,
        )
        assert score_m == pytest.approx(50.0)
        assert feedback is not None
        assert "Mid." in feedback

    def test_retry_on_failure(self) -> None:
        """Sample retries on failure (max_retries_per_sample=2 = 3 total attempts)."""
        attempt = [0]

        class _RetryOnceLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                attempt[0] += 1
                if attempt[0] == 1:
                    raise RuntimeError("First attempt fails")
                return '{"score": 75, "feedback": "Fixed."}'

        score_m, _feedback = coletar_scores(
            llm=_RetryOnceLLM(),
            profile="gpt-4o",
            prompt="P", desired_output="O",
            context_input=None,
            samples=1, temperature=0.0, max_retries_per_sample=2,
        )
        assert score_m == pytest.approx(75.0)
        assert attempt[0] == 2  # first fail, second succeeds


# ---------------------------------------------------------------------------
# T9 — _best_iteration
# ---------------------------------------------------------------------------


class TestBestIteration:
    """Select the best iteration from a list."""

    def _make_iters(self, pairs: list[tuple[int, float]]) -> list[Iteration]:
        return [
            Iteration(id=i, run_id=1, number=n, prompt="P", score=s)
            for i, (n, s) in enumerate(pairs)
        ]

    def test_highest_score_wins(self) -> None:
        iters = self._make_iters([(1, 70.0), (2, 85.0), (3, 80.0)])
        best = _best_iteration(iters, tie_break="oldest")
        assert best is not None
        assert best.number == 2
        assert best.score == 85.0

    def test_tie_oldest_wins(self) -> None:
        """Tied scores → oldest (lowest number) wins."""
        iters = self._make_iters([(1, 85.0), (2, 85.0), (3, 80.0)])
        best = _best_iteration(iters, tie_break="oldest")
        assert best is not None
        assert best.number == 1

    def test_single_iteration(self) -> None:
        iters = self._make_iters([(1, 75.0)])
        best = _best_iteration(iters, tie_break="oldest")
        assert best is not None
        assert best.number == 1

    def test_empty_list_returns_none(self) -> None:
        assert _best_iteration([], tie_break="oldest") is None

    def test_all_none_scores_returns_none(self) -> None:
        """Iterations with None scores should be skipped."""
        iters = [
            Iteration(id=1, run_id=1, number=1, prompt="P", score=None),
            Iteration(id=2, run_id=1, number=2, prompt="P", score=None),
        ]
        assert _best_iteration(iters, tie_break="oldest") is None

    def test_some_none_scores_skipped(self) -> None:
        iters = [
            Iteration(id=1, run_id=1, number=1, prompt="P", score=None),
            Iteration(id=2, run_id=1, number=2, prompt="P", score=90.0),
            Iteration(id=3, run_id=1, number=3, prompt="P", score=80.0),
        ]
        best = _best_iteration(iters, tie_break="oldest")
        assert best is not None
        assert best.number == 2
        assert best.score == 90.0

    def test_three_way_tie(self) -> None:
        iters = self._make_iters([(1, 80.0), (2, 80.0), (3, 80.0)])
        best = _best_iteration(iters, tie_break="oldest")
        assert best is not None
        assert best.number == 1


# ---------------------------------------------------------------------------
# S2 — Fix: even N median feedback
# ---------------------------------------------------------------------------


class TestS2EvenNMedianFeedback:
    """S2: coletar_scores with even N should select 2 middle samples."""

    def test_even_n_uses_two_middle_feedbacks(self) -> None:
        """N=2, scores [70, 90] → median 80 → feedbacks from both middle samples."""
        scores_data = [
            {"score": 70, "feedback": "Too verbose."},
            {"score": 90, "feedback": "Excellent precision."},
        ]

        call_idx = [0]

        class _SeqLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                d = scores_data[call_idx[0]]
                call_idx[0] += 1
                return f'{{"score": {d["score"]}, "feedback": "{d["feedback"]}"}}'

        score_m, feedback = coletar_scores(
            llm=_SeqLLM(),
            profile="gpt-4o",
            prompt="P",
            desired_output="O",
            context_input=None,
            samples=2,
            temperature=0.0,
            max_retries_per_sample=1,
        )
        assert score_m == pytest.approx(80.0)
        assert feedback is not None
        assert "Too verbose" in feedback
        assert "Excellent precision" in feedback

    def test_even_n_concatenates_unique_only(self) -> None:
        """N=4 with duplicate feedbacks should concatenate unique."""
        scores_data = [
            {"score": 60, "feedback": "Low."},
            {"score": 70, "feedback": "OK."},
            {"score": 80, "feedback": "Good."},
            {"score": 90, "feedback": "Good."},  # duplicate
        ]

        call_idx = [0]

        class _SeqLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                d = scores_data[call_idx[0]]
                call_idx[0] += 1
                return f'{{"score": {d["score"]}, "feedback": "{d["feedback"]}"}}'

        score_m, feedback = coletar_scores(
            llm=_SeqLLM(),
            profile="gpt-4o",
            prompt="P",
            desired_output="O",
            context_input=None,
            samples=4,
            temperature=0.0,
            max_retries_per_sample=1,
        )
        assert score_m == pytest.approx(75.0)
        assert feedback is not None
        assert "OK." in feedback
        assert "Good." in feedback
        # "Good." appears only once
        assert feedback.count("Good.") == 1