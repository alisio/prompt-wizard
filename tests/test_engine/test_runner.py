"""Tests for prompt_wizard.engine.runner — run execution loop.

Tests use mock LLMClient and Repository (in-memory SQLite) to verify
the full run cycle without network calls.
"""
from __future__ import annotations

from typing import Any

import pytest

from prompt_wizard.config import (
    AppConfig,
    ImplementerConfig,
    ProviderConfig,
    ReviewerConfig,
    RunDefaults,
)
from prompt_wizard.engine.runner import run_prompt_wizard
from prompt_wizard.llm_client import LLMClient, Message
from prompt_wizard.models import Run, Status
from prompt_wizard.repository import Repository, SqliteRepository
from tests.conftest import FakeLLMRegistry

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def repo() -> Repository:
    return SqliteRepository(url="sqlite://", echo=False)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(
        provider=ProviderConfig(max_retries=1),
        reviewer=ReviewerConfig(samples=1, temperature=0.0, max_retries_per_sample=1),
        implementer=ImplementerConfig(max_retries=1),
        run_defaults=RunDefaults(target_score=85, max_iterations=3, tie_break="oldest"),
    )


# ---------------------------------------------------------------------------
# Fake LLM
# ---------------------------------------------------------------------------


class _ScoreLLM:
    """Fake LLM that returns deterministic scores and prompts.

    Tracks call type: implementer calls return a fixed prompt;
    all other calls (target execution, reviewer) return scores.
    The *scores* argument supplies the sequence of scores for
    non-implementer calls, cycling if necessary.
    """

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self._idx = 0
        self.implementer_calls = 0

    def complete(self, profile: str | None, messages: list[Message]) -> str:
        # Implementer call: messages have system prompt with "prompt engineer"
        if any("prompt engineer" in m.content.lower() for m in messages):
            self.implementer_calls += 1
            return '{"prompt": "You are a helpful assistant."}'
        # Non-implementer call (target execution or reviewer)
        score = self._scores[self._idx % len(self._scores)]
        self._idx += 1
        return f'{{"score": {int(score)}, "feedback": "OK."}}'


# ---------------------------------------------------------------------------
# T10 — run_prompt_wizard
# ---------------------------------------------------------------------------


class TestRunPromptWizard:
    """Run execution cycle."""

    def _create_run(self, repo: Repository, **overrides: Any) -> Run:
        kwargs: dict[str, Any] = {
            "desired_output": "Summarize text",
            "target_profile": "gpt-4o",
            "max_iterations": 3,
            "target_score": 85,
        }
        kwargs.update(overrides)
        return repo.add_run(Run(**kwargs))

    def test_run_completes_on_target_score(self, repo: Repository, config: AppConfig) -> None:
        """Run stops when target score is reached."""
        run = self._create_run(repo)
        assert run.id is not None

        # Each iteration: 1 implementer + 1 target exec + N reviewer calls
        # Iter 1: target=50, reviewer=70 → score=70, below target
        # Iter 2: target=60, reviewer=90 → score=90, >=85 → stop
        llm = _ScoreLLM(scores=[50.0, 70.0, 60.0, 90.0])

        run_prompt_wizard(run_id=run.id, config=config, repo=repo, llm_registry=FakeLLMRegistry(llm))

        # Check final state
        updated = repo.get_run(run.id)
        assert updated is not None
        assert updated.status == Status.COMPLETED
        assert updated.best_score is not None
        assert updated.best_score == 90.0

        iterations = repo.list_iterations(run.id)
        assert len(iterations) == 2  # stopped after iteration 2

    def test_run_completes_after_max_iterations(self, repo: Repository, config: AppConfig) -> None:
        """Run stops when max_iterations is reached without hitting target."""
        run = self._create_run(repo, target_score=100, max_iterations=3)
        assert run.id is not None

        llm = _ScoreLLM(scores=[60.0, 65.0, 70.0])

        run_prompt_wizard(run_id=run.id, config=config, repo=repo, llm_registry=FakeLLMRegistry(llm))

        updated = repo.get_run(run.id)
        assert updated is not None
        assert updated.status == Status.COMPLETED
        assert updated.best_score == 70.0

        iterations = repo.list_iterations(run.id)
        assert len(iterations) == 3

    def test_run_stop_manual(self, repo: Repository, config: AppConfig) -> None:
        """Run respects stop flag."""
        run = self._create_run(repo)
        assert run.id is not None

        # Make implementation long by having a custom LLM that checks stop

        class _StoppableLLM:
            def __init__(self) -> None:
                self.call_count = 0

            def complete(self, profile: str | None, messages: list[Message]) -> str:
                self.call_count += 1
                if self.call_count >= 2:
                    # After first iteration, signal stop
                    repo.update_run_status(run.id, Status.STOPPED)  # type: ignore[arg-type]
                return '{"score": 50, "feedback": "OK."}'

        run_prompt_wizard(
            run_id=run.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(_StoppableLLM()),
        )

        updated = repo.get_run(run.id)
        assert updated is not None
        assert updated.status == Status.STOPPED

    def test_isolated_iteration_failure_does_not_abort(
        self, repo: Repository, config: AppConfig,
    ) -> None:
        """A single failed iteration does not abort the run."""
        run = self._create_run(repo)
        assert run.id is not None

        call_count = [0]

        class _FailOneIterLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                call_count[0] += 1
                # Implementer calls have system prompt about prompt engineer
                if any("prompt engineer" in m.content.lower() for m in messages):
                    if call_count[0] == 1:  # First implementer call fails
                        raise RuntimeError("Implementer failed")
                    return '{"prompt": "Fixed prompt."}'
                # Reviewer calls
                return '{"score": 80, "feedback": "OK."}'

        run_prompt_wizard(
            run_id=run.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(_FailOneIterLLM()),
        )

        updated = repo.get_run(run.id)
        assert updated is not None
        assert updated.status == Status.COMPLETED
        iterations = repo.list_iterations(run.id)
        # Should have recovered and continued
        assert len(iterations) >= 1

    def test_best_prompt_and_score_updated(self, repo: Repository, config: AppConfig) -> None:
        """Run updates best_prompt and best_score on the Run record."""
        run = self._create_run(repo)
        assert run.id is not None

        llm = _ScoreLLM(scores=[50.0, 80.0, 95.0])

        run_prompt_wizard(run_id=run.id, config=config, repo=repo, llm_registry=FakeLLMRegistry(llm))

        updated = repo.get_run(run.id)
        assert updated is not None
        assert updated.best_prompt is not None
        assert updated.best_score is not None
        # Best should be the highest scoring iteration (the last one)
        assert updated.best_score == 95.0

    def test_run_not_found(self, repo: Repository, config: AppConfig) -> None:
        """Non-existent run_id raises ValueError."""
        llm = _ScoreLLM(scores=[50.0])
        with pytest.raises(ValueError, match="not found"):
            run_prompt_wizard(run_id=999, config=config, repo=repo, llm_registry=FakeLLMRegistry(llm))

    def test_notifier_receives_events(
        self, repo: Repository, config: AppConfig,
    ) -> None:
        """Notifier receives iteration_completed and run_completed events."""
        run = self._create_run(repo, target_score=50, max_iterations=3)
        assert run.id is not None

        llm = _ScoreLLM(scores=[30.0, 40.0, 20.0, 60.0])

        events: list[tuple[int, str]] = []

        class _FakeNotifier:
            def notify(
                self,
                run_id: int,
                event: str,
                payload: dict[str, object] | None = None,
            ) -> None:
                events.append((run_id, event))

        run_prompt_wizard(
            run_id=run.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(llm),
            notifier=_FakeNotifier(),
        )

        # Should have: iter 1 completed, iter 2 completed (reached target), run_completed
        assert len(events) >= 3
        assert events[0] == (run.id, "iteration_completed")
        assert events[1] == (run.id, "iteration_completed")
        assert events[-1] == (run.id, "run_completed")

    def test_max_failed_iterations_aborts(
        self, repo: Repository, config: AppConfig,
    ) -> None:
        """Run aborts when max_failed_iterations is reached."""
        run = self._create_run(repo, max_failed_iterations=1)
        assert run.id is not None

        call_count = [0]

        class _FailLLM:
            def complete(self, profile: str | None, messages: list[Message]) -> str:
                call_count[0] += 1
                # Always fail the implementer call
                if any("prompt engineer" in m.content.lower() for m in messages):
                    raise RuntimeError("Implementer fails every time")
                return '{"score": 80, "feedback": "OK."}'

        run_prompt_wizard(
            run_id=run.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(_FailLLM()),
        )

        updated = repo.get_run(run.id)
        assert updated is not None
        assert updated.status == Status.FAILED
        iterations = repo.list_iterations(run.id)
        assert len(iterations) == 1  # only the failed iteration


# ---------------------------------------------------------------------------
# Role-specific registry usage (LLM per role)
# ---------------------------------------------------------------------------


class _RecordingLLM:
    """Fake LLM that records every call's (profile, messages)."""

    def __init__(self, response: str = '{"score": 85, "feedback": "OK."}') -> None:
        self.response = response
        self.calls: list[tuple[str | None, list[Message]]] = []

    def complete(self, profile: str | None, messages: list[Message]) -> str:
        self.calls.append((profile, messages))
        return self.response


class TestRoleSpecificRegistry:
    """Each role resolves its own client via the registry."""

    def test_roles_use_distinct_registry_clients(
        self, repo: Repository, config: AppConfig,
    ) -> None:
        """implementer/reviewer/target each call ``for_role`` with their role."""
        run = repo.add_run(Run(
            desired_output="Summarize text",
            target_profile="target-model",
            target_score=50,
            max_iterations=1,
        ))
        assert run.id is not None

        clients = {
            "implementer": _RecordingLLM('{"prompt": "You are helpful."}'),
            "reviewer": _RecordingLLM('{"score": 90, "feedback": "Great."}'),
            "target": _RecordingLLM("Target output."),
        }

        run_prompt_wizard(
            run_id=run.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(clients),  # type: ignore[arg-type]
        )

        impl = clients["implementer"]
        rev = clients["reviewer"]
        tgt = clients["target"]

        # Each client was actually used
        assert len(impl.calls) >= 1
        assert len(rev.calls) >= 1
        assert len(tgt.calls) >= 1

        # Implementer got the run's implementer_profile (None → passed as None)
        assert impl.calls[0][0] is None

        # Target got the run's target_profile
        assert tgt.calls[0][0] == "target-model"

        # Reviewer got the run's reviewer_profile (None → passed as None)
        assert rev.calls[0][0] is None

    def test_implementer_profile_override_is_passed_to_complete(
        self, repo: Repository, config: AppConfig,
    ) -> None:
        """``run.implementer_profile`` string overrides the implementer model."""
        run = repo.add_run(Run(
            desired_output="Summarize text",
            target_profile="target-model",
            implementer_profile="impl-override",
            reviewer_profile="rev-override",
            target_score=50,
            max_iterations=1,
        ))
        assert run.id is not None

        clients = {
            "implementer": _RecordingLLM('{"prompt": "You are helpful."}'),
            "reviewer": _RecordingLLM('{"score": 90, "feedback": "Great."}'),
            "target": _RecordingLLM("Target output."),
        }

        run_prompt_wizard(
            run_id=run.id,
            config=config,
            repo=repo,
            llm_registry=FakeLLMRegistry(clients),  # type: ignore[arg-type]
        )

        impl = clients["implementer"]
        rev = clients["reviewer"]
        tgt = clients["target"]

        assert impl.calls[0][0] == "impl-override"
        assert rev.calls[0][0] == "rev-override"
        assert tgt.calls[0][0] == "target-model"

    def test_registry_is_queried_with_correct_role_names(
        self, repo: Repository, config: AppConfig,
    ) -> None:
        """The registry is asked for each role by its exact name."""
        run = repo.add_run(Run(
            desired_output="Summarize text",
            target_profile="target-model",
            target_score=50,
            max_iterations=1,
        ))
        assert run.id is not None

        queried: list[str] = []

        class _TrackingRegistry:
            def for_role(self, role: str) -> LLMClient:
                queried.append(role)
                return _RecordingLLM()

        run_prompt_wizard(
            run_id=run.id,
            config=config,
            repo=repo,
            llm_registry=_TrackingRegistry(),
        )

        assert "implementer" in queried
        assert "reviewer" in queried
        assert "target" in queried