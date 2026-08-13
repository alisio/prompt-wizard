"""Tests for prompt_wizard.llm_client.LLMRegistry — per-role clients.

Covers:
- Three ``HttpxLLMClient`` instances from three distinct ``ModelProfile``s.
- ``for_role`` returns the correct cached client.
- Defaults via environment variables when ``ModelProfile`` is ``None``.
- ``api_key`` with ``${VAR}`` resolves via environment.
"""

from __future__ import annotations

from typing import Literal

import pytest

from prompt_wizard.config import (
    AppConfig,
    ImplementerConfig,
    ModelProfile,
    ProviderConfig,
    ReviewerConfig,
    RunDefaults,
    TargetConfig,
)
from prompt_wizard.llm_client import HttpxLLMClient, LLMRegistry, LLMRegistryProto

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _client(
    registry: LLMRegistry, role: Literal["implementer", "reviewer", "target"]
) -> HttpxLLMClient:
    """Return a role client narrowed to ``HttpxLLMClient`` for attribute checks."""
    c = registry.for_role(role)
    assert isinstance(c, HttpxLLMClient)
    return c


def _make_config(
    *,
    implementer: ModelProfile | None = None,
    reviewer: ModelProfile | None = None,
    target: ModelProfile | None = None,
) -> AppConfig:
    """Build an ``AppConfig`` with optional per-role model profiles."""
    return AppConfig(
        provider=ProviderConfig(max_retries=1),
        reviewer=ReviewerConfig(
            samples=1, temperature=0.0, max_retries_per_sample=1,
            model=reviewer,
        ),
        implementer=ImplementerConfig(max_retries=1, model=implementer),
        run_defaults=RunDefaults(),
        target=TargetConfig(model=target) if target is not None else None,
    )


# ---------------------------------------------------------------------------
# LLMRegistry
# ---------------------------------------------------------------------------


class TestLLMRegistry:
    """``LLMRegistry`` builds one client per role."""

    def test_registry_is_registry_proto(self) -> None:
        """``LLMRegistry`` satisfies ``LLMRegistryProto``."""
        registry = LLMRegistry(_make_config())
        assert isinstance(registry, LLMRegistryProto)

    def test_creates_three_clients_from_distinct_profiles(
        self,
    ) -> None:
        """Three distinct profiles produce three distinct clients."""
        config = _make_config(
            implementer=ModelProfile(
                model="impl-model",
                base_url="https://impl.example.com",
                api_key="impl-key",
            ),
            reviewer=ModelProfile(
                model="rev-model",
                base_url="https://rev.example.com",
                api_key="rev-key",
            ),
            target=ModelProfile(
                model="tgt-model",
                base_url="https://tgt.example.com",
                api_key="tgt-key",
            ),
        )
        registry = LLMRegistry(config)

        impl = _client(registry, "implementer")
        rev = _client(registry, "reviewer")
        tgt = _client(registry, "target")

        assert impl is not rev
        assert rev is not tgt
        assert impl is not tgt

        assert impl.model == "impl-model"
        assert impl.base_url == "https://impl.example.com"
        assert impl.api_key == "impl-key"

        assert rev.model == "rev-model"
        assert rev.base_url == "https://rev.example.com"
        assert rev.api_key == "rev-key"

        assert tgt.model == "tgt-model"
        assert tgt.base_url == "https://tgt.example.com"
        assert tgt.api_key == "tgt-key"

    def test_for_role_returns_cached_client(self) -> None:
        """``for_role`` returns the same instance for repeated calls."""
        registry = LLMRegistry(_make_config())
        assert registry.for_role("implementer") is registry.for_role("implementer")
        assert registry.for_role("reviewer") is registry.for_role("reviewer")
        assert registry.for_role("target") is registry.for_role("target")

    def test_partial_profiles_fill_missing_fields_from_env(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Missing profile fields fall back to env vars and defaults."""
        monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")

        config = _make_config(
            implementer=ModelProfile(model="impl-model"),  # base_url/api_key missing
        )
        registry = LLMRegistry(config)

        impl = _client(registry, "implementer")
        assert impl.model == "impl-model"
        # Env fallback with /v1 stripped
        assert impl.base_url == "https://env.example.com"
        assert impl.api_key == "env-key"

    def test_none_profiles_use_env_defaults(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """No profiles at all → every client falls back to env + gpt-4o."""
        monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")

        registry = LLMRegistry(_make_config())

        for role in ("implementer", "reviewer", "target"):
            client = _client(registry, role)
            assert client.model == "gpt-4o"
            assert client.base_url == "https://env.example.com"
            assert client.api_key == "env-key"

    def test_api_key_with_dollar_var_resolves_via_env(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``api_key: ${VAR}`` resolves the named env var."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "router-secret")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        config = _make_config(
            reviewer=ModelProfile(
                model="rev-model",
                base_url="https://openrouter.example.com",
                api_key="${OPENROUTER_API_KEY}",
            ),
        )
        registry = LLMRegistry(config)

        rev = _client(registry, "reviewer")
        assert rev.api_key == "router-secret"

    def test_api_key_plain_string_is_kept(self) -> None:
        """A literal api_key (no ``$``) is passed through unchanged."""
        config = _make_config(
            target=ModelProfile(
                model="tgt-model",
                base_url="https://tgt.example.com",
                api_key="sk-literal",
            ),
        )
        registry = LLMRegistry(config)
        assert _client(registry, "target").api_key == "sk-literal"

    def test_model_defaults_to_gpt4o_when_none(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A profile with ``model=None`` falls back to ``gpt-4o``."""
        monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")

        config = _make_config(
            implementer=ModelProfile(base_url="https://impl.example.com"),
        )
        registry = LLMRegistry(config)
        assert _client(registry, "implementer").model == "gpt-4o"

    def test_default_env_when_nothing_set(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """No env vars → OpenAI default URL and empty key."""
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        config = _make_config()
        registry = LLMRegistry(config)
        client = _client(registry, "target")
        assert client.base_url == "https://api.openai.com"
        assert client.api_key == ""

    def test_api_key_dollar_var_without_braces(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``$VAR`` (without braces) also resolves."""
        monkeypatch.setenv("MY_KEY", "my-secret")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        config = _make_config(
            implementer=ModelProfile(
                model="m",
                base_url="https://example.com",
                api_key="$MY_KEY",
            ),
        )
        registry = LLMRegistry(config)
        assert _client(registry, "implementer").api_key == "my-secret"


class TestLLMRegistryBaseUrlStrip:
    """Trailing ``/v1`` in profile base_url is stripped."""

    def test_profile_base_url_with_v1_suffix(self) -> None:
        """A profile base_url ending in ``/v1`` is normalised."""
        config = _make_config(
            target=ModelProfile(
                model="tgt",
                base_url="https://tgt.example.com/v1",
                api_key="key",
            ),
        )
        registry = LLMRegistry(config)
        client = _client(registry, "target")
        assert client.base_url == "https://tgt.example.com"