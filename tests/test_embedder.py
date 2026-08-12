"""Tests for prompt_wizard.embedder — Embedder Protocol and implementations."""

from pytest import approx

from prompt_wizard.embedder import (
    DeterministicEmbedder,
    Embedder,
    HttpxEmbedder,
)

# ---------------------------------------------------------------------------
# Embedder Protocol — structural subtyping
# ---------------------------------------------------------------------------


class TestEmbedderProtocol:
    """Ensure that implementations satisfy the Embedder protocol."""

    def test_deterministic_is_embedder(self) -> None:
        assert isinstance(DeterministicEmbedder(), Embedder)

    def test_httpx_is_embedder(self) -> None:
        assert isinstance(HttpxEmbedder(base_url="http://test"), Embedder)


# ---------------------------------------------------------------------------
# DeterministicEmbedder
# ---------------------------------------------------------------------------


class TestDeterministicEmbedder:
    """Deterministic bag-of-chars embedder."""

    def setup_method(self) -> None:
        self.embedder = DeterministicEmbedder()

    def test_same_text_same_vector(self) -> None:
        """Same text always produces exactly the same vector."""
        v1 = self.embedder.embed("hello world")
        v2 = self.embedder.embed("hello world")
        assert v1 == v2

    def test_different_text_different_vector(self) -> None:
        """Different texts produce different vectors."""
        v1 = self.embedder.embed("hello")
        v2 = self.embedder.embed("world")
        assert v1 != v2

    def test_deterministic_dimension(self) -> None:
        """Embedding dimension is stable for ASCII text."""
        v = self.embedder.embed("hello world")
        assert len(v) == 128  # default dimension
        assert all(isinstance(x, float) for x in v)

    def test_empty_string(self) -> None:
        """Empty string produces a zero vector."""
        v = self.embedder.embed("")
        assert all(x == 0.0 for x in v)

    def test_custom_dimension(self) -> None:
        """Custom dimension parameter is respected."""
        emb = DeterministicEmbedder(dimension=64)
        v = emb.embed("hello")
        assert len(v) == 64

    def test_values_are_normalized(self) -> None:
        """Vector values are normalized (unit length)."""
        v = self.embedder.embed("hello world")
        norm = sum(x * x for x in v) ** 0.5
        assert norm == approx(1.0, abs=1e-6)

    def test_repeatable_across_instances(self) -> None:
        """Two instances with same seed produce same results."""
        emb1 = DeterministicEmbedder(seed=42)
        emb2 = DeterministicEmbedder(seed=42)
        assert emb1.embed("test") == emb2.embed("test")


# ---------------------------------------------------------------------------
# HttpxEmbedder — construction only (HTTP tests use respx in llm_client)
# ---------------------------------------------------------------------------


class TestHttpxEmbedder:
    """HttpxEmbedder construction and configuration."""

    def test_default_values(self) -> None:
        """Default api_key and model are sensible."""
        emb = HttpxEmbedder(base_url="http://test:8000")
        assert emb.base_url == "http://test:8000"
        assert emb.api_key == ""  # no auth by default
        assert emb.model == "text-embedding-3-small"
        assert emb.timeout == 60.0

    def test_custom_values(self) -> None:
        """Custom parameters are stored."""
        emb = HttpxEmbedder(
            base_url="http://custom:8000",
            api_key="sk-abc",
            model="text-embedding-ada-002",
            timeout=120.0,
        )
        assert emb.base_url == "http://custom:8000"
        assert emb.api_key == "sk-abc"
        assert emb.model == "text-embedding-ada-002"
        assert emb.timeout == 120.0