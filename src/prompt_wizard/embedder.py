"""Embedder interface and implementations for Prompt Wizard.

Provides the ``Embedder`` protocol and two concrete implementations:

- ``DeterministicEmbedder``: bag-of-chars hash-based embedding
  (deterministic, no external service).
- ``HttpxEmbedder``: calls an OpenAI-compatible ``/v1/embeddings``
  endpoint via httpx.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, runtime_checkable

import httpx

# ---------------------------------------------------------------------------
# Embedder Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Embedder(Protocol):
    """Protocol for embedding text into a float vector.

    All embedders must provide a deterministic ``embed(text)`` method
    that returns a list of floats.
    """

    def embed(self, text: str) -> list[float]:
        """Embed *text* and return its vector representation.

        Args:
            text: Input text to embed.

        Returns:
            A list of floats representing the text embedding.
        """
        ...


# ---------------------------------------------------------------------------
# DeterministicEmbedder
# ---------------------------------------------------------------------------


class DeterministicEmbedder:
    """Bag-of-chars deterministic embedder.

    Produces a fixed-dimension vector using character-level hash
    features.  Same text always yields the same vector.

    Attributes:
        dimension: Output vector size (default 128).
        seed: Random seed for deterministic hash permutation.
    """

    def __init__(self, dimension: int = 128, seed: int = 42) -> None:
        """Initialize the embedder.

        Args:
            dimension: Output vector dimension.
            seed: Seed for hash permutation.
        """
        self.dimension = dimension
        self.seed = seed

    def embed(self, text: str) -> list[float]:
        """Embed *text* into a deterministic float vector.

        Uses character n-gram counts hashed into bins and normalised
        to unit length.

        Args:
            text: Input text.

        Returns:
            Normalised float vector of length ``dimension``.
        """
        counts = [0.0] * self.dimension
        if not text:
            return counts

        for char in text:
            code = ord(char) ^ self.seed
            # Mix with position for n-gram-like behaviour
            for offset in range(3):
                h = hashlib.md5(
                    f"{code}:{offset}".encode()
                ).digest()
                idx = int.from_bytes(h[:4], "big") % self.dimension
                counts[idx] += 1.0

        # Normalise to unit length
        norm = math.sqrt(sum(c * c for c in counts))
        if norm > 0:
            counts = [c / norm for c in counts]

        return counts


# ---------------------------------------------------------------------------
# HttpxEmbedder
# ---------------------------------------------------------------------------


class HttpxEmbedder:
    """OpenAI-compatible embedding client using httpx.

    Calls ``POST /v1/embeddings`` and extracts the embedding vector
    from the response.

    Attributes:
        base_url: Base URL of the OpenAI-compatible API.
        api_key: API key for authentication.
        model: Embedding model name.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "text-embedding-3-small",
        timeout: float = 60.0,
    ) -> None:
        """Initialize the HTTP embedder.

        Args:
            base_url: API base URL (e.g. ``"https://api.openai.com"``).
            api_key: API key (sent as ``Authorization: Bearer``).
            model: Model name to use for embedding.
            timeout: Request timeout in seconds.
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        """Embed *text* via the remote API.

        Args:
            text: Input text.

        Returns:
            Embedding vector from the API response.

        Raises:
            httpx.HTTPError: On network or API errors.
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "input": text,
            "model": self.model,
        }

        with httpx.Client(timeout=httpx.Timeout(self.timeout)) as client:
            response = client.post(
                f"{self.base_url}/v1/embeddings",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()
            embedding: list[float] = data["data"][0]["embedding"]
            return embedding