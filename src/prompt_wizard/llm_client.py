"""LLM client interface and OpenAI-compatible HTTP implementation.

Provides the ``LLMClient`` protocol and ``HttpxLLMClient`` which
calls ``POST /v1/chat/completions`` with retry and exponential
backoff on network errors and server errors (5xx).

Also provides ``LLMRegistry`` which creates one ``HttpxLLMClient``
per role (implementer, reviewer, target) from an ``AppConfig``.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import httpx

from prompt_wizard.config import AppConfig, ModelProfile

# ---------------------------------------------------------------------------
# Env-var resolution helper
# ---------------------------------------------------------------------------

_ENV_VAR_RE = re.compile(r"^\$\{?(\w+)\}?$")


def _resolve_env(value: str | None) -> str | None:
    """Resolve ``${VAR}`` or ``$VAR`` from environment variables.

    If *value* matches ``${VAR}`` or ``$VAR``, the named environment
    variable is looked up.  If the var is not set, an empty string is
    returned (matching shell convention).  Non-matching values are
    returned unchanged.

    Args:
        value: Raw string to resolve.

    Returns:
        Resolved value, or ``None`` if *value* was ``None``.
    """
    if value is None:
        return None
    m = _ENV_VAR_RE.match(value)
    if m:
        return os.environ.get(m.group(1), "")
    return value


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class Message:
    """A chat message for LLM completion requests.

    Attributes:
        role: Message role (``"system"``, ``"user"``, ``"assistant"``).
        content: Message content text.
    """

    role: str
    content: str


# ---------------------------------------------------------------------------
# LLMClient Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for LLM completion clients.

    All LLM clients must provide a ``complete`` method that takes a
    *profile* and a list of *messages* and returns the response text.
    """

    def complete(
        self,
        profile: str | None,
        messages: list[Message],
    ) -> str:
        """Send a completion request and return the response text.

        The *profile* parameter selects the model for this specific
        call and takes precedence over the default model configured
        at construction time.  When ``None``, the default model is
        used.

        Args:
            profile: Model profile identifier (e.g. ``"gpt-4o"``), or
                ``None`` to use the client's default model.
            messages: Chat messages for the completion.

        Returns:
            The response content string.

        Raises:
            RuntimeError: If the request fails after all retries.
        """
        ...


# ---------------------------------------------------------------------------
# LLMRegistry Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMRegistryProto(Protocol):
    """Protocol for LLM registries that provide a client per role."""

    def for_role(
        self,
        role: Literal["implementer", "reviewer", "target"],
    ) -> LLMClient:
        """Return the ``LLMClient`` for the given role.

        Args:
            role: One of ``"implementer"``, ``"reviewer"``, ``"target"``.

        Returns:
            An ``LLMClient`` instance configured for the role.
        """
        ...


# ---------------------------------------------------------------------------
# HttpxLLMClient
# ---------------------------------------------------------------------------


class HttpxLLMClient:
    """OpenAI-compatible LLM client using httpx with retry and backoff.

    Calls ``POST /v1/chat/completions`` and returns the first
    choice's message content.

    Attributes:
        base_url: API base URL (e.g. ``"https://api.openai.com"``).
        api_key: API key (sent as ``Authorization: Bearer``).
        model: Default model name.
        max_retries: Maximum number of retries on failure.
        backoff_factor: Base delay in seconds for exponential backoff.
        timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "gpt-4o",
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        timeout: float = 60.0,
    ) -> None:
        """Initialize the HTTP LLM client.

        Args:
            base_url: API base URL (without trailing slash).
            api_key: API key for Bearer authentication.
            model: Default model name for completions.
            max_retries: Maximum number of retry attempts.
            backoff_factor: Base delay in seconds (doubles each retry).
            timeout: Request timeout in seconds.
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.timeout = timeout

    def complete(
        self,
        profile: str | None,
        messages: list[Message],
    ) -> str:
        """Send a chat completion request via HTTP.

        The *profile* parameter selects the model for this specific
        call — it takes precedence over the default *model* set
        at construction time.  When ``None``, the default model is
        used.

        Retries on network errors and 5xx status codes with
        exponential backoff.  4xx errors are **not** retried.

        Args:
            profile: Model profile — overrides the default model,
                or ``None`` to use the default model.
            messages: Chat messages.

        Returns:
            The response content string.

        Raises:
            RuntimeError: If the request fails after all retries,
                or on a non-retriable (4xx) client error.
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                delay = self.backoff_factor * (2 ** (attempt - 1))
                time.sleep(delay)

            try:
                response = self._do_request(messages, profile)
                return response
            except httpx.HTTPStatusError as e:
                last_error = e
                if e.response.status_code < 500:
                    # Client error (4xx) — do not retry
                    raise RuntimeError(
                        f"LLM API client error: {e.response.status_code} {e.response.text}"
                    ) from e
            except httpx.RequestError as e:
                last_error = e
                # Network error — retry

        raise RuntimeError(
            f"LLM API error after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error

    def _do_request(self, messages: list[Message], profile: str | None) -> str:
        """Perform a single HTTP request to the chat completions endpoint.

        Args:
            messages: Chat messages.
            profile: Model to use (overrides default), or ``None``.

        Returns:
            The response content.

        Raises:
            httpx.HTTPError: On HTTP or network errors.
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        model = profile or self.model
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }

        with httpx.Client(timeout=httpx.Timeout(self.timeout)) as client:
            response = client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()
            content: str = data["choices"][0]["message"]["content"]
            return content


# ---------------------------------------------------------------------------
# LLMRegistry
# ---------------------------------------------------------------------------


def _get_default_base_url() -> str:
    """Return the default base URL from env (or OpenAI default)."""
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip(
        "/"
    )
    if base_url.endswith("/v1"):
        base_url = base_url[:-3].rstrip("/")
    return base_url


def _get_default_api_key() -> str:
    """Return the default API key from env (or empty string)."""
    return os.environ.get("OPENAI_API_KEY", "")


def _build_client_from_profile(
    profile: ModelProfile | None,
    default_model: str,
) -> HttpxLLMClient:
    """Build an ``HttpxLLMClient`` from a ``ModelProfile`` with env fallbacks.

    Args:
        profile: Optional model profile.
        default_model: Fallback model name.

    Returns:
        Configured ``HttpxLLMClient``.
    """
    if profile is None:
        return HttpxLLMClient(
            base_url=_get_default_base_url(),
            api_key=_get_default_api_key(),
            model=default_model,
        )

    raw_api_key = profile.api_key or _get_default_api_key()
    resolved_api_key = _resolve_env(raw_api_key) or ""

    base_url = profile.base_url or _get_default_base_url()
    # Normalise trailing "/v1" so the client does not produce /v1/v1
    if base_url.endswith("/v1"):
        base_url = base_url[:-3].rstrip("/")
    model = profile.model or default_model

    return HttpxLLMClient(
        base_url=base_url,
        api_key=resolved_api_key,
        model=model,
    )


class LLMRegistry:
    """Creates and caches one ``LLMClient`` per role.

    Reads model profiles from ``AppConfig`` and falls back to
    environment variables for any missing fields.

    Attributes:
        _clients: Internal cache of clients keyed by role.
    """

    def __init__(self, config: AppConfig) -> None:
        """Initialize the registry from an ``AppConfig``.

        Three clients are created immediately (one per role).
        """
        self._clients: dict[str, LLMClient] = {}

        # Implementer
        impl_model = config.implementer.model
        self._clients["implementer"] = _build_client_from_profile(
            impl_model, default_model="gpt-4o",
        )

        # Reviewer
        rev_model = config.reviewer.model
        self._clients["reviewer"] = _build_client_from_profile(
            rev_model, default_model="gpt-4o",
        )

        # Target
        tgt_model = config.target.model if config.target else None
        self._clients["target"] = _build_client_from_profile(
            tgt_model, default_model="gpt-4o",
        )

    def for_role(
        self,
        role: Literal["implementer", "reviewer", "target"],
    ) -> LLMClient:
        """Return the ``LLMClient`` configured for the given role.

        Args:
            role: One of ``"implementer"``, ``"reviewer"``, ``"target"``.

        Returns:
            The cached ``LLMClient`` for that role.
        """
        return self._clients[role]