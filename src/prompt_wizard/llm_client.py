"""LLM client interface and OpenAI-compatible HTTP implementation.

Provides the ``LLMClient`` protocol and ``HttpxLLMClient`` which
calls ``POST /v1/chat/completions`` with retry and exponential
backoff on network errors and server errors (5xx).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import httpx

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
        profile: str,
        messages: list[Message],
    ) -> str:
        """Send a completion request and return the response text.

        The *profile* parameter selects the model for this specific
        call and takes precedence over the default model configured
        at construction time.

        Args:
            profile: Model profile identifier (e.g. ``"gpt-4o"``).
            messages: Chat messages for the completion.

        Returns:
            The response content string.

        Raises:
            RuntimeError: If the request fails after all retries.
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
        profile: str,
        messages: list[Message],
    ) -> str:
        """Send a chat completion request via HTTP.

        The *profile* parameter selects the model for this specific
        call — it takes precedence over the default *model* set
        at construction time.

        Retries on network errors and 5xx status codes with
        exponential backoff.  4xx errors are **not** retried.

        Args:
            profile: Model profile — overrides the default model.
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

    def _do_request(self, messages: list[Message], profile: str) -> str:
        """Perform a single HTTP request to the chat completions endpoint.

        Args:
            messages: Chat messages.
            profile: Model to use (overrides default).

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