"""Tests for prompt_wizard.llm_client — LLMClient Protocol and HttpxLLMClient
with retry/backoff."""

import time
from typing import Any

import httpx
import pytest
import respx

from prompt_wizard.llm_client import HttpxLLMClient, LLMClient, Message

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monkeypatch time.sleep to zero — keeps retry tests fast."""
    monkeypatch.setattr(time, "sleep", lambda _: None)


# ---------------------------------------------------------------------------
# LLMClient Protocol
# ---------------------------------------------------------------------------


class TestLLMClientProtocol:
    """Structural subtyping via Protocol."""

    def test_httpx_is_client(self) -> None:
        client = HttpxLLMClient(base_url="http://test:8000")
        assert isinstance(client, LLMClient)


# ---------------------------------------------------------------------------
# HttpxLLMClient — HTTP mocking with respx
# ---------------------------------------------------------------------------


class TestHttpxLLMClient:
    """Tests for HttpxLLMClient using respx HTTP mocks."""

    @staticmethod
    def _make_response(content: str) -> dict[str, Any]:
        return {"choices": [{"message": {"content": content}}]}

    def test_successful_completion(self, respx_mock: respx.MockRouter) -> None:
        """First attempt succeeds and returns the expected content."""
        route = respx_mock.post(
            "http://test:8000/v1/chat/completions"
        ).respond(200, json=self._make_response("Hello, world!"))

        client = HttpxLLMClient(
            base_url="http://test:8000",
            api_key="sk-test",
            model="gpt-4o",
        )
        result = client.complete(
            profile="gpt-4o",
            messages=[Message(role="user", content="Say hi")],
        )

        assert result == "Hello, world!"
        assert route.called

    def test_profile_overrides_default_model(
        self, respx_mock: respx.MockRouter,
    ) -> None:
        """*profile* takes precedence over the default model in the payload."""
        respx_mock.post(
            "http://test:8000/v1/chat/completions"
        ).respond(200, json=self._make_response("ok"))

        client = HttpxLLMClient(
            base_url="http://test:8000",
            model="gpt-4o",
        )
        client.complete(
            profile="other-model",
            messages=[Message(role="user", content="Hi")],
        )

        import json as _json
        request = respx_mock.calls.last.request
        payload = _json.loads(request.content)
        assert payload["model"] == "other-model"

    def test_retry_then_succeed(self, respx_mock: respx.MockRouter) -> None:
        """Fails twice, succeeds on third attempt."""
        call_count = 0

        def _handler(request: Any) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                return httpx.Response(502)
            return httpx.Response(
                200,
                json=self._make_response("Success after retries"),
            )

        respx_mock.post(
            "http://test:8000/v1/chat/completions"
        ).side_effect = _handler

        client = HttpxLLMClient(
            base_url="http://test:8000",
            api_key="sk-test",
            model="gpt-4o",
            max_retries=3,
        )
        result = client.complete(
            profile="gpt-4o",
            messages=[Message(role="user", content="Try")],
        )

        assert result == "Success after retries"
        assert call_count == 3

    def test_all_retries_fail(self, respx_mock: respx.MockRouter) -> None:
        """All retries fail → exception is raised."""
        respx_mock.post(
            "http://test:8000/v1/chat/completions"
        ).respond(500)

        client = HttpxLLMClient(
            base_url="http://test:8000",
            model="gpt-4o",
            max_retries=2,
        )

        with pytest.raises(Exception) as excinfo:
            client.complete(
                profile="gpt-4o",
                messages=[Message(role="user", content="Fail")],
            )
        assert "LLM API error after" in str(excinfo.value)

    def test_4xx_does_not_retry(self, respx_mock: respx.MockRouter) -> None:
        """4xx client error raises immediately without retries."""
        route = respx_mock.post(
            "http://test:8000/v1/chat/completions"
        ).respond(400, json={"error": "bad request"})

        client = HttpxLLMClient(
            base_url="http://test:8000",
            model="gpt-4o",
            max_retries=3,
        )

        with pytest.raises(RuntimeError) as excinfo:
            client.complete(
                profile="gpt-4o",
                messages=[Message(role="user", content="Fail")],
            )
        assert "400" in str(excinfo.value) or "400" in str(excinfo.value)

        # Must be called exactly once — no retry on 4xx
        assert route.call_count == 1

    def test_network_error_triggers_retry(
        self, respx_mock: respx.MockRouter,
    ) -> None:
        """Network error triggers retry; third attempt succeeds."""
        call_count = 0

        def _handler(request: Any) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise httpx.ConnectError("Connection refused")
            return httpx.Response(
                200,
                json=self._make_response("Recovered from network error"),
            )

        respx_mock.post(
            "http://test:8000/v1/chat/completions"
        ).side_effect = _handler

        client = HttpxLLMClient(
            base_url="http://test:8000",
            api_key="sk-test",
            model="gpt-4o",
            max_retries=3,
        )
        result = client.complete(
            profile="gpt-4o",
            messages=[Message(role="user", content="Hi")],
        )

        assert result == "Recovered from network error"
        assert call_count == 3

    def test_api_key_sent_in_header(self, respx_mock: respx.MockRouter) -> None:
        """API key is sent as Authorization: Bearer header."""
        respx_mock.post(
            "http://test:8000/v1/chat/completions"
        ).respond(200, json=self._make_response("ok"))

        client = HttpxLLMClient(
            base_url="http://test:8000",
            api_key="sk-secret",
            model="gpt-4o",
        )
        client.complete(
            profile="gpt-4o",
            messages=[Message(role="user", content="Hi")],
        )

        request = respx_mock.calls.last.request
        assert request.headers.get("Authorization") == "Bearer sk-secret"

    def test_timeout_raised_on_slow_response(
        self, respx_mock: respx.MockRouter,
    ) -> None:
        """A timeout exception is treated as a network error and retried."""
        call_count = 0

        def _handler(request: Any) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise httpx.TimeoutException("Request timed out", request=request)
            return httpx.Response(
                200,
                json=self._make_response("Recovered from timeout"),
            )

        respx_mock.post(
            "http://test:8000/v1/chat/completions"
        ).side_effect = _handler

        client = HttpxLLMClient(
            base_url="http://test:8000",
            model="gpt-4o",
            max_retries=3,
            timeout=0.001,
        )
        result = client.complete(
            profile="gpt-4o",
            messages=[Message(role="user", content="Hi")],
        )

        assert result == "Recovered from timeout"
        assert call_count == 3