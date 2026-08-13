"""Shared test fixtures and helpers."""

from __future__ import annotations

from typing import Literal

from prompt_wizard.llm_client import LLMClient


class FakeLLMRegistry:
    """A fake ``LLMRegistryProto`` that returns the same ``LLMClient``
    for all roles, or a caller-provided mapping.

    Usage::

        llm = FakeLLM(...)
        registry = FakeLLMRegistry(llm)   # same client for all roles
        registry = FakeLLMRegistry({"implementer": llm_a, "reviewer": llm_b, "target": llm_c})
    """

    def __init__(
        self,
        clients: LLMClient | dict[str, LLMClient],
    ) -> None:
        if isinstance(clients, LLMClient):
            self._clients: dict[str, LLMClient] = {
                "implementer": clients,
                "reviewer": clients,
                "target": clients,
            }
        else:
            self._clients = clients

    def for_role(
        self,
        role: Literal["implementer", "reviewer", "target"],
    ) -> LLMClient:
        return self._clients[role]