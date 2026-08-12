"""Notifier interface and no-op implementation for Prompt Wizard.

The ``Notifier`` protocol allows the engine to emit lifecycle events
without coupling to a specific transport (polling, SSE, WebSocket, …).
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class Notifier(Protocol):
    """Protocol for run/evaluation lifecycle notification.

    Implementations must be thread-safe (called from threadpool workers).
    """

    def notify(
        self,
        run_id: int,
        event: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Emit a lifecycle event.

        Args:
            run_id: ID of the run being notified about.
            event: Event name (e.g. ``"iteration_completed"``,
                ``"run_completed"``).
            payload: Optional structured data attached to the event.
        """
        ...


class NoopNotifier:
    """No-op notifier that logs events and does nothing else.

    This is the default notifier used when no real transport is configured.
    """

    def notify(
        self,
        run_id: int,
        event: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Log the event and return immediately.

        Args:
            run_id: ID of the run.
            event: Event name.
            payload: Optional event payload.
        """
        logger.debug("Notifier: run %d event %s %s", run_id, event, payload or {})