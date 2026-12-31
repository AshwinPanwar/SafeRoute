"""In-process wake-up signals for run event streams.

Signals carry no data. A subscriber always reads events from the database, so replayed and live
events come from one ordered source and none can be missed or sent twice.
"""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID


class EventBus:
    def __init__(self) -> None:
        self.closed = False
        self._signals: dict[UUID, set[asyncio.Event]] = {}

    @contextmanager
    def subscribe(self, run_id: UUID) -> Iterator[asyncio.Event]:
        signal = asyncio.Event()
        self._signals.setdefault(run_id, set()).add(signal)
        try:
            yield signal
        finally:
            signals = self._signals[run_id]
            signals.discard(signal)
            if not signals:
                del self._signals[run_id]

    def notify(self, run_id: UUID) -> None:
        for signal in self._signals.get(run_id, ()):
            signal.set()

    def open(self) -> None:
        self.closed = False

    def close(self) -> None:
        """Wake every subscriber so that it can finish."""
        self.closed = True
        for run_id in self._signals:
            self.notify(run_id)

    @property
    def subscriber_count(self) -> int:
        return sum(len(signals) for signals in self._signals.values())
