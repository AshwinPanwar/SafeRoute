"""Circuit breaker for one provider: closed, open or half-open, with a single probe."""

from collections import deque
from dataclasses import dataclass
from typing import Literal

BreakerState = Literal["closed", "open", "half_open"]


@dataclass(frozen=True, slots=True)
class Permit:
    """Permission for one call. The epoch ties its result to the state it was granted in."""

    epoch: int
    probe: bool


class CircuitBreaker:
    """Every method takes `now`, so there are no timers: Open becomes Half-Open when next read.

    A slow call can finish after the breaker has changed state. Its permit then has an old epoch
    and its result is ignored, so a success from before an outage cannot close the breaker, and a
    late failure cannot reopen one that has recovered.
    """

    def __init__(self, *, threshold: int, window_s: float, open_s: float) -> None:
        self._threshold = threshold
        self._window_s = window_s
        self._open_s = open_s
        self._failures: deque[float] = deque()
        self._opened_at: float | None = None
        self._probing = False
        self._epoch = 0

    def state(self, now: float) -> BreakerState:
        if self._opened_at is None:
            return "closed"
        return "open" if now < self._opened_at + self._open_s else "half_open"

    def available(self, now: float) -> bool:
        state = self.state(now)
        return state == "closed" or (state == "half_open" and not self._probing)

    def acquire(self, now: float) -> Permit | None:
        if not self.available(now):
            return None
        probe = self.state(now) == "half_open"
        self._probing = probe
        return Permit(self._epoch, probe)

    def succeed(self, permit: Permit) -> None:
        if permit.epoch == self._epoch and permit.probe:
            self.reset()

    def fail(self, permit: Permit, now: float) -> None:
        if permit.epoch != self._epoch:
            return
        if permit.probe:
            self._open(now)
            return
        self._failures.append(now)
        if self.failures_in_window(now) >= self._threshold:
            self._open(now)

    def release(self, permit: Permit) -> None:
        """The call says nothing about provider health. A probe hands its slot back."""
        if permit.epoch == self._epoch and permit.probe:
            self._probing = False

    def reset(self) -> None:
        self._failures.clear()
        self._opened_at = None
        self._probing = False
        self._epoch += 1

    def _open(self, now: float) -> None:
        self.reset()
        self._opened_at = now

    def failures_in_window(self, now: float) -> int:
        while self._failures and self._failures[0] <= now - self._window_s:
            self._failures.popleft()
        return len(self._failures)

    def open_remaining_s(self, now: float) -> float:
        if self._opened_at is None:
            return 0.0
        return max(0.0, self._opened_at + self._open_s - now)
