"""Rolling one-minute request and token budget for one provider."""

from collections import deque
from dataclasses import dataclass

WINDOW_S = 60.0


@dataclass(slots=True)
class Reservation:
    at: float
    tokens: int


def _buffered(limit: int | None, ratio: float) -> int | None:
    return None if limit is None else max(1, int(limit * ratio))


class RateBudget:
    """Counts usage even when no limit is set, so the dashboard can show it."""

    def __init__(self, *, rpm: int | None, tpm: int | None, ratio: float) -> None:
        self.request_limit = _buffered(rpm, ratio)
        self.token_limit = _buffered(tpm, ratio)
        self._reservations: deque[Reservation] = deque()

    def used(self, now: float) -> tuple[int, int]:
        """Requests and tokens in the last minute."""
        while self._reservations and self._reservations[0].at <= now - WINDOW_S:
            self._reservations.popleft()
        return len(self._reservations), sum(r.tokens for r in self._reservations)

    def reserve(self, tokens: int, now: float) -> Reservation | None:
        requests_used, tokens_used = self.used(now)
        if self.request_limit is not None and requests_used + 1 > self.request_limit:
            return None
        if self.token_limit is not None and tokens_used + tokens > self.token_limit:
            return None
        reservation = Reservation(now, tokens)
        self._reservations.append(reservation)
        return reservation

    @staticmethod
    def correct(reservation: Reservation, actual_tokens: int) -> None:
        """Replace the estimate. The request itself was sent, so it still counts."""
        reservation.tokens = actual_tokens
