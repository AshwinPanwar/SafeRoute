"""Stop sequences applied by SafeRoute instead of the provider."""


class StopFilter:
    """Applies stop sequences locally, for sequences or models that the API would reject.

    The upstream stream is still read to its end: closing it early would lose the usage report,
    and so understate the cost of the request.
    """

    def __init__(self, sequences: list[str]) -> None:
        self._sequences = [s for s in sequences if s]
        self._held = ""
        self.hit = False

    def feed(self, text: str) -> str:
        if self.hit:
            return ""
        if not self._sequences:
            return text
        text = self._held + text
        self._held = ""
        cuts = [at for s in self._sequences if (at := text.find(s)) >= 0]
        if cuts:
            self.hit = True
            return text[: min(cuts)]
        # Hold back a tail that could still grow into a stop sequence.
        longest = min(len(text), max(map(len, self._sequences)) - 1)
        for size in range(longest, 0, -1):
            if any(s.startswith(text[-size:]) for s in self._sequences):
                self._held = text[-size:]
                return text[:-size]
        return text

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held
