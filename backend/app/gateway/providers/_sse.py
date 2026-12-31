"""Incremental server-sent events parser (WHATWG event-stream format)."""

import codecs
from dataclasses import dataclass


@dataclass(slots=True)
class SSEvent:
    data: str
    event: str = "message"


class SSEParser:
    """Turns arbitrary network chunks into events.

    Chunk boundaries carry no meaning: they may split a UTF-8 character, a CRLF pair or a field.
    An event not yet closed by a blank line when the stream ends is discarded, as the spec
    requires, so a cut connection can never surface half an event.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._partial: list[str] = []
        self._after_cr = False
        self._at_start = True
        self._event = ""
        self._data: list[str] = []

    def feed(self, chunk: bytes) -> list[SSEvent]:
        text = self._decoder.decode(chunk)
        if not text:
            return []
        if self._at_start:
            self._at_start = False
            text = text.removeprefix("\ufeff")
        # A CR ends its line immediately; an LF arriving next belongs to the same line ending.
        if self._after_cr:
            text = text.removeprefix("\n")
            self._after_cr = False
        self._after_cr = text.endswith("\r")

        *complete, rest = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        events = []
        for line in complete:
            self._partial.append(line)
            event = self._line("".join(self._partial))
            self._partial.clear()
            if event:
                events.append(event)
        if rest:
            self._partial.append(rest)
        return events

    def _line(self, line: str) -> SSEvent | None:
        if not line:
            event = SSEvent("\n".join(self._data), self._event or "message") if self._data else None
            self._event, self._data = "", []
            return event
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "data":
            self._data.append(value)
        elif name == "event":
            self._event = value
        # An empty name is a comment. `id` and `retry` only matter to reconnecting clients.
        return None
