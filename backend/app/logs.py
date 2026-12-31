"""Structured JSON logs. Records carry metadata only: never prompts, tokens or keys."""

import json
import logging
import traceback
from contextvars import ContextVar
from datetime import UTC, datetime

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_STANDARD_FIELDS = frozenset(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "color_message",  # added by uvicorn
    "taskName",
}


def _describe_exception(exc: BaseException, include_messages: bool) -> list[dict]:
    """The exception and its causes. Frames show code locations, never argument values."""
    chain: list[dict] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        entry: dict = {
            "type": type(current).__name__,
            "frames": [
                f"{f.filename}:{f.lineno} {f.name}"
                for f in traceback.extract_tb(current.__traceback__)
            ],
        }
        if include_messages:
            entry["message"] = str(current)
        chain.append(entry)
        suppressed = None if current.__suppress_context__ else current.__context__
        current = current.__cause__ or suppressed
    return chain


class JsonFormatter(logging.Formatter):
    def __init__(self, *, include_exception_messages: bool) -> None:
        super().__init__()
        # Validation and database errors quote the offending values, which can be user text.
        self._include_messages = include_exception_messages

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        entry |= {k: v for k, v in vars(record).items() if k not in _STANDARD_FIELDS}
        if record.exc_info and record.exc_info[1]:
            entry["exception"] = _describe_exception(record.exc_info[1], self._include_messages)
        return json.dumps(entry, default=str, ensure_ascii=False)


def configure_logging(*, production: bool) -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler.formatter, JsonFormatter):
            root.removeHandler(handler)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter(include_exception_messages=not production))
    root.addHandler(handler)
    root.setLevel(logging.INFO)

    for name in ("uvicorn", "uvicorn.error"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True
    # Replaced by the access record in app.middleware, which has the request ID.
    logging.getLogger("uvicorn.access").disabled = True
    # These log full request URLs at INFO, and a provider URL may contain a key.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
