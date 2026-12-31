"""JSON parsing for text written by a model or a caller."""

import json
import math
from typing import Any


def _finite(number: str) -> float:
    value = float(number)
    if not math.isfinite(value):  # "1e999" is valid JSON, but reads as infinity
        raise ValueError(f"{number[:20]} is too large")
    return value


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def loads(text: str) -> Any:
    """Like `json.loads`, but any value that could not be written back as JSON is a ValueError."""
    try:
        return json.loads(text, parse_float=_finite, parse_constant=_reject_constant)
    except RecursionError:
        raise ValueError("nested too deeply") from None
