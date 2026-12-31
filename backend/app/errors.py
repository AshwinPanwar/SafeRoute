"""One error envelope for every non-2xx response: {"error": {"type", "message", ...}}."""

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.gateway.types import GatewayError

_TYPES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    410: "gone",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    503: "unavailable",
}


def error_response(
    status: int,
    message: str,
    *,
    type: str | None = None,
    headers: dict[str, str] | None = None,
    **extra: Any,
) -> JSONResponse:
    fallback = "internal_error" if status >= 500 else "request_error"
    error = {"type": type or _TYPES.get(status, fallback), "message": message, **extra}
    return JSONResponse({"error": error}, status_code=status, headers=headers)


async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
    """`detail` is a message, or a dict with `message` and optional `type` and extra fields."""
    headers = dict(exc.headers) if exc.headers else None
    if isinstance(exc.detail, dict):
        fields = {"message": "Request failed.", **exc.detail}
        return error_response(exc.status_code, headers=headers, **fields)
    return error_response(exc.status_code, str(exc.detail), headers=headers)


async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Pydantic's `input` and `ctx` echo what was sent, which may be a password or a prompt.
    fields = [
        {"field": ".".join(str(p) for p in e["loc"][1:]) or str(e["loc"][0]), "message": e["msg"]}
        for e in exc.errors()
    ]
    message = "; ".join(f"{f['field']}: {f['message']}" for f in fields[:3])
    if request.url.path.startswith("/v1/"):
        # OpenAI clients expect 400 for an invalid request.
        return error_response(400, message, type="invalid_request_error", fields=fields)
    return error_response(422, message, fields=fields)


async def _gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
    return error_response(exc.status, exc.message, type=exc.kind, attempts=exc.attempts)


def install_error_handlers(app: FastAPI) -> None:
    """Unexpected exceptions are handled by `middleware.CatchErrors`, inside the CORS layer."""
    app.add_exception_handler(HTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(GatewayError, _gateway_error)
