"""Pure ASGI middleware.

Starlette's BaseHTTPMiddleware is avoided because it relays the body through a second task, which
interferes with streaming and hides client disconnects from the endpoint.
"""

import logging
import time
from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.errors import error_response
from app.logs import request_id_var

logger = logging.getLogger("saferoute.http")

REQUEST_ID_HEADER = "X-Request-ID"
UPLOAD_PATH = "/api/documents"
MAX_BODY_BYTES = 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024


class RequestContext:
    """Outermost layer: assigns the request ID and writes one access record per request.

    A client-supplied X-Request-ID is ignored. The ID is the primary key of `llm_requests`, so
    accepting one would let a caller cause collisions. Endpoints read it from
    `request.state.request_id`; one that sets the header itself wins.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4()
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_var.set(str(request_id))
        started = time.perf_counter()
        status: int | None = None
        logged_id = str(request_id)

        async def send_with_id(message: Message) -> None:
            nonlocal status, logged_id
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers.setdefault(REQUEST_ID_HEADER, str(request_id))
                logged_id = headers[REQUEST_ID_HEADER]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            request_id_var.set(logged_id)
            logger.info(
                "request",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,  # null when the client left before a response started
                    "duration_ms": round((time.perf_counter() - started) * 1000),
                },
            )
            request_id_var.reset(token)


class CatchErrors:
    """Turns an unexpected exception into a generic 500.

    Starlette's own handler runs outside all user middleware, so its response would have no CORS
    headers and a browser could not read it.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def track_start(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, track_start)
        except Exception:
            if started:
                # Too late for a status code. Closing the connection tells the client it failed.
                raise
            logger.exception("unhandled error")
            response = error_response(500, "Something went wrong on our side.")
            await response(scope, receive, send)


class BodyLimit:
    """Rejects oversized bodies by Content-Length, and counts bytes when it is absent."""

    def __init__(self, app: ASGIApp, *, max_upload_bytes: int) -> None:
        self.app = app
        self.max_upload_bytes = max_upload_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        is_upload = scope["method"] == "POST" and scope["path"] == UPLOAD_PATH
        allowed = self.max_upload_bytes + MULTIPART_OVERHEAD_BYTES if is_upload else MAX_BODY_BYTES
        shown = self.max_upload_bytes if is_upload else MAX_BODY_BYTES
        message = f"The request is too large. The limit is {shown / 1024 / 1024:g} MB."

        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdecimal() and int(declared) > allowed:
            await error_response(413, message)(scope, receive, send)
            return

        received = 0

        async def counted_receive() -> Message:
            nonlocal received
            event = await receive()
            if event["type"] == "http.request":
                received += len(event.get("body", b""))
                if received > allowed:
                    # FastAPI re-raises HTTPException from body parsing unchanged.
                    raise HTTPException(413, message)
            return event

        await self.app(scope, counted_receive, send)
