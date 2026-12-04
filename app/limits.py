"""ASGI middleware that bounds the request body before the app buffers it.

Starlette spools multipart uploads to disk before the route handler runs, so a
check inside the handler alone would only fire after the whole body was
received. This middleware rejects oversized requests up front via
Content-Length and also counts bytes as they arrive (covering chunked uploads
and lying Content-Length headers).
"""

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import MAX_UPLOAD_BYTES
from app.errors import (
    FileTooLargeError,
    RequestBodyTooLargeError,
    error_payload,
    too_large_message,
)


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = _content_length(scope)
        if declared is not None and declared > self.max_body_bytes:
            response = JSONResponse(
                status_code=413,
                content=error_payload(
                    FileTooLargeError.code, too_large_message(MAX_UPLOAD_BYTES)
                ),
            )
            await response(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise RequestBodyTooLargeError(MAX_UPLOAD_BYTES)
            return message

        await self.app(scope, limited_receive, send)


def _content_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None
