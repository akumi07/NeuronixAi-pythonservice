"""Correlation id: reuse the caller's X-Correlation-Id or create one, and return it."""

import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.logging_setup import correlation_id_var

HEADER = "X-Correlation-Id"
SAFE_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")  # the same rule as in Java
log = logging.getLogger("app.request")


class CorrelationIdMiddleware:
    """Runs around every request, like a Spring filter. Written so that streamed answers pass through at once."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        received = Headers(scope=scope).get(HEADER, "")
        correlation_id = received if SAFE_ID.fullmatch(received) else str(uuid.uuid4())
        token = correlation_id_var.set(correlation_id)
        start = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[HEADER] = correlation_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
            log.info("%s %s took %sms", scope["method"], scope["path"], elapsed_ms)
            correlation_id_var.reset(token)
