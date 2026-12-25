"""Correlation id: reuse the caller's X-Correlation-Id or create one, and return it."""

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.logging_setup import correlation_id_var

HEADER = "X-Correlation-Id"
log = logging.getLogger("app.request")


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Runs around every request, like a Spring OncePerRequestFilter."""

    async def dispatch(self, request: Request, call_next) -> Response:
        correlation_id = request.headers.get(HEADER) or str(uuid.uuid4())
        token = correlation_id_var.set(correlation_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
            log.info("%s %s took %sms", request.method, request.url.path, elapsed_ms)
            correlation_id_var.reset(token)
        response.headers[HEADER] = correlation_id
        return response