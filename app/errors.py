"""Every error leaves the service in the contract's ErrorResponse shape (same as Java)."""

import logging
from datetime import UTC, datetime
from http import HTTPStatus

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.contracts import ErrorResponse

log = logging.getLogger("app.errors")


def _error(
    request: Request, status: int, message: str, field_errors: dict[str, str] | None = None
) -> JSONResponse:
    body = ErrorResponse(
        timestamp=datetime.now(UTC),
        status=status,
        error=HTTPStatus(status).name,
        message=message,
        path=request.url.path,
        field_errors=field_errors,
    )
    return JSONResponse(
        status_code=status,
        content=body.model_dump(by_alias=True, mode="json", exclude_none=True),
    )


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return _error(request, exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default is 422; our contract says 400 with fieldErrors, like Java.
        field_errors = {
            ".".join(str(p) for p in err["loc"] if p != "body"): err["msg"]
            for err in exc.errors()
        }
        return _error(request, 400, "Request has invalid fields", field_errors)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        log.exception("Unhandled error")  # full stack trace goes to the log only
        return _error(request, 500, "Something went wrong")