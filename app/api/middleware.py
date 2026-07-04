"""
Application middleware.

RequestLoggingMiddleware  — attaches a unique request ID, logs every
                            inbound request and outbound response with
                            latency, and propagates the request ID as a
                            response header.

All custom domain exceptions are caught and converted to a structured
ErrorResponse in the global exception handlers registered in app/main.py.
"""

from __future__ import annotations

import time
import uuid

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError as PydanticValidationError
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.schemas.common import ErrorDetail, ErrorResponse
from app.utils.exceptions import AppBaseException
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Header name used to propagate the request trace ID.
REQUEST_ID_HEADER = "X-Request-ID"


# ---------------------------------------------------------------------------
# Request logging middleware
# ---------------------------------------------------------------------------


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Starlette middleware that logs every HTTP request and response.

    For each request it:
    * Generates (or forwards) a unique request ID.
    * Attaches the ID to ``request.state.request_id`` so route handlers
      can include it in their own log lines.
    * Logs the incoming request at INFO level.
    * Measures end-to-end latency.
    * Logs the outgoing response at INFO (success) or WARNING (4xx/5xx).
    * Adds ``X-Request-ID`` and ``X-Process-Time-Ms`` to the response headers.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid.uuid4())
        request.state.request_id = request_id

        logger.info(
            "Request started",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "query": str(request.query_params),
                "client_ip": _get_client_ip(request),
            },
        )

        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # Unhandled exceptions are logged here; the exception handlers
            # registered on the FastAPI app produce the actual error response.
            logger.exception(
                "Unhandled exception during request",
                extra={"request_id": request_id},
            )
            raise
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        log_fn = logger.warning if response.status_code >= 400 else logger.info
        log_fn(
            "Request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": elapsed_ms,
            },
        )

        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response


# ---------------------------------------------------------------------------
# Global exception handlers
# ---------------------------------------------------------------------------


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all custom exception handlers to the FastAPI application.

    Call this once inside the app factory in app/main.py.
    """

    @app.exception_handler(AppBaseException)
    async def handle_app_exception(
        request: Request, exc: AppBaseException
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "")
        logger.warning(
            "Application exception",
            extra={
                "request_id": request_id,
                "error_code": exc.error_code,
                "exc_message": exc.message,
                "details": exc.details,
                "status_code": exc.status_code,
            },
        )
        body = ErrorResponse(
            error=ErrorDetail(
                error_code=exc.error_code,
                message=exc.message,
                details=exc.details,
            )
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=body.model_dump(),
            headers={REQUEST_ID_HEADER: request_id},
        )

    @app.exception_handler(PydanticValidationError)
    async def handle_pydantic_validation_error(
        request: Request, exc: PydanticValidationError
    ) -> JSONResponse:
        """Catch Pydantic validation errors raised outside of FastAPI's own
        request-parsing layer (e.g. inside services or tools)."""
        request_id = getattr(request.state, "request_id", "")
        body = ErrorResponse(
            error=ErrorDetail(
                error_code="VALIDATION_ERROR",
                message="Data validation failed.",
                details={"errors": exc.errors()},
            )
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=body.model_dump(),
            headers={REQUEST_ID_HEADER: request_id},
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_exception(
        request: Request, exc: Exception
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "")
        logger.exception(
            "Unhandled exception",
            extra={"request_id": request_id},
        )
        body = ErrorResponse(
            error=ErrorDetail(
                error_code="INTERNAL_ERROR",
                message="An unexpected error occurred. Please try again later.",
            )
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(),
            headers={REQUEST_ID_HEADER: request_id},
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_client_ip(request: Request) -> str:
    """Extract the real client IP, respecting common reverse-proxy headers."""
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    if request.client:
        return request.client.host
    return "unknown"
