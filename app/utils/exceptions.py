"""
Custom exception hierarchy for the TCS ForCost application.

All domain exceptions extend AppBaseException so callers can catch the
entire family with a single except clause.  Each exception maps to a
specific HTTP status code, which the global exception handler in
app/main.py uses to build a consistent error response.
"""

from __future__ import annotations

from http import HTTPStatus


class AppBaseException(Exception):
    """Root of the application exception hierarchy.

    Attributes:
        message:    Human-readable description of the error.
        status_code: HTTP status code to return to the client.
        error_code:  Machine-readable slug for programmatic handling.
        details:    Optional structured context (logged but may be redacted).
    """

    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    error_code: str = "INTERNAL_ERROR"

    def __init__(
        self,
        message: str = "An unexpected error occurred.",
        *,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"{self.__class__.__name__}("
            f"message={self.message!r}, "
            f"status_code={self.status_code}, "
            f"error_code={self.error_code!r})"
        )


# ---------------------------------------------------------------------------
# 400 Bad Request
# ---------------------------------------------------------------------------


class ValidationError(AppBaseException):
    """Raised when incoming request data fails semantic validation."""

    status_code = HTTPStatus.BAD_REQUEST
    error_code = "VALIDATION_ERROR"

    def __init__(self, message: str = "Invalid request data.", **kwargs) -> None:
        super().__init__(message, **kwargs)


# ---------------------------------------------------------------------------
# 401 Unauthorized
# ---------------------------------------------------------------------------


class AuthenticationError(AppBaseException):
    """Raised when authentication credentials are missing or invalid."""

    status_code = HTTPStatus.UNAUTHORIZED
    error_code = "AUTHENTICATION_ERROR"

    def __init__(self, message: str = "Authentication required.", **kwargs) -> None:
        super().__init__(message, **kwargs)


# ---------------------------------------------------------------------------
# 403 Forbidden
# ---------------------------------------------------------------------------


class AuthorizationError(AppBaseException):
    """Raised when an authenticated user lacks permission for the action."""

    status_code = HTTPStatus.FORBIDDEN
    error_code = "AUTHORIZATION_ERROR"

    def __init__(self, message: str = "Insufficient permissions.", **kwargs) -> None:
        super().__init__(message, **kwargs)


# ---------------------------------------------------------------------------
# 404 Not Found
# ---------------------------------------------------------------------------


class NotFoundError(AppBaseException):
    """Raised when a requested resource does not exist."""

    status_code = HTTPStatus.NOT_FOUND
    error_code = "NOT_FOUND"

    def __init__(self, resource: str = "Resource", resource_id: str | int | None = None, **kwargs) -> None:
        id_part = f" '{resource_id}'" if resource_id is not None else ""
        super().__init__(f"{resource}{id_part} not found.", **kwargs)


# ---------------------------------------------------------------------------
# 409 Conflict
# ---------------------------------------------------------------------------


class ConflictError(AppBaseException):
    """Raised when an operation conflicts with the current resource state."""

    status_code = HTTPStatus.CONFLICT
    error_code = "CONFLICT"

    def __init__(self, message: str = "Resource conflict.", **kwargs) -> None:
        super().__init__(message, **kwargs)


# ---------------------------------------------------------------------------
# 422 Unprocessable Entity
# ---------------------------------------------------------------------------


class ForecastError(AppBaseException):
    """Raised when the forecasting pipeline cannot produce a result."""

    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    error_code = "FORECAST_ERROR"

    def __init__(self, message: str = "Forecast could not be generated.", **kwargs) -> None:
        super().__init__(message, **kwargs)


# ---------------------------------------------------------------------------
# 429 Too Many Requests
# ---------------------------------------------------------------------------


class RateLimitError(AppBaseException):
    """Raised when a client exceeds the allowed request rate."""

    status_code = HTTPStatus.TOO_MANY_REQUESTS
    error_code = "RATE_LIMIT_EXCEEDED"

    def __init__(self, message: str = "Too many requests. Please try again later.", **kwargs) -> None:
        super().__init__(message, **kwargs)


# ---------------------------------------------------------------------------
# 500 Internal Server Error
# ---------------------------------------------------------------------------


class ServiceUnavailableError(AppBaseException):
    """Raised when a downstream dependency (LLM, DB, vector store) is unreachable."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    error_code = "SERVICE_UNAVAILABLE"

    def __init__(self, service: str = "downstream service", **kwargs) -> None:
        super().__init__(f"The {service} is currently unavailable.", **kwargs)


class DocumentProcessingError(AppBaseException):
    """Raised when PDF ingestion or chunking fails."""

    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    error_code = "DOCUMENT_PROCESSING_ERROR"

    def __init__(self, message: str = "Failed to process document.", **kwargs) -> None:
        super().__init__(message, **kwargs)
