"""
Common response envelope schemas shared across all API versions.

Every endpoint wraps its payload in one of these envelopes so clients
always receive a consistent top-level structure.
"""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

DataT = TypeVar("DataT")


class SuccessResponse(BaseModel, Generic[DataT]):
    """Generic success envelope.

    Example::

        {
          "success": true,
          "message": "OK",
          "data": { ... }
        }
    """

    success: bool = True
    message: str = "OK"
    data: DataT


class ErrorDetail(BaseModel):
    """Structured error payload returned inside an ErrorResponse."""

    error_code: str = Field(description="Machine-readable error slug.")
    message: str = Field(description="Human-readable description.")
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured context (field errors, trace IDs, etc.).",
    )


class ErrorResponse(BaseModel):
    """Standard error envelope.

    Example::

        {
          "success": false,
          "error": {
            "error_code": "VALIDATION_ERROR",
            "message": "Invalid date range.",
            "details": {}
          }
        }
    """

    success: bool = False
    error: ErrorDetail


class PaginationMeta(BaseModel):
    """Pagination metadata attached to list responses."""

    page: int = Field(ge=1, description="Current page (1-indexed).")
    page_size: int = Field(ge=1, le=500, description="Items per page.")
    total_items: int = Field(ge=0)
    total_pages: int = Field(ge=0)


class PaginatedResponse(BaseModel, Generic[DataT]):
    """Paginated list envelope."""

    success: bool = True
    message: str = "OK"
    data: list[DataT]
    pagination: PaginationMeta
