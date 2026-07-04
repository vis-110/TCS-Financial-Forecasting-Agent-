"""
SQLAlchemy ORM models.

ForecastLog — persists every forecast request and response to MySQL.
One row = one POST /forecast call.

Column design principles
------------------------
* request_payload  — full JSON of the incoming ForecastRequest (audit trail).
* response_payload — full JSON of the ForecastResponse returned to the client.
* error_detail     — populated only on failure; null on success.
* execution_ms     — wall-clock time of the agent pipeline in milliseconds.
* status           — 'success' | 'partial' | 'failed'.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Index, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.database import Base


def _utcnow() -> datetime:
    """Return timezone-aware UTC datetime (Python 3.11+ compatible)."""
    return datetime.now(timezone.utc)


class ForecastLog(Base):
    """Persistent log of every forecast request and its response.

    Table: forecast_logs

    Indexes
    -------
    * ix_forecast_logs_request_id  — fast lookup by tracing ID.
    * ix_forecast_logs_company     — filter by company name.
    * ix_forecast_logs_status      — filter success/failed runs.
    * ix_forecast_logs_created_at  — range queries / cleanup jobs.
    """

    __tablename__ = "forecast_logs"

    # ------------------------------------------------------------------
    # Primary key
    # ------------------------------------------------------------------

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
        comment="Auto-increment surrogate key.",
    )

    # ------------------------------------------------------------------
    # Tracing
    # ------------------------------------------------------------------

    request_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
        default=lambda: str(uuid.uuid4()),
        comment="Correlation ID from the X-Request-ID header.",
    )

    # ------------------------------------------------------------------
    # Request metadata
    # ------------------------------------------------------------------

    company: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
        index=True,
        comment="Company name extracted from the request or forecast response.",
    )
    analysis_period: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
        comment="Period being analysed, e.g. 'Q3 FY2024'.",
    )
    report_paths: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="JSON array of report file paths passed to the agent.",
    )
    vector_store_path: Mapped[str | None] = mapped_column(
        String(512),
        nullable=True,
        comment="FAISS index path used by the agent.",
    )

    # ------------------------------------------------------------------
    # Full request / response payloads (for audit and replay)
    # ------------------------------------------------------------------

    request_payload: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Full JSON of the incoming API request body.",
    )
    response_payload: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Full JSON of the ForecastResponse returned to the client.",
    )

    # ------------------------------------------------------------------
    # Execution metrics
    # ------------------------------------------------------------------

    execution_ms: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="Total wall-clock execution time of the agent pipeline in milliseconds.",
    )
    steps_completed: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        comment="Number of pipeline steps that completed successfully (0–6).",
    )
    confidence_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
        comment="confidence_score field from ForecastResponse (0–100).",
    )

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="success",
        index=True,
        comment="'success' | 'partial' | 'failed'",
    )
    error_detail: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Error message / traceback on failure; null on success.",
    )

    # ------------------------------------------------------------------
    # Timestamps
    # ------------------------------------------------------------------

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
        index=True,
        comment="UTC timestamp when the request was received.",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
        comment="UTC timestamp of the last update (set on error update).",
    )

    # ------------------------------------------------------------------
    # Additional indexes
    # ------------------------------------------------------------------

    __table_args__ = (
        Index("ix_forecast_logs_company_period", "company", "analysis_period"),
    )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"ForecastLog(id={self.id}, request_id={self.request_id!r}, "
            f"company={self.company!r}, status={self.status!r}, "
            f"execution_ms={self.execution_ms})"
        )
