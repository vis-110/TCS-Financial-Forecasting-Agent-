"""
Pydantic schemas for the /forecast endpoint.

These models define the API contract — completely independent of the
SQLAlchemy ORM models in app/models/.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class ForecastGranularity(str, Enum):
    """Time-series granularity of the requested forecast."""

    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"


class ForecastCategory(str, Enum):
    """Cost category to forecast."""

    INFRASTRUCTURE = "infrastructure"
    LICENSING = "licensing"
    HEADCOUNT = "headcount"
    OPERATIONS = "operations"
    TOTAL = "total"


class ConfidenceLevel(str, Enum):
    """Statistical confidence interval to include in the response."""

    LOW = "low"       # 80 %
    MEDIUM = "medium" # 90 %
    HIGH = "high"     # 95 %


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


class ForecastRequest(BaseModel):
    """Request body for POST /api/v1/forecast.

    All fields are validated before the request reaches the route handler.
    """

    model_config = {"json_schema_extra": {
        "example": {
            "project_id": "PRJ-2024-001",
            "category": "infrastructure",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "granularity": "monthly",
            "confidence_level": "medium",
            "context_query": "What are the projected infrastructure costs for 2024?",
            "include_breakdown": True,
        }
    }}

    project_id: str = Field(
        min_length=1,
        max_length=100,
        description="Unique identifier of the project to forecast.",
    )
    category: ForecastCategory = Field(
        default=ForecastCategory.TOTAL,
        description="Cost category to forecast.",
    )
    start_date: date = Field(description="Inclusive start date for the forecast window.")
    end_date: date = Field(description="Inclusive end date for the forecast window.")
    granularity: ForecastGranularity = Field(
        default=ForecastGranularity.MONTHLY,
        description="Time granularity of returned data points.",
    )
    confidence_level: ConfidenceLevel = Field(
        default=ConfidenceLevel.MEDIUM,
        description="Confidence interval level.",
    )
    context_query: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional natural-language query for the RAG agent.",
    )
    include_breakdown: bool = Field(
        default=False,
        description="Whether to include a per-category cost breakdown.",
    )

    @field_validator("end_date")
    @classmethod
    def end_date_must_be_after_start(cls, end_date: date, info) -> date:
        start_date = info.data.get("start_date")
        if start_date and end_date <= start_date:
            raise ValueError("end_date must be strictly after start_date.")
        return end_date

    @model_validator(mode="after")
    def validate_date_range_not_too_large(self) -> ForecastRequest:
        delta = (self.end_date - self.start_date).days
        if delta > 1825:  # 5 years
            raise ValueError("Forecast window cannot exceed 5 years.")
        return self


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------


class ForecastDataPoint(BaseModel):
    """A single forecast value for a given period."""

    period: str = Field(description="ISO-formatted period label (e.g. '2024-01', '2024-Q1').")
    value: float = Field(description="Forecasted cost value.")
    lower_bound: float | None = Field(default=None, description="Lower confidence bound.")
    upper_bound: float | None = Field(default=None, description="Upper confidence bound.")


class ForecastBreakdown(BaseModel):
    """Per-category breakdown for a single period."""

    period: str
    categories: dict[str, float] = Field(
        description="Map of category name → forecasted value."
    )


class ForecastMetadata(BaseModel):
    """Metadata about how the forecast was generated."""

    model_used: str = Field(description="LLM model identifier.")
    documents_referenced: list[str] = Field(
        default_factory=list,
        description="Document names used by the RAG pipeline.",
    )
    confidence_interval: str = Field(description="Confidence interval percentage label.")
    generated_at: str = Field(description="ISO 8601 timestamp of generation.")
    agent_reasoning: str | None = Field(
        default=None,
        description="Optional chain-of-thought explanation from the agent.",
    )
    extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Reserved for additional metadata.",
    )


class ForecastResult(BaseModel):
    """Payload returned inside SuccessResponse[ForecastResult].

    This is the core forecast output — separated from the envelope so
    it can be reused by report or export endpoints.
    """

    project_id: str
    category: ForecastCategory
    granularity: ForecastGranularity
    start_date: date
    end_date: date
    data_points: list[ForecastDataPoint]
    breakdown: list[ForecastBreakdown] | None = None
    metadata: ForecastMetadata
