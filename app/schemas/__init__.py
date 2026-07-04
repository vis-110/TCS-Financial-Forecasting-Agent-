"""Pydantic schemas package — API request/response contracts."""

from app.schemas.common import (
    ErrorDetail,
    ErrorResponse,
    PaginatedResponse,
    PaginationMeta,
    SuccessResponse,
)
from app.schemas.forecast import (
    ConfidenceLevel,
    ForecastBreakdown,
    ForecastCategory,
    ForecastDataPoint,
    ForecastGranularity,
    ForecastMetadata,
    ForecastRequest,
    ForecastResult,
)
from app.schemas.forecast_response import (
    ConfidenceScore,
    ForecastDimension,
    ForecastResponse,
    ForecastSection,
    FinancialSummary,
    ManagementOutlook,
    OpportunityItem,
    RiskItem,
    SentimentLabel,
    SourceReference,
    TrendDirection,
)
from app.schemas.health import ComponentHealth, ComponentStatus, HealthResponse

__all__ = [
    # common
    "ErrorDetail",
    "ErrorResponse",
    "PaginatedResponse",
    "PaginationMeta",
    "SuccessResponse",
    # forecast (API contract)
    "ConfidenceLevel",
    "ForecastBreakdown",
    "ForecastCategory",
    "ForecastDataPoint",
    "ForecastGranularity",
    "ForecastMetadata",
    "ForecastRequest",
    "ForecastResult",
    # forecast_response (agent output)
    "ConfidenceScore",
    "FinancialSummary",
    "ForecastDimension",
    "ForecastResponse",
    "ForecastSection",
    "ManagementOutlook",
    "OpportunityItem",
    "RiskItem",
    "SentimentLabel",
    "SourceReference",
    "TrendDirection",
    # health
    "ComponentHealth",
    "ComponentStatus",
    "HealthResponse",
]
