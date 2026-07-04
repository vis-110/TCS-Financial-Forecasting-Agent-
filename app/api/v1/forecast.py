"""
Forecast router — POST /api/v1/forecast

Receives a ForecastRequest, delegates to ForecastService (which runs the
FinancialForecastAgent pipeline), persists the result to MySQL, and returns
a SuccessResponse[ForecastResponse].

Flow
----
1.  FastAPI validates the incoming request body via Pydantic (ForecastRequest).
2.  The route handler logs the incoming request with its correlation ID.
3.  ForecastService.generate() is awaited:
    a.  Resolves PDF report paths from the documents directory.
    b.  Runs FinancialForecastAgent in a thread-pool executor.
    c.  Maps PipelineResult → ForecastResponse.
    d.  Persists a ForecastLog row to MySQL (success or failure).
4.  The ForecastResponse is wrapped in a SuccessResponse envelope and returned.

Error mapping
-------------
ForecastError            → 422 Unprocessable Entity
ServiceUnavailableError  → 503 Service Unavailable
DocumentProcessingError  → 422 Unprocessable Entity
Any other Exception      → 500 Internal Server Error (handled by middleware)
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import ApiKeyDep, DbSessionDep, RequestIdDep, SettingsDep
from app.db.database import get_db_session
from app.schemas.common import ErrorDetail, ErrorResponse, SuccessResponse
from app.schemas.forecast import ForecastRequest
from app.schemas.forecast_response import ForecastResponse
from app.services.forecast_service import ForecastService
from app.utils.exceptions import (
    DocumentProcessingError,
    ForecastError,
    ServiceUnavailableError,
)
from app.utils.logger import get_logger

router = APIRouter(prefix="/forecast", tags=["Forecast"])
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# POST /forecast
# ---------------------------------------------------------------------------


@router.post(
    "",
    response_model=SuccessResponse[ForecastResponse],
    status_code=status.HTTP_200_OK,
    summary="Generate financial forecast",
    description=(
        "Runs the 6-step FinancialForecastAgent pipeline:\n\n"
        "1. Load quarterly report PDFs\n"
        "2. Extract financial metrics (FinancialDataExtractorTool)\n"
        "3. Load transcript FAISS vector index\n"
        "4. Analyse transcripts (QualitativeAnalysisTool)\n"
        "5. Combine quantitative + qualitative findings\n"
        "6. Generate structured ForecastResponse via LLM with structured output\n\n"
        "The result is persisted to MySQL and returned as JSON."
    ),
    responses={
        status.HTTP_200_OK: {
            "description": "Forecast generated successfully.",
            "model": SuccessResponse[ForecastResponse],
        },
        status.HTTP_422_UNPROCESSABLE_ENTITY: {
            "description": "Forecast could not be generated from available data.",
            "model": ErrorResponse,
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "A required downstream service (LLM, vector store) is unavailable.",
            "model": ErrorResponse,
        },
    },
)
async def create_forecast(
    payload: ForecastRequest,
    settings: SettingsDep,
    request_id: RequestIdDep,
    _api_key: ApiKeyDep,
    session: AsyncSession = Depends(get_db_session),
) -> SuccessResponse[ForecastResponse]:
    """Handle POST /api/v1/forecast.

    All heavy lifting is delegated to ForecastService.  The route handler
    is intentionally thin — its only job is to:
    * Log the incoming request.
    * Call the service.
    * Map service exceptions to HTTP responses.
    * Log the outcome with timing.
    * Return the response envelope.
    """
    wall_start = time.perf_counter()

    logger.info(
        "POST /forecast — request received",
        extra={
            "request_id": request_id,
            "project_id": payload.project_id,
            "category": payload.category.value,
            "granularity": payload.granularity.value,
            "start_date": str(payload.start_date),
            "end_date": str(payload.end_date),
            "context_query": payload.context_query,
        },
    )

    try:
        service = ForecastService(session=session, settings=settings)
        forecast_response: ForecastResponse = await service.generate(
            payload,
            request_id=request_id,
        )

    except ForecastError as exc:
        elapsed = _elapsed_ms(wall_start)
        logger.warning(
            "POST /forecast — ForecastError (422)",
            extra={
                "request_id": request_id,
                "exc_message": exc.message,
                "elapsed_ms": elapsed,
            },
        )
        # Re-raise so the global exception handler returns 422.
        raise

    except ServiceUnavailableError as exc:
        elapsed = _elapsed_ms(wall_start)
        logger.error(
            "POST /forecast — ServiceUnavailableError (503)",
            extra={
                "request_id": request_id,
                "exc_message": exc.message,
                "elapsed_ms": elapsed,
            },
        )
        # Re-raise so the global exception handler returns 503.
        raise

    except DocumentProcessingError as exc:
        elapsed = _elapsed_ms(wall_start)
        logger.error(
            "POST /forecast — DocumentProcessingError (422)",
            extra={
                "request_id": request_id,
                "exc_message": exc.message,
                "elapsed_ms": elapsed,
            },
        )
        raise ForecastError(exc.message, details=exc.details) from exc

    except Exception as exc:
        elapsed = _elapsed_ms(wall_start)
        logger.exception(
            "POST /forecast — unexpected error (500)",
            extra={
                "request_id": request_id,
                "elapsed_ms": elapsed,
            },
        )
        raise ForecastError(
            f"An unexpected error occurred while generating the forecast: {exc}",
            details={"request_id": request_id},
        ) from exc

    elapsed = _elapsed_ms(wall_start)
    logger.info(
        "POST /forecast — success",
        extra={
            "request_id": request_id,
            "project_id": payload.project_id,
            "company": forecast_response.company,
            "analysis_period": forecast_response.analysis_period,
            "confidence_score": forecast_response.confidence_score,
            "elapsed_ms": elapsed,
        },
    )

    return SuccessResponse[ForecastResponse](
        message="Forecast generated successfully.",
        data=forecast_response,
    )


# ---------------------------------------------------------------------------
# Internal utility
# ---------------------------------------------------------------------------


def _elapsed_ms(start: float) -> float:
    """Return milliseconds elapsed since ``start`` (from time.perf_counter())."""
    return round((time.perf_counter() - start) * 1000, 2)
