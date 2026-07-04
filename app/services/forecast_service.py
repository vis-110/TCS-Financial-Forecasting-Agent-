"""
ForecastService — orchestration layer between the FastAPI endpoint and
the FinancialForecastAgent.

Responsibilities
----------------
1. Accept a ForecastRequest from the route handler.
2. Resolve report paths and vector-store path from settings / request.
3. Run the FinancialForecastAgent pipeline in a thread-pool executor
   (the agent is synchronous; we must not block the async event loop).
4. Map the PipelineResult → ForecastResponse (the public API schema).
5. Persist a ForecastLog row to MySQL — on success and on failure.
6. Measure and log wall-clock execution time.
7. Raise typed exceptions (ForecastError, ServiceUnavailableError) so
   the route handler can return the correct HTTP status code.

Usage
-----
    service = ForecastService(session=db_session, settings=settings)
    response = await service.generate(payload, request_id=request_id)
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.financial_agent import FinancialForecastAgent, PipelineResult
from app.db.models import ForecastLog
from app.schemas.financial_metrics import FinancialMetrics
from app.schemas.forecast_response import (
    FinancialSummary,
    ForecastDimension,
    ForecastResponse,
    ForecastSection,
    ManagementOutlook,
    OpportunityItem,
    RiskItem,
    SentimentLabel,
    SourceReference,
    TrendDirection,
)
from app.schemas.forecast import ForecastRequest
from app.schemas.forecast_report import ForecastReport, ForecastConfidence
from app.schemas.qualitative_analysis import QualitativeAnalysis
from app.utils.config import Settings, get_settings
from app.utils.exceptions import DocumentProcessingError, ForecastError, ServiceUnavailableError
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Module-level cache — avoids re-reading 42 MB of PDFs + re-running GPT-4o
# metric extraction on every single request.
#
# Cache key = frozenset of (path, mtime) tuples so the cache is invalidated
# automatically whenever a PDF file is replaced or updated.
# ---------------------------------------------------------------------------

_pdf_text_cache: dict[frozenset, list[str]] = {}      # key → list[raw_text]
_metrics_cache: dict[frozenset, FinancialMetrics] = {} # key → FinancialMetrics


def _cache_key(paths: list[Path]) -> frozenset:
    """Build a cache key from file paths + modification times."""
    return frozenset(
        (str(p), p.stat().st_mtime) for p in paths if p.exists()
    )


class ForecastService:
    """Async service that runs the FinancialForecastAgent and persists the result.

    Args:
        session:  AsyncSession injected from the FastAPI dependency system.
        settings: Application settings (defaults to singleton from get_settings()).
    """

    def __init__(
        self,
        session: AsyncSession,
        settings: Settings | None = None,
    ) -> None:
        self._session = session
        self._settings = settings or get_settings()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def generate(
        self,
        payload: ForecastRequest,
        *,
        request_id: str = "",
    ) -> ForecastResponse:
        """Run the full forecast pipeline and return a ForecastResponse.

        Steps:
            1. Resolve file paths from payload / settings.
            2. Build the agent.
            3. Run agent in a thread-pool executor (non-blocking).
            4. Map PipelineResult → ForecastResponse.
            5. Persist ForecastLog to MySQL.
            6. Return ForecastResponse.

        Raises:
            ForecastError:           Pipeline completed but produced no forecast.
            ServiceUnavailableError: LLM or vector-store is unreachable.
            DocumentProcessingError: Re-raised with HTTP 422.
        """
        logger.info(
            "ForecastService.generate — start",
            extra={
                "request_id": request_id,
                "project_id": payload.project_id,
            },
        )

        report_paths = self._resolve_report_paths(payload)

        # Anchor the FAISS index path to the project root via __file__
        # so it resolves correctly regardless of the working directory.
        _project_root = Path(__file__).resolve().parent.parent.parent
        _raw_vs_path = Path(self._settings.FAISS_INDEX_PATH)
        vector_store_path = (
            _raw_vs_path if _raw_vs_path.is_absolute()
            else _project_root / _raw_vs_path
        )

        log = ForecastLog(
            request_id=request_id,
            company=None,         # filled in after pipeline
            analysis_period=None, # filled in after pipeline
            report_paths=json.dumps([str(p) for p in report_paths]),
            vector_store_path=str(vector_store_path),
            request_payload=payload.model_dump_json(),
            status="failed",      # pessimistic default; updated on success
        )
        self._session.add(log)
        # Flush to obtain the auto-increment id for logging, but don't commit yet.
        await self._session.flush()
        logger.debug("ForecastLog row created with id=%d", log.id)

        start_time = time.perf_counter()
        pipeline_result: PipelineResult | None = None

        try:
            pipeline_result = await self._run_agent(report_paths, vector_store_path)
        except ServiceUnavailableError as exc:
            execution_ms = _elapsed_ms(start_time)
            await self._update_log_failure(log, exc.message, execution_ms, pipeline_result)
            logger.error(
                "ForecastService — ServiceUnavailableError",
                extra={"request_id": request_id, "exc_message": exc.message},
            )
            raise
        except DocumentProcessingError as exc:
            execution_ms = _elapsed_ms(start_time)
            await self._update_log_failure(log, exc.message, execution_ms, pipeline_result)
            logger.error(
                "ForecastService — DocumentProcessingError",
                extra={"request_id": request_id, "exc_message": exc.message},
            )
            raise ForecastError(exc.message, details=exc.details) from exc
        except Exception as exc:
            execution_ms = _elapsed_ms(start_time)
            await self._update_log_failure(log, str(exc), execution_ms, pipeline_result)
            logger.exception(
                "ForecastService — unexpected error",
                extra={"request_id": request_id},
            )
            raise ForecastError(
                f"Unexpected error during forecast: {exc}",
                details={"request_id": request_id},
            ) from exc

        execution_ms = _elapsed_ms(start_time)

        if not pipeline_result.succeeded:
            error_msg = "; ".join(
                f"{k}: {v}" for k, v in pipeline_result.errors.items()
            )
            await self._update_log_failure(log, error_msg, execution_ms, pipeline_result)
            raise ForecastError(
                "Agent pipeline completed but did not produce a forecast.",
                details={"errors": pipeline_result.errors, "request_id": request_id},
            )

        # Map PipelineResult → ForecastResponse
        forecast_response = _map_to_forecast_response(pipeline_result, payload)

        # Persist success
        log.status = "success"
        log.execution_ms = execution_ms
        log.steps_completed = len(pipeline_result.steps_completed)
        log.confidence_score = forecast_response.confidence_score
        log.company = forecast_response.company
        log.analysis_period = forecast_response.analysis_period
        log.response_payload = forecast_response.to_json()
        # updated_at handled by SQLAlchemy onupdate

        logger.info(
            "ForecastService.generate — complete",
            extra={
                "request_id": request_id,
                "execution_ms": round(execution_ms, 1),
                "steps_completed": len(pipeline_result.steps_completed),
                "confidence_score": forecast_response.confidence_score,
                "company": forecast_response.company,
            },
        )

        return forecast_response

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_report_paths(self, payload: ForecastRequest) -> list[Path]:
        """Resolve the PDF paths to pass to the agent.

        Scans the ``documents/reports/`` subfolder under the project root for
        PDF files.  The path is always resolved relative to this source file
        so the server works correctly regardless of the working directory
        uvicorn is launched from or any OS-level DOCUMENTS_DIR env var.

        Later, the ForecastRequest can carry explicit paths/document IDs.
        """
        # Anchor to the project root (three levels up from this file:
        # app/services/forecast_service.py → app/services → app → project root)
        _project_root = Path(__file__).resolve().parent.parent.parent

        # Primary: use the reports subfolder directly (most reliable).
        reports_subdir = _project_root / "documents" / "reports"

        # Fallback: honour DOCUMENTS_DIR setting if the reports subfolder
        # doesn't exist (e.g. custom deployment layout).
        raw_docs_dir = Path(self._settings.DOCUMENTS_DIR)
        if not raw_docs_dir.is_absolute():
            raw_docs_dir = _project_root / raw_docs_dir
        docs_dir = reports_subdir if reports_subdir.exists() else raw_docs_dir

        if not docs_dir.exists():
            raise ForecastError(
                f"Documents directory not found: {docs_dir}",
                details={"documents_dir": str(docs_dir)},
            )

        # Only pick up PDFs directly in this folder (not sub-directories like
        # transcripts/) to avoid feeding transcript PDFs into the report loader.
        pdf_paths = sorted(docs_dir.glob("*.pdf"))
        if not pdf_paths:
            raise ForecastError(
                f"No PDF reports found in '{docs_dir}'. "
                "Place quarterly report PDFs in the documents/reports/ folder.",
                details={"documents_dir": str(docs_dir)},
            )

        logger.info(
            "Resolved %d report PDF(s) from '%s'",
            len(pdf_paths),
            docs_dir,
        )
        return pdf_paths

    async def _run_agent(
        self,
        report_paths: list[Path],
        vector_store_path: str,
    ) -> PipelineResult:
        """Run the synchronous FinancialForecastAgent in a thread-pool executor.

        PDF text and extracted metrics are cached in memory by file path +
        mtime so repeat requests skip the 42 MB PDF read and the GPT-4o
        metric extraction call (the two slowest parts of the pipeline).
        """
        key = _cache_key(report_paths)
        cached_texts   = _pdf_text_cache.get(key)
        cached_metrics = _metrics_cache.get(key)

        if cached_texts:
            logger.info(
                "ForecastService: PDF text cache HIT (%d docs) — skipping Step 1.",
                len(cached_texts),
            )
        if cached_metrics:
            logger.info(
                "ForecastService: Metrics cache HIT — skipping Step 2 (GPT-4o extraction).",
            )

        def _sync_run() -> PipelineResult:
            from app.rag.document_loader import FinancialDocumentLoader
            from app.tools.financial_extractor_tool import FinancialDataExtractorTool

            # Pre-populate the result with cached data so the agent skips
            # those steps when it detects report_texts / metrics already set.
            pre_result = None

            if cached_texts and cached_metrics:
                # Both cached — build a partial PipelineResult and inject it
                # so the agent only needs to run Steps 3-6.
                from app.agent.financial_agent import PipelineResult as PR
                pre_result = PR()
                pre_result.report_texts = cached_texts
                pre_result.metrics = cached_metrics

            agent = FinancialForecastAgent(
                report_paths=report_paths,
                vector_store_path=vector_store_path,
                skip_on_step_error=False,
                _pre_result=pre_result,
            )
            result = agent.run()

            # Store successful results in cache for next request.
            if result.report_texts:
                _pdf_text_cache[key] = result.report_texts
            if result.metrics:
                _metrics_cache[key] = result.metrics

            return result

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _sync_run)

    async def _update_log_failure(
        self,
        log: ForecastLog,
        error_msg: str,
        execution_ms: float,
        pipeline_result: PipelineResult | None,
    ) -> None:
        """Update the ForecastLog row to reflect a failure."""
        log.status = "failed"
        log.execution_ms = execution_ms
        log.error_detail = error_msg
        if pipeline_result is not None:
            log.steps_completed = len(pipeline_result.steps_completed)


# ---------------------------------------------------------------------------
# Mapping: PipelineResult → ForecastResponse
# ---------------------------------------------------------------------------


def _map_to_forecast_response(
    result: PipelineResult,
    payload: ForecastRequest,
) -> ForecastResponse:
    """Convert a PipelineResult to the public ForecastResponse schema.

    This function is pure (no I/O) and is therefore easy to unit-test.
    """
    forecast_report: ForecastReport = result.forecast  # type: ignore[assignment]
    metrics: FinancialMetrics | None = result.metrics
    qualitative: QualitativeAnalysis | None = result.qualitative

    # ---- financial_summary -----------------------------------------------
    financial_summary = _build_financial_summary(metrics, forecast_report)

    # ---- management_outlook -----------------------------------------------
    management_outlook = _build_management_outlook(qualitative)

    # ---- forecast section -----------------------------------------------
    forecast_section = _build_forecast_section(forecast_report)

    # ---- risks -----------------------------------------------------------
    risks = [
        RiskItem(
            title=r.title,
            description=r.description,
            source=r.source,
        )
        for r in forecast_report.risks
    ]

    # ---- opportunities ---------------------------------------------------
    opportunities = [
        OpportunityItem(
            title=o.title,
            description=o.description,
            source=o.source,
        )
        for o in forecast_report.opportunities
    ]

    # ---- confidence score (0–100) ----------------------------------------
    confidence_score = _confidence_to_score(forecast_report.overall_confidence)

    # ---- sources ---------------------------------------------------------
    sources = [
        SourceReference(
            name=src,
            document_type="quarterly_report",
            period=forecast_report.forecast_period,
        )
        for src in forecast_report.data_sources_used
    ]

    # ---- company / period ------------------------------------------------
    company = payload.project_id          # fallback; qualitative may override
    analysis_period = (
        forecast_report.forecast_period
        or f"{payload.start_date} – {payload.end_date}"
    )

    # Try to derive a better company name from qualitative context.
    if qualitative and qualitative.present_dimensions:
        # Use any dimension summary to try to extract company reference.
        pass  # Extend here when company metadata is added to the request.

    return ForecastResponse(
        company=company,
        analysis_period=analysis_period,
        financial_summary=financial_summary,
        management_outlook=management_outlook,
        forecast=forecast_section,
        risks=risks,
        opportunities=opportunities,
        confidence_score=confidence_score,
        sources=sources,
    )


def _build_financial_summary(
    metrics: FinancialMetrics | None,
    forecast_report: ForecastReport,
) -> FinancialSummary:
    """Build FinancialSummary from extracted FinancialMetrics."""
    if metrics is None:
        return FinancialSummary()

    def _val(name: str) -> float | None:
        m = metrics.present_metrics.get(name)
        return float(m.value) if m and m.value is not None else None

    def _int_val(name: str) -> int | None:
        v = _val(name)
        return int(v) if v is not None else None

    return FinancialSummary(
        revenue=_val("revenue"),
        revenue_growth_yoy=_val("revenue_growth_yoy"),
        revenue_growth_cc=_val("revenue_growth_cc"),
        operating_margin=_val("operating_margin"),
        net_income=_val("net_income"),
        eps=_val("eps"),
        deal_wins_tcv=_val("deal_wins_tcv"),
        headcount=_int_val("headcount"),
        attrition_rate=_val("attrition_rate"),
        period=forecast_report.forecast_period,
    )


def _build_management_outlook(
    qualitative: QualitativeAnalysis | None,
) -> ManagementOutlook:
    """Build ManagementOutlook from QualitativeAnalysis dimensions."""
    if qualitative is None:
        return ManagementOutlook()

    def _summary(dim: str) -> str | None:
        insight = qualitative.present_dimensions.get(dim)
        return insight.summary if insight else None

    # Map qualitative sentiment string to SentimentLabel enum.
    raw_sentiment = _summary("management_sentiment")
    sentiment: SentimentLabel | None = None
    if raw_sentiment:
        lower = raw_sentiment.lower()
        if "positive" in lower or "optimist" in lower:
            sentiment = SentimentLabel.POSITIVE
        elif "negative" in lower or "pessimist" in lower:
            sentiment = SentimentLabel.NEGATIVE
        elif "cautious" in lower or "cautionary" in lower:
            sentiment = SentimentLabel.CAUTIOUS
        else:
            sentiment = SentimentLabel.NEUTRAL

    return ManagementOutlook(
        overall_sentiment=sentiment,
        revenue_commentary=_summary("revenue_trends"),
        margin_commentary=_summary("margin_outlook"),
        hiring_commentary=_summary("hiring_trends"),
        demand_commentary=_summary("demand_outlook"),
        ai_initiatives=_summary("ai_initiatives"),
        geographic_highlights=_summary("geographical_trends"),
    )


def _build_forecast_section(forecast_report: ForecastReport) -> ForecastSection:
    """Map ForecastReport TrendForecast dimensions to ForecastSection."""

    def _dim(trend_forecast) -> ForecastDimension:
        direction: TrendDirection | None = None
        if trend_forecast.direction is not None:
            direction = TrendDirection(trend_forecast.direction.value)
        return ForecastDimension(
            direction=direction,
            narrative=trend_forecast.narrative,
            key_drivers=trend_forecast.key_drivers,
        )

    return ForecastSection(
        period=forecast_report.forecast_period,
        revenue_trend=_dim(forecast_report.revenue_trend),
        margin_outlook=_dim(forecast_report.margin_outlook),
        hiring_outlook=_dim(forecast_report.hiring_outlook),
        demand_outlook=_dim(forecast_report.demand_outlook),
    )


def _confidence_to_score(confidence: ForecastConfidence) -> float:
    """Convert a ForecastConfidence enum to a 0–100 numeric score."""
    mapping: dict[ForecastConfidence, float] = {
        ForecastConfidence.HIGH: 90.0,
        ForecastConfidence.MEDIUM: 65.0,
        ForecastConfidence.LOW: 35.0,
    }
    return mapping.get(confidence, 50.0)


# ---------------------------------------------------------------------------
# Internal utility
# ---------------------------------------------------------------------------


def _elapsed_ms(start: float) -> float:
    """Return milliseconds elapsed since ``start`` (from time.perf_counter())."""
    return round((time.perf_counter() - start) * 1000, 2)
