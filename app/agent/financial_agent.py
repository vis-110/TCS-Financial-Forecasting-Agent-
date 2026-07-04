"""
FinancialForecastAgent — orchestrates the full 6-step forecast pipeline.

Architecture
------------
The agent is a plain Python class (not a ReAct agent) that executes a
deterministic, ordered pipeline.  This is deliberate: financial forecasting
requires a reproducible, auditable sequence — not an LLM deciding which
tools to call and in what order.

Pipeline
--------
    Step 1  Load quarterly report PDFs via FinancialDocumentLoader
    Step 2  Extract financial metrics via FinancialDataExtractorTool
    Step 3  Load the transcript FAISS vector index via VectorStoreService
    Step 4  Analyse transcripts via QualitativeAnalysisTool
    Step 5  Combine metrics + qualitative findings via LLM synthesis chain
    Step 6  Generate ForecastReport via LLM with structured output

Each step is a private method.  The public ``run()`` method executes them
sequentially, collecting a PipelineResult that captures every intermediate
artifact for auditability and downstream use.

Dependency injection
--------------------
Every collaborator (LLM, tools, services) is constructor-injectable.
Tests pass mocks.  Production uses defaults built from app.utils.config.

Usage
-----
    from app.agent.financial_agent import FinancialForecastAgent

    agent = FinancialForecastAgent(
        report_paths=["documents/reports/Q3_FY2024.pdf"],
        vector_store_path="data/faiss_index",
    )
    result = agent.run()

    print(result.forecast.model_dump_json(indent=2))
    print(result.forecast.overall_confidence)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from app.agent.prompts import (
    COMBINE_HUMAN_PROMPT,
    COMBINE_SYSTEM_PROMPT,
    FORECAST_COMBINED_HUMAN_PROMPT,
    FORECAST_COMBINED_SYSTEM_PROMPT,
    FORECAST_HUMAN_PROMPT,
    FORECAST_SYSTEM_PROMPT,
    QUALITATIVE_QUERY_TEMPLATE,
)
from app.rag.document_loader import FinancialDocumentLoader
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import RetrieverService
from app.rag.vector_store import VectorStoreService
from app.schemas.financial_metrics import FinancialMetrics
from app.schemas.forecast_report import ForecastReport
from app.schemas.qualitative_analysis import QualitativeAnalysis
from app.tools.financial_extractor_tool import FinancialDataExtractorTool
from app.tools.qualitative_analysis_tool import QualitativeAnalysisTool
from app.utils.config import get_settings
from app.utils.exceptions import DocumentProcessingError, ServiceUnavailableError
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pipeline result — captures every intermediate artifact
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    """All artifacts produced by the 6-step pipeline.

    Attributes:
        report_texts:      Raw text extracted from each PDF (step 1).
        metrics:           Structured financial metrics (step 2).
        qualitative:       Qualitative transcript analysis (step 4).
        synthesis:         Combined narrative brief (step 5).
        forecast:          Final structured ForecastReport (step 6).
        steps_completed:   Names of steps that finished successfully.
        errors:            Mapping of step_name → error message for failures.
    """

    report_texts: list[str] = field(default_factory=list)
    metrics: FinancialMetrics | None = None
    qualitative: QualitativeAnalysis | None = None
    synthesis: str | None = None
    forecast: ForecastReport | None = None
    steps_completed: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        """True when the forecast was generated without fatal errors."""
        return self.forecast is not None

    @property
    def forecast_json(self) -> str | None:
        """Return the forecast as a JSON string, or None if unavailable."""
        if self.forecast is None:
            return None
        return self.forecast.model_dump_json(indent=2)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class FinancialForecastAgent:
    """Deterministic 6-step financial forecast pipeline.

    Args:
        report_paths:       List of PDF paths to load in step 1.
        vector_store_path:  Path to the persisted FAISS index directory.
        llm:                LangChain chat model (default: ChatOpenAI temp=0).
        document_loader:    FinancialDocumentLoader instance.
        embedding_service:  EmbeddingService instance.
        extractor_tool:     FinancialDataExtractorTool instance.
        qualitative_tool:   QualitativeAnalysisTool instance (requires a
                            loaded RetrieverService — built internally if None).
        qualitative_query:  The question passed to QualitativeAnalysisTool
                            in step 4.  Defaults to QUALITATIVE_QUERY_TEMPLATE.
        skip_on_step_error: When True, a failed non-fatal step is recorded
                            in PipelineResult.errors but does not abort the
                            run.  When False, any step failure raises.
    """

    def __init__(
        self,
        report_paths: list[str | Path],
        vector_store_path: str | Path | None = None,
        *,
        llm: Any = None,
        document_loader: FinancialDocumentLoader | None = None,
        embedding_service: EmbeddingService | None = None,
        extractor_tool: FinancialDataExtractorTool | None = None,
        qualitative_tool: QualitativeAnalysisTool | None = None,
        qualitative_query: str = QUALITATIVE_QUERY_TEMPLATE,
        skip_on_step_error: bool = False,
        _pre_result: "PipelineResult | None" = None,
    ) -> None:
        settings = get_settings()

        self._report_paths = [Path(p) for p in report_paths]
        self._vector_store_path = Path(
            vector_store_path or settings.FAISS_INDEX_PATH
        )
        self._qualitative_query = qualitative_query
        self._skip_on_step_error = skip_on_step_error
        self._pre_result = _pre_result  # cached data from previous run

        # Resolve or accept injected collaborators.
        self._llm = llm or self._default_llm()
        self._doc_loader = document_loader or FinancialDocumentLoader()
        self._embedding_service = embedding_service or EmbeddingService()

        # Tools may be fully injected (for testing) or built lazily.
        self._extractor_tool = extractor_tool or FinancialDataExtractorTool(
            llm=self._llm
        )
        self._qualitative_tool = qualitative_tool  # built in step 3 if None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> PipelineResult:
        """Execute the pipeline with steps 1+2 and steps 3+4 running in parallel.

        Execution plan
        --------------
        Thread A  │  Step 1 — Load PDFs
                  │  Step 2 — Extract metrics (GPT-4o-mini)
                  │
        Thread B  │  Step 3 — Load FAISS vector DB
                  │  Step 4 — Qualitative analysis (GPT-4o-mini)
                  │
        (both threads finish)
                  │
        Main      │  Step 5 — Combine (GPT-4o-mini)
                  │  Step 6 — Generate forecast (GPT-4o-mini)

        Steps 1+2 and 3+4 are independent — they touch different data sources
        (PDFs vs FAISS) and different LLM calls, so running them concurrently
        is safe and cuts total time roughly in half.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # Seed with cached data if available (from service-level cache).
        result = self._pre_result if self._pre_result is not None else PipelineResult()
        logger.info("FinancialForecastAgent: starting parallel pipeline.")

        # Partial results collected from each thread.
        result_a = PipelineResult()  # carries report_texts + metrics
        result_b = PipelineResult()  # carries qualitative

        # Pre-populate Thread A result from cache if available.
        if result.report_texts:
            result_a.report_texts = result.report_texts
            result_a.steps_completed.append("step_1_load_reports")
            logger.info("Step 1: SKIPPED (cached, %d doc(s)).", len(result.report_texts))

        if result.metrics is not None:
            result_a.metrics = result.metrics
            result_a.steps_completed.append("step_2_extract_metrics")
            logger.info("Step 2: SKIPPED (cached metrics coverage=%.0f%%).",
                        result.metrics.extraction_coverage * 100)

        def run_branch_a() -> PipelineResult:
            """Thread A: PDF loading + metric extraction."""
            if not result_a.report_texts:
                self._execute_step("step_1_load_reports", self._step1_load_reports, result_a)
            if result_a.metrics is None:
                self._execute_step("step_2_extract_metrics", self._step2_extract_metrics, result_a)
            return result_a

        def run_branch_b() -> PipelineResult:
            """Thread B: FAISS load + qualitative analysis."""
            self._execute_step("step_3_load_vector_db", self._step3_load_vector_db, result_b)
            self._execute_step("step_4_qualitative_analysis", self._step4_qualitative_analysis, result_b)
            return result_b

        # Run both branches in parallel.
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="forecast") as pool:
            future_a = pool.submit(run_branch_a)
            future_b = pool.submit(run_branch_b)

            for future in as_completed([future_a, future_b]):
                exc = future.exception()
                if exc is not None:
                    logger.error("Parallel branch failed: %s", exc)
                    raise exc

        # Merge the two branch results into the main result.
        result.report_texts    = result_a.report_texts
        result.metrics         = result_a.metrics
        result.qualitative     = result_b.qualitative
        result.steps_completed = (
            result_a.steps_completed + result_b.steps_completed
        )
        result.errors = {**result_a.errors, **result_b.errors}

        logger.info(
            "Parallel branches complete — steps so far: %s",
            result.steps_completed,
        )

        # Step 5+6 merged: single LLM call replaces the separate combine +
        # forecast round-trips, saving one full GPT-4o invocation (≈ 3–8 s).
        self._execute_step("step_5_forecast_combined", self._step5_forecast_combined, result)

        logger.info(
            "FinancialForecastAgent: pipeline complete. "
            "steps_completed=%s succeeded=%s",
            result.steps_completed,
            result.succeeded,
        )
        return result

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def _step1_load_reports(self, result: PipelineResult) -> None:
        """Load and extract text from all quarterly report PDFs."""
        logger.info("Step 1: Loading %d report(s).", len(self._report_paths))

        if not self._report_paths:
            raise DocumentProcessingError("No report paths provided to the agent.")

        texts: list[str] = []
        for path in self._report_paths:
            loaded = self._doc_loader.load(path)
            texts.append(loaded.text)
            logger.info("Step 1: Loaded '%s' (%d chars).", path.name, len(loaded.text))

        result.report_texts = texts
        logger.info("Step 1: complete — %d report(s) loaded.", len(texts))

    def _step2_extract_metrics(self, result: PipelineResult) -> None:
        """Extract structured financial metrics from loaded report text."""
        logger.info("Step 2: Extracting financial metrics.")

        if not result.report_texts:
            raise DocumentProcessingError(
                "Step 2 requires report texts from step 1."
            )

        combined_text = "\n\n".join(result.report_texts)
        result.metrics = self._extractor_tool._run(combined_text)

        logger.info(
            "Step 2: complete — coverage=%.0f%% missing=%s",
            result.metrics.extraction_coverage * 100,
            result.metrics.missing_metrics,
        )

    def _step3_load_vector_db(self, result: PipelineResult) -> None:
        """Load the FAISS transcript vector index and build RetrieverService."""
        logger.info("Step 3: Loading vector DB from '%s'.", self._vector_store_path)

        # If a qualitative_tool was fully injected, skip building internally.
        if self._qualitative_tool is not None:
            logger.info("Step 3: qualitative_tool already injected — skipping build.")
            result.steps_completed.append("step_3_load_vector_db")
            return

        vector_store = VectorStoreService(
            embedding_service=self._embedding_service,
            index_path=self._vector_store_path,
        )
        vector_store.load(self._vector_store_path)

        retriever = RetrieverService(vector_store=vector_store, default_k=5)
        self._qualitative_tool = QualitativeAnalysisTool(
            retriever_service=retriever,
            llm=self._llm,
            top_k=5,
        )

        logger.info(
            "Step 3: complete — vector store loaded (%d vectors).",
            vector_store.vector_count,
        )

    def _step4_qualitative_analysis(self, result: PipelineResult) -> None:
        """Retrieve transcript chunks and generate qualitative analysis."""
        logger.info("Step 4: Running qualitative analysis.")

        if self._qualitative_tool is None:
            raise DocumentProcessingError(
                "Step 4 requires the vector DB to be loaded (step 3)."
            )

        result.qualitative = self._qualitative_tool._run(self._qualitative_query)

        logger.info(
            "Step 4: complete — coverage=%.0f%% missing=%s",
            result.qualitative.coverage * 100,
            result.qualitative.missing_dimensions,
        )

    def _step5_forecast_combined(self, result: PipelineResult) -> None:
        """Single LLM call that synthesises evidence AND generates the ForecastReport.

        This replaces the former two-step approach (step 5 = plain-text synthesis,
        step 6 = structured forecast) with one round-trip to GPT-4o.  The model
        reasons through the synthesis internally and outputs the ForecastReport
        JSON directly — saving one full LLM invocation (≈ 3–8 s per request).
        """
        logger.info("Step 5 (combined): synthesising and generating structured forecast.")

        metrics_json = (
            result.metrics.model_dump_json(indent=2)
            if result.metrics
            else '{"note": "No metrics extracted."}'
        )
        qualitative_json = (
            result.qualitative.model_dump_json(indent=2)
            if result.qualitative
            else '{"note": "No qualitative analysis available."}'
        )
        metrics_summary   = self._summarise_metrics(result.metrics)
        qualitative_summary = self._summarise_qualitative(result.qualitative)

        prompt = ChatPromptTemplate.from_messages([
            ("system", FORECAST_COMBINED_SYSTEM_PROMPT),
            ("human",  FORECAST_COMBINED_HUMAN_PROMPT),
        ])
        structured_llm = self._llm.with_structured_output(
            ForecastReport,
            include_raw=False,
        )
        chain = prompt | structured_llm

        result.forecast = chain.invoke({
            "metrics_json":          metrics_json,
            "qualitative_json":      qualitative_json,
            "metrics_summary":       metrics_summary,
            "qualitative_summary":   qualitative_summary,
        })

        # Populate synthesis from the forecast narratives so downstream
        # code that reads result.synthesis still gets a useful string.
        parts = []
        for dim in ["revenue_trend", "margin_outlook", "hiring_outlook", "demand_outlook"]:
            tf = getattr(result.forecast, dim, None)
            if tf and tf.narrative:
                parts.append(f"{dim.replace('_', ' ').title()}: {tf.narrative}")
        result.synthesis = "\n\n".join(parts) or "Forecast generated via combined step."

        logger.info(
            "Step 5 (combined): complete — confidence=%s coverage=%.0f%%",
            result.forecast.overall_confidence,
            result.forecast.coverage * 100,
        )

    # ---------------------------------------------------------------------------
    # Legacy step methods — kept for reference and A/B testing.
    # Not called by the default run() path.
    # ---------------------------------------------------------------------------

    def _step5_combine(self, result: PipelineResult) -> None:
        """[LEGACY] Synthesize quantitative metrics and qualitative findings as plain text."""
        logger.info("Step 5 (legacy): Combining metrics and qualitative analysis.")

        metrics_json = (
            result.metrics.model_dump_json(indent=2)
            if result.metrics
            else '{"note": "No metrics extracted."}'
        )
        qualitative_json = (
            result.qualitative.model_dump_json(indent=2)
            if result.qualitative
            else '{"note": "No qualitative analysis available."}'
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", COMBINE_SYSTEM_PROMPT),
            ("human", COMBINE_HUMAN_PROMPT),
        ])
        chain = prompt | self._llm
        response = chain.invoke({
            "metrics_json": metrics_json,
            "qualitative_json": qualitative_json,
        })

        result.synthesis = (
            response.content
            if hasattr(response, "content")
            else str(response)
        )
        logger.info(
            "Step 5 (legacy): complete — synthesis length=%d chars.", len(result.synthesis or "")
        )

    def _step6_forecast(self, result: PipelineResult) -> None:
        """[LEGACY] Generate the structured ForecastReport using LLM structured output."""
        logger.info("Step 6 (legacy): Generating structured forecast.")

        synthesis = result.synthesis or "No synthesis available."
        metrics_summary = self._summarise_metrics(result.metrics)
        qualitative_summary = self._summarise_qualitative(result.qualitative)

        prompt = ChatPromptTemplate.from_messages([
            ("system", FORECAST_SYSTEM_PROMPT),
            ("human", FORECAST_HUMAN_PROMPT),
        ])
        structured_llm = self._llm.with_structured_output(
            ForecastReport,
            include_raw=False,
        )
        chain = prompt | structured_llm

        result.forecast = chain.invoke({
            "synthesis": synthesis,
            "metrics_summary": metrics_summary,
            "qualitative_summary": qualitative_summary,
        })

        logger.info(
            "Step 6 (legacy): complete — confidence=%s coverage=%.0f%%",
            result.forecast.overall_confidence,
            result.forecast.coverage * 100,
        )

    # ------------------------------------------------------------------
    # Step execution wrapper
    # ------------------------------------------------------------------

    def _execute_step(
        self,
        step_name: str,
        step_fn,
        result: PipelineResult,
    ) -> None:
        """Run a single pipeline step with error handling."""
        logger.debug("Executing %s …", step_name)
        try:
            step_fn(result)
            result.steps_completed.append(step_name)
        except (DocumentProcessingError, ServiceUnavailableError) as exc:
            result.errors[step_name] = exc.message
            logger.error("Step '%s' failed: %s", step_name, exc.message)
            if not self._skip_on_step_error:
                raise
        except Exception as exc:
            result.errors[step_name] = str(exc)
            logger.exception("Step '%s' raised unexpected error.", step_name)
            if not self._skip_on_step_error:
                raise DocumentProcessingError(
                    f"Unexpected error in {step_name}: {exc}",
                    details={"step": step_name},
                ) from exc

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _summarise_metrics(metrics: FinancialMetrics | None) -> str:
        if metrics is None:
            return "No financial metrics available."
        present = metrics.present_metrics
        if not present:
            return "No metrics were successfully extracted."
        lines = []
        for name, m in present.items():
            lines.append(f"- {name}: {m.value} {m.unit or ''} ({m.period or 'period unknown'})")
        return "\n".join(lines)

    @staticmethod
    def _summarise_qualitative(qualitative: QualitativeAnalysis | None) -> str:
        if qualitative is None:
            return "No qualitative analysis available."
        present = qualitative.present_dimensions
        if not present:
            return "No qualitative dimensions were identified."
        lines = []
        for name, insight in present.items():
            lines.append(f"- {name}: {insight.summary}")
        return "\n".join(lines)

    @staticmethod
    def _default_llm() -> Any:
        """Build the default ChatGoogleGenerativeAI instance."""
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "langchain-google-genai is required: pip install langchain-google-genai"
            ) from exc

        settings = get_settings()
        if not settings.GOOGLE_API_KEY:
            raise ServiceUnavailableError(
                "Google Gemini API",
                details={"reason": "GOOGLE_API_KEY is not configured."},
            )
        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            temperature=settings.GEMINI_TEMPERATURE,
            google_api_key=settings.GOOGLE_API_KEY,
            max_retries=3,
            timeout=120,
        )
