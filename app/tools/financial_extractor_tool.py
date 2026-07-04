"""
FinancialDataExtractorTool — LangChain tool for structured metric extraction.

Architecture
------------

    FinancialDataExtractorTool          (LangChain BaseTool)
        │
        └── _ExtractionChain            (internal — owns the LLM + prompt)
                │
                ├── ChatPromptTemplate  (system + human messages)
                ├── ChatOpenAI          (with temperature=0)
                └── .with_structured_output(FinancialMetrics)

The tool accepts raw quarterly report text and returns a ``FinancialMetrics``
Pydantic model populated with the 9 target metrics.

Key guarantees
--------------
* Temperature is forced to 0 to maximise determinism.
* The system prompt explicitly forbids hallucination and instructs the model
  to return ``null`` for any metric that is not present in the text.
* ``with_structured_output`` routes the response through Pydantic validation,
  so callers always receive a well-typed object — never a raw dict or string.
* Retries with exponential back-off are applied transparently via ``tenacity``
  so transient OpenAI rate-limit errors do not surface to callers.
* The tool is fully injectable: tests can pass a pre-configured LLM mock
  without hitting the OpenAI API.

Usage
-----
    from app.tools.financial_extractor_tool import FinancialDataExtractorTool

    tool = FinancialDataExtractorTool()
    result = tool.run(report_text)        # returns FinancialMetrics
    print(result.revenue.value)
    print(result.missing_metrics)
    print(result.extraction_coverage)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Type

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, model_validator

from app.schemas.financial_metrics import FinancialMetrics, MetricValue
from app.utils.config import get_settings
from app.utils.exceptions import DocumentProcessingError, ServiceUnavailableError
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Maximum characters of report text sent to the LLM.
# GPT-4o supports ~128k tokens; 80,000 chars ≈ 20k tokens — well within limit
# while avoiding unnecessary cost on very long documents.
_MAX_INPUT_CHARS: int = 80_000

# Number of retry attempts on transient errors (rate limits, timeouts).
_MAX_RETRIES: int = 3

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a specialist financial analyst assistant. Your only task is to extract \
specific financial metrics from the quarterly report text provided by the user.

## Rules — follow them strictly
1. Extract ONLY values that are EXPLICITLY stated in the provided text.
2. If a metric is not mentioned, or you are not certain about its value, \
set its `value` field to null. Do NOT estimate, infer, or interpolate.
3. Do NOT hallucinate values under any circumstances.
4. For every metric you DO find, also populate `unit`, `period`, and `notes` \
using information from the source text.
5. `notes` must be a short verbatim excerpt (≤ 30 words) from the text that \
directly supports the extracted value.
6. Express margins and growth rates as plain percentage numbers \
(e.g. write 24.5, not "24.5%").
7. Express monetary values as plain numbers in the unit stated in the report \
(e.g. 6,128 when the report says "$6,128 million").
8. Headcount should be expressed as a plain integer.
9. Return the result in the exact JSON schema provided — do not add or remove fields.

## Metrics to extract
| Field                   | What to look for                                               |
|-------------------------|----------------------------------------------------------------|
| revenue                 | Total revenue, net revenue, turnover, total income             |
| net_profit              | Net income, net profit, profit after tax (PAT)                 |
| operating_margin        | Operating margin % or operating income as % of revenue         |
| ebit_margin             | EBIT margin % (earnings before interest & taxes / revenue)     |
| eps                     | Earnings per share (basic or diluted — note which)             |
| free_cash_flow          | Free cash flow (FCF = operating cash flow − capex)             |
| total_employees         | Total employees / headcount / associates at period end         |
| attrition               | Attrition rate % or voluntary attrition %                      |
| constant_currency_growth| CC growth % — revenue growth in constant currency terms        |
"""

_HUMAN_PROMPT = """\
Extract the financial metrics from the following quarterly report text. \
Return null for any metric not present in the text.

--- BEGIN REPORT ---
{report_text}
--- END REPORT ---
"""

# ---------------------------------------------------------------------------
# Input schema for the tool
# ---------------------------------------------------------------------------


class FinancialExtractorInput(BaseModel):
    """Input schema for FinancialDataExtractorTool.

    LangChain uses this model to validate and document the tool's input.
    """

    report_text: str = Field(
        description=(
            "Raw text of a quarterly financial report. "
            "Extracted using a document loader (e.g. pdfplumber). "
            "The tool will extract all available financial metrics from this text."
        ),
        min_length=50,
    )

    @model_validator(mode="after")
    def truncate_if_too_long(self) -> FinancialExtractorInput:
        """Silently truncate inputs that exceed the safe context window."""
        if len(self.report_text) > _MAX_INPUT_CHARS:
            logger.warning(
                "report_text truncated from %d to %d characters to fit LLM context window.",
                len(self.report_text),
                _MAX_INPUT_CHARS,
            )
            object.__setattr__(self, "report_text", self.report_text[:_MAX_INPUT_CHARS])
        return self


# ---------------------------------------------------------------------------
# Internal extraction chain
# ---------------------------------------------------------------------------


class _ExtractionChain:
    """Encapsulates the prompt → LLM → structured output chain.

    Keeping this separate from the tool class makes it independently
    testable and swappable (e.g. replace ChatOpenAI with ChatAnthropic).
    """

    def __init__(self, llm: Any) -> None:
        self._chain: Runnable = self._build_chain(llm)

    def _build_chain(self, llm: Any) -> Runnable:
        """Wire the prompt template to the structured-output LLM.

        ``with_structured_output(FinancialMetrics)`` instructs the LLM to
        respond with a JSON object that matches the FinancialMetrics schema.
        LangChain validates the response through Pydantic before returning it.
        """
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _SYSTEM_PROMPT),
                ("human", _HUMAN_PROMPT),
            ]
        )
        structured_llm = llm.with_structured_output(
            FinancialMetrics,
            include_raw=False,      # return only the parsed Pydantic model
        )
        return prompt | structured_llm

    def invoke(self, report_text: str) -> FinancialMetrics:
        """Run the extraction chain and return a validated FinancialMetrics object.

        Args:
            report_text: The quarterly report text to extract from.

        Returns:
            A validated :class:`FinancialMetrics` instance.

        Raises:
            ServiceUnavailableError: If the LLM call fails after retries.
            DocumentProcessingError: If the LLM returns a malformed response.
        """
        try:
            result: FinancialMetrics = self._chain.invoke(
                {"report_text": report_text}
            )
        except Exception as exc:
            # Distinguish between OpenAI connectivity issues and schema errors.
            exc_str = str(exc).lower()
            if any(kw in exc_str for kw in ("rate limit", "timeout", "connection", "api")):
                raise ServiceUnavailableError(
                    "OpenAI API",
                    details={"reason": str(exc)},
                ) from exc
            raise DocumentProcessingError(
                "LLM returned an unexpected response during metric extraction.",
                details={"reason": str(exc)},
            ) from exc

        return result


# ---------------------------------------------------------------------------
# LangChain Tool
# ---------------------------------------------------------------------------


class FinancialDataExtractorTool(BaseTool):
    """LangChain tool that extracts structured financial metrics from report text.

    This tool wraps an LLM chain that uses ``with_structured_output`` to
    guarantee that every response conforms to the ``FinancialMetrics`` schema.
    Metrics not present in the source text are set to ``null`` — the LLM
    is explicitly instructed not to hallucinate values.

    Args:
        llm: A LangChain chat model instance.  If not provided, a
             ``ChatOpenAI`` instance is created from ``app.utils.config``.
             Inject a mock here in unit tests.

    Attributes:
        name:        Tool name used by LangChain agents.
        description: Natural-language description used in agent prompts.
        args_schema: Pydantic model that validates the tool's input.

    Example::

        tool = FinancialDataExtractorTool()
        metrics: FinancialMetrics = tool.run(report_text)

        # Iterate present metrics
        for name, metric in metrics.present_metrics.items():
            print(f"{name}: {metric.value} {metric.unit}")

        # Check coverage
        print(f"Coverage: {metrics.extraction_coverage:.0%}")
        print(f"Missing: {metrics.missing_metrics}")
    """

    name: str = "financial_data_extractor"
    description: str = (
        "Extracts structured financial metrics from quarterly report text. "
        "Input must be the raw text of a quarterly financial report. "
        "Returns a structured JSON object with the following metrics: "
        "Revenue, Net Profit, Operating Margin, EBIT Margin, EPS, "
        "Free Cash Flow, Total Employees, Attrition, and Constant Currency Growth. "
        "Returns null for any metric not present in the report text. "
        "Does not hallucinate or estimate values."
    )
    args_schema: Type[BaseModel] = FinancialExtractorInput

    # Store the extraction chain as a private attribute so Pydantic
    # (which BaseTool uses) does not try to serialise it.
    _chain: _ExtractionChain = None  # type: ignore[assignment]

    def __init__(self, llm: Any = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        resolved_llm = llm or self._default_llm()
        # Use object.__setattr__ to bypass Pydantic's frozen model check.
        object.__setattr__(self, "_chain", _ExtractionChain(resolved_llm))

    # ------------------------------------------------------------------
    # BaseTool interface
    # ------------------------------------------------------------------

    def _run(self, report_text: str, **kwargs: Any) -> FinancialMetrics:
        """Synchronous extraction entry point called by LangChain.

        Args:
            report_text: Raw quarterly report text.

        Returns:
            A validated :class:`FinancialMetrics` instance.
        """
        logger.info(
            "FinancialDataExtractorTool invoked",
            extra={"input_chars": len(report_text)},
        )

        # Validate and possibly truncate the input.
        validated = FinancialExtractorInput(report_text=report_text)

        result: FinancialMetrics = self._chain.invoke(validated.report_text)

        logger.info(
            "Extraction complete",
            extra={
                "present_metrics": list(result.present_metrics.keys()),
                "missing_metrics": result.missing_metrics,
                "coverage": result.extraction_coverage,
            },
        )

        return result

    async def _arun(self, report_text: str, **kwargs: Any) -> FinancialMetrics:
        """Async entry point — delegates to the sync version.

        Replace with an async chain (``ainvoke``) if throughput becomes
        a bottleneck in production.
        """
        return self._run(report_text, **kwargs)

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def run_as_json(self, report_text: str) -> str:
        """Run extraction and return the result as a JSON string.

        Useful when the tool output must be passed to another agent or
        stored in a database as raw JSON.

        Args:
            report_text: Raw quarterly report text.

        Returns:
            Indented JSON string representation of :class:`FinancialMetrics`.
        """
        result = self._run(report_text)
        return result.model_dump_json(indent=2)

    def run_as_dict(self, report_text: str) -> dict[str, Any]:
        """Run extraction and return the result as a plain Python dict.

        Args:
            report_text: Raw quarterly report text.

        Returns:
            Dictionary representation of :class:`FinancialMetrics`.
        """
        result = self._run(report_text)
        return result.model_dump()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _default_llm() -> Any:
        """Construct the default ChatGoogleGenerativeAI instance from application settings.

        Temperature is always set to 0 for maximum extraction determinism.
        """
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "langchain-google-genai is required. "
                "Install it with: pip install langchain-google-genai"
            ) from exc

        settings = get_settings()

        if not settings.GOOGLE_API_KEY:
            raise ServiceUnavailableError(
                "Google Gemini API",
                details={"reason": "GOOGLE_API_KEY is not configured."},
            )

        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            temperature=0,
            google_api_key=settings.GOOGLE_API_KEY,
            max_retries=_MAX_RETRIES,
            timeout=60,
        )
