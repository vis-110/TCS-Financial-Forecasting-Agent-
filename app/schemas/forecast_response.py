"""
Pydantic schema for the agent's human-facing forecast response.

ForecastResponse is the top-level output returned to API consumers after
the FinancialForecastAgent completes its 6-step pipeline.  It combines:

  * A financial summary (quantitative metrics from the quarterly report)
  * A management outlook (qualitative signals from earnings call transcripts)
  * A structured forecast (per-dimension next-quarter projections)
  * Risks and opportunities lists
  * A 0–100 confidence score
  * Source document references

All nested models are fully typed and JSON-serializable via
``model.model_dump()`` / ``model.model_dump_json()``.

Anti-hallucination contract
---------------------------
* Every Optional field defaults to None.
* The LLM must set null — never invent — when evidence is insufficient.
* confidence_score reflects overall data quality (0 = no data, 100 = full coverage).
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared enumerations
# ---------------------------------------------------------------------------


class TrendDirection(str, Enum):
    """Directional trend for a forecast dimension."""

    UPWARD = "upward"
    STABLE = "stable"
    DOWNWARD = "downward"
    UNCERTAIN = "uncertain"


class SentimentLabel(str, Enum):
    """Management sentiment tone derived from transcript analysis."""

    POSITIVE = "positive"
    NEUTRAL = "neutral"
    CAUTIOUS = "cautious"
    NEGATIVE = "negative"


# ---------------------------------------------------------------------------
# financial_summary
# ---------------------------------------------------------------------------


class FinancialSummary(BaseModel):
    """Key quantitative metrics extracted from the quarterly report.

    All monetary values are in USD millions unless noted otherwise.
    All fields are optional — set to null when the metric is not present
    in the source document.
    """

    revenue: float | None = Field(
        default=None,
        description="Total reported revenue for the quarter (USD millions).",
    )
    revenue_growth_yoy: float | None = Field(
        default=None,
        description="Year-over-year revenue growth as a percentage (e.g. 4.4 for 4.4%).",
    )
    revenue_growth_cc: float | None = Field(
        default=None,
        description="Constant-currency revenue growth as a percentage.",
    )
    operating_margin: float | None = Field(
        default=None,
        description="EBIT / operating margin as a percentage.",
    )
    net_income: float | None = Field(
        default=None,
        description="Net income / profit after tax (USD millions).",
    )
    eps: float | None = Field(
        default=None,
        description="Earnings per share (USD).",
    )
    deal_wins_tcv: float | None = Field(
        default=None,
        description="Total contract value of new deals won in the quarter (USD millions).",
    )
    headcount: int | None = Field(
        default=None,
        description="Total employee headcount at end of period.",
    )
    attrition_rate: float | None = Field(
        default=None,
        description="LTM attrition rate as a percentage.",
    )
    period: str | None = Field(
        default=None,
        description="Reporting period this summary covers (e.g. 'Q3 FY2024').",
    )

    model_config = {"json_schema_extra": {"example": {
        "revenue": 7505.0,
        "revenue_growth_yoy": 4.4,
        "revenue_growth_cc": 4.4,
        "operating_margin": 24.5,
        "net_income": 1200.0,
        "eps": 3.32,
        "deal_wins_tcv": 9800.0,
        "headcount": 601546,
        "attrition_rate": 13.0,
        "period": "Q3 FY2024",
    }}}


# ---------------------------------------------------------------------------
# management_outlook
# ---------------------------------------------------------------------------


class ManagementOutlook(BaseModel):
    """Qualitative signals extracted from earnings call transcripts.

    Each field captures a specific management commentary dimension.
    Set to null when the transcript does not address that dimension.
    """

    overall_sentiment: SentimentLabel | None = Field(
        default=None,
        description="Overall tone of management's commentary.",
    )
    revenue_commentary: str | None = Field(
        default=None,
        description="Management's direct statements on revenue outlook (1–3 sentences).",
    )
    margin_commentary: str | None = Field(
        default=None,
        description="Management's statements on margin trajectory and levers.",
    )
    hiring_commentary: str | None = Field(
        default=None,
        description="Management's statements on hiring plans and headcount strategy.",
    )
    demand_commentary: str | None = Field(
        default=None,
        description="Management's view on client demand and deal pipeline.",
    )
    ai_initiatives: str | None = Field(
        default=None,
        description="Management's commentary on AI/GenAI strategy and wins.",
    )
    geographic_highlights: str | None = Field(
        default=None,
        description="Notable regional trends mentioned by management.",
    )

    model_config = {"json_schema_extra": {"example": {
        "overall_sentiment": "positive",
        "revenue_commentary": "Management guided for 4–6% CC growth in Q4.",
        "margin_commentary": "Margins expected to remain stable; salary cycle headwind offset by automation.",
        "hiring_commentary": "Net headcount addition planned for fresher intake in Q4.",
        "demand_commentary": "Pipeline strong; large deal momentum continues.",
        "ai_initiatives": "GenAI revenues crossed $1.5B annualised run-rate.",
        "geographic_highlights": "North America recovering; Europe remains soft.",
    }}}


# ---------------------------------------------------------------------------
# forecast (per-dimension)
# ---------------------------------------------------------------------------


class ForecastDimension(BaseModel):
    """Next-quarter forecast for a single dimension.

    Attributes:
        direction:    Expected trend direction.
        narrative:    2–4 sentence rationale grounded in source data.
                      Null if evidence is insufficient.
        key_drivers:  Specific facts driving this forecast (≤ 5 items).
    """

    direction: TrendDirection | None = Field(
        default=None,
        description=(
            "Expected direction for the next quarter. "
            "Return null if evidence is insufficient."
        ),
    )
    narrative: str | None = Field(
        default=None,
        description=(
            "2–4 sentence rationale combining quantitative and qualitative evidence. "
            "Return null if insufficient evidence."
        ),
    )
    key_drivers: list[str] = Field(
        default_factory=list,
        description="Top 1–5 specific factors driving this forecast. Empty list when narrative is null.",
    )


class ForecastSection(BaseModel):
    """Structured next-quarter forecast across all dimensions.

    Each field is a ForecastDimension.  Set narrative to null for any
    dimension without adequate evidence in the source data.
    """

    period: str | None = Field(
        default=None,
        description="The quarter being forecast (e.g. 'Q4 FY2024'). Null if undetermined.",
    )
    revenue_trend: ForecastDimension = Field(
        default_factory=ForecastDimension,
        description=(
            "Next-quarter revenue trend. "
            "Ground in: current revenue, CC growth rate, deal TCV, demand commentary."
        ),
    )
    margin_outlook: ForecastDimension = Field(
        default_factory=ForecastDimension,
        description=(
            "Next-quarter margin outlook. "
            "Ground in: current margins, hiring trends, salary cycle, efficiency commentary."
        ),
    )
    hiring_outlook: ForecastDimension = Field(
        default_factory=ForecastDimension,
        description=(
            "Next-quarter hiring and headcount trend. "
            "Ground in: attrition rate, headcount data, hiring commentary, demand signals."
        ),
    )
    demand_outlook: ForecastDimension = Field(
        default_factory=ForecastDimension,
        description=(
            "Next-quarter demand and deal pipeline outlook. "
            "Ground in: TCV, demand commentary, client spending, geographic trends."
        ),
    )

    model_config = {"json_schema_extra": {"example": {
        "period": "Q4 FY2024",
        "revenue_trend": {
            "direction": "upward",
            "narrative": "CC growth of 4.4% and strong TCV of $9.8B signal continued momentum.",
            "key_drivers": ["CC growth 4.4%", "TCV $9.8B", "AI deal ramp-up"],
        },
        "margin_outlook": {
            "direction": "stable",
            "narrative": "Margins likely stable; automation gains offset salary cycle headwinds.",
            "key_drivers": ["Operating margin 24.5%", "Automation benefits", "Salary revision cycle"],
        },
        "hiring_outlook": {
            "direction": "upward",
            "narrative": "Net fresher intake planned; attrition stabilising at 13%.",
            "key_drivers": ["Attrition 13%", "Fresher intake planned", "Demand recovery"],
        },
        "demand_outlook": {
            "direction": "upward",
            "narrative": "Pipeline robust with large deal momentum and AI-led transformations.",
            "key_drivers": ["TCV $9.8B", "Large deal pipeline", "GenAI ramp"],
        },
    }}}


# ---------------------------------------------------------------------------
# Risk and Opportunity items
# ---------------------------------------------------------------------------


class RiskItem(BaseModel):
    """A single risk identified from quantitative or qualitative sources.

    Include ONLY risks explicitly surfaced in the source data.
    Do NOT add risks from general financial knowledge.
    """

    title: str = Field(
        description="Short risk title (≤ 10 words).",
    )
    description: str = Field(
        description="1–3 sentence description grounded in source evidence.",
    )
    source: str | None = Field(
        default=None,
        description="Source document or metric that identified this risk.",
    )

    model_config = {"json_schema_extra": {"example": {
        "title": "Macro uncertainty in Europe",
        "description": "Management flagged continued softness in European client spending.",
        "source": "Q3 FY2024 earnings call transcript",
    }}}


class OpportunityItem(BaseModel):
    """A single growth opportunity identified from quantitative or qualitative sources.

    Include ONLY opportunities explicitly surfaced in the source data.
    Do NOT add items from general financial knowledge.
    """

    title: str = Field(
        description="Short opportunity title (≤ 10 words).",
    )
    description: str = Field(
        description="1–3 sentence description grounded in source evidence.",
    )
    source: str | None = Field(
        default=None,
        description="Source document or metric that identified this opportunity.",
    )

    model_config = {"json_schema_extra": {"example": {
        "title": "GenAI revenue acceleration",
        "description": "Annualised GenAI revenues crossed $1.5B with strong client adoption.",
        "source": "Q3 FY2024 earnings call transcript",
    }}}


# ---------------------------------------------------------------------------
# Source reference
# ---------------------------------------------------------------------------


class SourceReference(BaseModel):
    """A document or data source used to generate this forecast.

    Attributes:
        name:         Human-readable document name.
        document_type: Category of the source (e.g. 'quarterly_report', 'transcript').
        period:       Reporting period this source covers.
        relevance:    Brief note on how this source contributed to the forecast.
    """

    name: str = Field(description="Document filename or identifier.")
    document_type: str | None = Field(
        default=None,
        description="Type of document: 'quarterly_report', 'earnings_transcript', 'analyst_note', etc.",
    )
    period: str | None = Field(
        default=None,
        description="Reporting period covered by this source (e.g. 'Q3 FY2024').",
    )
    relevance: str | None = Field(
        default=None,
        description="Brief note on how this source was used in the forecast.",
    )

    model_config = {"json_schema_extra": {"example": {
        "name": "TCS_Q3_FY2024_Annual_Report.pdf",
        "document_type": "quarterly_report",
        "period": "Q3 FY2024",
        "relevance": "Primary source for revenue, margin, and headcount metrics.",
    }}}


# ---------------------------------------------------------------------------
# Top-level ForecastResponse
# ---------------------------------------------------------------------------


# Constrain confidence_score to the [0, 100] range.
ConfidenceScore = Annotated[float, Field(ge=0.0, le=100.0)]


class ForecastResponse(BaseModel):
    """Top-level forecast response returned to API consumers.

    Produced by the FinancialForecastAgent after completing its 6-step
    pipeline.  Every nested model is fully typed and JSON-serializable.

    Structure::

        {
            "company": "Tata Consultancy Services",
            "analysis_period": "Q3 FY2024",
            "financial_summary": { ... },
            "management_outlook": { ... },
            "forecast": { ... },
            "risks": [ ... ],
            "opportunities": [ ... ],
            "confidence_score": 85.0,
            "sources": [ ... ]
        }

    Anti-hallucination contract
    ---------------------------
    * Set nested narrative fields to null when evidence is insufficient.
    * risks and opportunities must contain ONLY items traceable to source data.
    * confidence_score = 0 when no data is available; 100 when all dimensions
      are fully covered by both quantitative and qualitative evidence.
    """

    model_config = {
        "json_schema_extra": {
            "title": "ForecastResponse",
            "description": (
                "Next-quarter financial forecast grounded in quarterly report metrics "
                "and earnings call transcript analysis. "
                "All fields are JSON-serializable. "
                "Null indicates insufficient evidence — do NOT hallucinate."
            ),
        }
    }

    company: str = Field(
        description="Name of the company being analysed (e.g. 'Tata Consultancy Services').",
    )
    analysis_period: str = Field(
        description=(
            "The period covered by the source documents used for this analysis "
            "(e.g. 'Q3 FY2024'). "
            "This is the look-back period, not the forecast period."
        ),
    )
    financial_summary: FinancialSummary = Field(
        default_factory=FinancialSummary,
        description="Key quantitative metrics extracted from the quarterly report.",
    )
    management_outlook: ManagementOutlook = Field(
        default_factory=ManagementOutlook,
        description="Qualitative signals extracted from earnings call transcripts.",
    )
    forecast: ForecastSection = Field(
        default_factory=ForecastSection,
        description="Structured next-quarter forecast across revenue, margin, hiring, and demand.",
    )
    risks: list[RiskItem] = Field(
        default_factory=list,
        description=(
            "Top risks for the next quarter. "
            "Include ONLY risks explicitly surfaced in the source data. Maximum 5 items."
        ),
    )
    opportunities: list[OpportunityItem] = Field(
        default_factory=list,
        description=(
            "Top growth opportunities for the next quarter. "
            "Include ONLY opportunities explicitly surfaced in the source data. Maximum 5 items."
        ),
    )
    confidence_score: ConfidenceScore = Field(
        default=0.0,
        description=(
            "Overall data quality and forecast confidence on a 0–100 scale. "
            "0 = no usable data; 100 = all dimensions fully covered by both "
            "quantitative metrics and qualitative transcript analysis."
        ),
    )
    sources: list[SourceReference] = Field(
        default_factory=list,
        description="All source documents and data references used to generate this forecast.",
    )

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def to_json(self, *, indent: int = 2) -> str:
        """Return the response as a formatted JSON string."""
        return self.model_dump_json(indent=indent)

    @property
    def forecast_period(self) -> str | None:
        """Shortcut to the forecast target period (from the nested ForecastSection)."""
        return self.forecast.period

    @property
    def has_full_coverage(self) -> bool:
        """True when all four forecast dimensions have a narrative."""
        f = self.forecast
        return all(
            dim.narrative is not None
            for dim in [
                f.revenue_trend,
                f.margin_outlook,
                f.hiring_outlook,
                f.demand_outlook,
            ]
        )
