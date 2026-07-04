"""
Pydantic models for structured qualitative analysis of earnings call transcripts.

These models define:
1. The JSON schema passed to ``with_structured_output()`` so the LLM produces
   exactly the right shape.
2. The validated Python objects returned to callers of QualitativeAnalysisTool.

Design rules (same as financial_metrics.py)
-------------------------------------------
* Every dimension field is Optional and defaults to None.
* The LLM must return null — not an empty string, not a guess — for any
  dimension that is not supported by the retrieved transcript context.
* Rich field descriptions act as embedded LLM instructions and Swagger docs.
* QualitativeInsight wraps every dimension so callers always get provenance
  (evidence quotes and confidence) alongside the narrative answer.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Confidence enum
# ---------------------------------------------------------------------------


class ConfidenceLevel(str, Enum):
    """How strongly the retrieved context supports the generated insight."""

    HIGH = "high"      # Multiple direct quotes corroborate the insight.
    MEDIUM = "medium"  # At least one relevant passage found; inference needed.
    LOW = "low"        # Weak or indirect signal; insight is tentative.


# ---------------------------------------------------------------------------
# Per-dimension value wrapper
# ---------------------------------------------------------------------------


class QualitativeInsight(BaseModel):
    """A single qualitative dimension insight grounded in retrieved context.

    Attributes:
        summary:   2–4 sentence narrative answer grounded in the transcript.
                   ``None`` if the dimension is not addressed in the context.
        evidence:  List of verbatim short quotes (≤ 40 words each) from the
                   retrieved transcript chunks that support ``summary``.
                   Empty list when ``summary`` is ``None``.
        confidence: How strongly the retrieved chunks support this insight.
                    ``None`` when ``summary`` is ``None``.
        sources:   List of source document identifiers (filenames) where the
                   supporting evidence was found.
    """

    summary: str | None = Field(
        default=None,
        description=(
            "A concise 2–4 sentence narrative insight for this dimension, "
            "written entirely from the retrieved transcript context. "
            "Return null if this dimension is not discussed in the context. "
            "Do NOT invent or infer beyond what is explicitly stated."
        ),
    )
    evidence: list[str] = Field(
        default_factory=list,
        description=(
            "Verbatim short excerpts (≤ 40 words each) from the retrieved "
            "transcript chunks that directly support the summary. "
            "Return an empty list when summary is null."
        ),
    )
    confidence: ConfidenceLevel | None = Field(
        default=None,
        description=(
            "Confidence level: 'high' if multiple direct quotes support the "
            "summary, 'medium' if one relevant passage was found, 'low' if the "
            "signal is weak or indirect. Return null when summary is null."
        ),
    )
    sources: list[str] = Field(
        default_factory=list,
        description=(
            "Filenames or document identifiers of the transcript chunks used "
            "to derive this insight. Return an empty list when summary is null."
        ),
    )

    @property
    def is_present(self) -> bool:
        """True when a narrative summary was successfully generated."""
        return self.summary is not None


# ---------------------------------------------------------------------------
# Top-level analysis schema — 10 dimensions
# ---------------------------------------------------------------------------


class QualitativeAnalysis(BaseModel):
    """Structured qualitative analysis of an earnings call transcript.

    All ten dimensions follow the QualitativeInsight shape.
    The LLM must populate every field; dimensions without supporting context
    must have ``summary: null`` — they must NOT be omitted or fabricated.

    Dimension definitions
    ---------------------
    management_sentiment
        Overall tone and confidence of management (CEO/CFO) during the call.
        Positive, cautious, defensive, or mixed?

    revenue_commentary
        Management's narrative about revenue performance, growth drivers,
        and any headwinds mentioned.

    margin_commentary
        Statements about operating / EBIT margins, levers, and guidance.

    hiring_trends
        Headcount changes, attrition commentary, and hiring intentions.

    ai_initiatives
        Any mentions of AI, GenAI, automation, or technology investments.

    client_spending
        Observations on client budget behaviour, discretionary spend,
        deal sizes, or ramp-up / ramp-down signals.

    geographical_trends
        Revenue or demand patterns across geographies (Americas, Europe, APAC).

    demand_outlook
        Forward-looking statements about pipeline, deal wins, and demand.

    risks
        Explicitly stated downside risks, macro concerns, or headwinds.

    opportunities
        Explicitly stated growth opportunities, deal pipeline, or tailwinds.
    """

    model_config = {
        "json_schema_extra": {
            "title": "QualitativeAnalysis",
            "description": (
                "Structured qualitative analysis grounded entirely in retrieved "
                "transcript context. Every field uses QualitativeInsight. "
                "Set summary to null for any dimension not covered by the context. "
                "Do NOT hallucinate — every claim must be traceable to the evidence list."
            ),
        }
    }

    management_sentiment: QualitativeInsight = Field(
        description=(
            "Overall management tone and confidence during the earnings call. "
            "Look for phrases indicating optimism, caution, or concern from the CEO/CFO. "
            "Set summary to null if tone cannot be determined from context."
        ),
    )
    revenue_commentary: QualitativeInsight = Field(
        description=(
            "Management narrative on revenue: growth drivers, headwinds, mix shifts. "
            "Look for statements explaining revenue trajectory and segment contributions. "
            "Set summary to null if not covered."
        ),
    )
    margin_commentary: QualitativeInsight = Field(
        description=(
            "Operating/EBIT margin discussion: levers, pressures, and any guidance. "
            "Look for salary hikes, utilisation, subcontracting, and pricing commentary. "
            "Set summary to null if not covered."
        ),
    )
    hiring_trends: QualitativeInsight = Field(
        description=(
            "Headcount additions or reductions, attrition rate trends, and hiring plans. "
            "Look for statements about fresher hiring, lateral hiring, or workforce size. "
            "Set summary to null if not covered."
        ),
    )
    ai_initiatives: QualitativeInsight = Field(
        description=(
            "Any AI, GenAI, automation, or technology investment initiatives mentioned. "
            "Look for product launches, client use cases, or internal AI deployments. "
            "Set summary to null if not covered."
        ),
    )
    client_spending: QualitativeInsight = Field(
        description=(
            "Client budget and discretionary spend behaviour. "
            "Look for comments on deal ramp-ups/ramp-downs, vendor consolidation, "
            "or client caution. Set summary to null if not covered."
        ),
    )
    geographical_trends: QualitativeInsight = Field(
        description=(
            "Revenue or demand patterns across geographies: Americas, Europe, APAC, India. "
            "Look for region-specific growth rates or commentary. "
            "Set summary to null if not covered."
        ),
    )
    demand_outlook: QualitativeInsight = Field(
        description=(
            "Forward-looking demand signals: pipeline strength, deal wins, TCV. "
            "Look for management guidance on near-term or medium-term demand. "
            "Set summary to null if not covered."
        ),
    )
    risks: QualitativeInsight = Field(
        description=(
            "Explicitly stated downside risks, macro concerns, or execution headwinds. "
            "Only include risks that management directly named — do not infer. "
            "Set summary to null if no risks are explicitly stated."
        ),
    )
    opportunities: QualitativeInsight = Field(
        description=(
            "Explicitly stated growth opportunities, secular tailwinds, or deal wins. "
            "Only include opportunities that management directly named — do not infer. "
            "Set summary to null if none are explicitly stated."
        ),
    )

    # ------------------------------------------------------------------
    # Computed helpers
    # ------------------------------------------------------------------

    _DIMENSION_NAMES: tuple[str, ...] = (
        "management_sentiment", "revenue_commentary", "margin_commentary",
        "hiring_trends", "ai_initiatives", "client_spending",
        "geographical_trends", "demand_outlook", "risks", "opportunities",
    )

    @property
    def present_dimensions(self) -> dict[str, QualitativeInsight]:
        """Return only dimensions where a summary was generated."""
        return {
            name: getattr(self, name)
            for name in self._DIMENSION_NAMES
            if getattr(self, name).is_present
        }

    @property
    def missing_dimensions(self) -> list[str]:
        """Return names of dimensions that could not be answered from context."""
        return [
            name for name in self._DIMENSION_NAMES
            if not getattr(self, name).is_present
        ]

    @property
    def coverage(self) -> float:
        """Fraction of dimensions answered (0.0 – 1.0)."""
        total = len(self._DIMENSION_NAMES)
        present = sum(
            1 for name in self._DIMENSION_NAMES
            if getattr(self, name).is_present
        )
        return round(present / total, 4)

    @property
    def all_sources(self) -> list[str]:
        """Deduplicated list of all source documents referenced across dimensions."""
        seen: set[str] = set()
        result: list[str] = []
        for name in self._DIMENSION_NAMES:
            for src in getattr(self, name).sources:
                if src not in seen:
                    seen.add(src)
                    result.append(src)
        return result
