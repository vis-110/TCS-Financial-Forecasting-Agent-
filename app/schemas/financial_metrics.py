"""
Pydantic models for structured financial metric extraction.

These models serve two purposes:

1. They are the schema passed to ``with_structured_output()`` so the LLM
   knows exactly what JSON shape to produce.
2. They are the validated Python objects returned to callers of
   FinancialDataExtractorTool.

Design rules
------------
* Every metric field is ``Optional`` and defaults to ``None``.
  The LLM is instructed to use ``null`` rather than hallucinate a value.
* Each field carries a ``description`` that is embedded in the JSON schema
  sent to the LLM — clear descriptions improve extraction accuracy.
* ``MetricValue`` wraps a raw number with its unit and a confidence flag,
  giving callers enough context to use the value safely downstream.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Metric value wrapper
# ---------------------------------------------------------------------------


class MetricValue(BaseModel):
    """A single extracted numeric metric with provenance metadata.

    Attributes:
        value:    The numeric value exactly as found in the source text.
                  ``None`` if the metric is not present in the report.
        unit:     Currency / percentage / count label as written in the source
                  (e.g. "USD million", "%", "INR crore", "headcount").
                  ``None`` when value is ``None``.
        period:   The reporting period this value belongs to
                  (e.g. "Q3 FY2024", "H1 2024").  ``None`` when unavailable.
        notes:    Short verbatim excerpt or clarifying note from the source
                  text that supports this value.  Useful for auditability.
                  ``None`` when value is ``None``.
    """

    value: float | None = Field(
        default=None,
        description=(
            "The numeric value of the metric extracted from the report. "
            "Return null if the metric is not mentioned or cannot be determined "
            "with confidence. Do NOT invent or estimate a value."
        ),
    )
    unit: str | None = Field(
        default=None,
        description=(
            "The unit of measurement as written in the source text "
            "(e.g. 'USD million', 'INR crore', '%', 'number of employees'). "
            "Return null if value is null."
        ),
    )
    period: str | None = Field(
        default=None,
        description=(
            "The specific reporting period this value refers to "
            "(e.g. 'Q3 FY2024', 'Q2 2024', 'YTD'). "
            "Return null if not explicitly stated."
        ),
    )
    notes: str | None = Field(
        default=None,
        description=(
            "A short verbatim excerpt (≤ 30 words) from the source that "
            "supports this value, or a brief clarifying note. "
            "Return null if value is null."
        ),
    )

    @property
    def is_present(self) -> bool:
        """True when a numeric value was successfully extracted."""
        return self.value is not None


# ---------------------------------------------------------------------------
# Main extraction schema — 9 metrics
# ---------------------------------------------------------------------------


class FinancialMetrics(BaseModel):
    """Structured output schema for financial metric extraction.

    All nine metrics follow the same ``MetricValue`` shape.
    The LLM must populate every field; fields without a value in the
    source text must have ``value: null`` — they must NOT be omitted.

    Metric definitions
    ------------------
    revenue
        Total revenue / net revenue / turnover for the period.

    net_profit
        Net income / profit after tax (PAT) for the period.

    operating_margin
        Operating profit as a percentage of revenue.
        Express as a percentage value (e.g. 24.5 for 24.5%).

    ebit_margin
        Earnings before interest and taxes as a percentage of revenue.
        Express as a percentage value.

    eps
        Earnings per share (basic or diluted — note which in ``notes``).

    free_cash_flow
        Operating cash flow minus capital expenditures.

    total_employees
        Total headcount / workforce size at period end.
        ``unit`` should be "headcount".

    attrition
        Employee attrition / voluntary attrition rate.
        Express as a percentage value (e.g. 12.3 for 12.3%).

    constant_currency_growth
        Year-over-year revenue growth in constant currency terms.
        Express as a percentage value.
    """

    model_config = {
        "json_schema_extra": {
            "title": "FinancialMetrics",
            "description": (
                "Structured financial metrics extracted from a quarterly report. "
                "Every field uses MetricValue. Set value to null for any metric "
                "that is not present or cannot be determined from the source text. "
                "Do NOT hallucinate values."
            ),
        }
    }

    revenue: MetricValue = Field(
        description=(
            "Total revenue or net revenue for the quarter. "
            "Look for labels like 'Revenue', 'Net Revenue', 'Turnover', 'Total Income'. "
            "Set value to null if not found."
        ),
    )
    net_profit: MetricValue = Field(
        description=(
            "Net profit / net income / profit after tax (PAT). "
            "Look for 'Net Income', 'Net Profit', 'PAT', 'Profit for the period'. "
            "Set value to null if not found."
        ),
    )
    operating_margin: MetricValue = Field(
        description=(
            "Operating margin as a percentage of revenue. "
            "Look for 'Operating Margin', 'EBIT Margin', 'Operating Income %'. "
            "Express as percentage (e.g. 24.5 means 24.5%). "
            "Set value to null if not found."
        ),
    )
    ebit_margin: MetricValue = Field(
        description=(
            "EBIT margin — earnings before interest and taxes as a percentage of revenue. "
            "Look for 'EBIT Margin', 'EBIT %'. "
            "Express as percentage. Set value to null if not found."
        ),
    )
    eps: MetricValue = Field(
        description=(
            "Earnings per share. "
            "Look for 'EPS', 'Basic EPS', 'Diluted EPS'. "
            "Note in the 'notes' field whether it is basic or diluted. "
            "Set value to null if not found."
        ),
    )
    free_cash_flow: MetricValue = Field(
        description=(
            "Free cash flow = operating cash flow minus capital expenditures. "
            "Look for 'Free Cash Flow', 'FCF'. "
            "Set value to null if not found."
        ),
    )
    total_employees: MetricValue = Field(
        description=(
            "Total number of employees / headcount at the end of the period. "
            "Look for 'Employees', 'Headcount', 'Workforce', 'Associates'. "
            "unit should be 'headcount'. Set value to null if not found."
        ),
    )
    attrition: MetricValue = Field(
        description=(
            "Employee attrition or voluntary attrition rate as a percentage. "
            "Look for 'Attrition', 'Voluntary Attrition', 'Attrition Rate'. "
            "Express as percentage (e.g. 12.3 means 12.3%). "
            "Set value to null if not found."
        ),
    )
    constant_currency_growth: MetricValue = Field(
        description=(
            "Year-over-year revenue growth in constant currency terms as a percentage. "
            "Look for 'CC Growth', 'Constant Currency Growth', 'Revenue Growth in CC'. "
            "Express as percentage. Set value to null if not found."
        ),
    )

    @property
    def present_metrics(self) -> dict[str, MetricValue]:
        """Return only the metrics where a value was extracted."""
        return {
            name: metric
            for name, metric in self._iter_metrics()
            if metric.is_present
        }

    @property
    def missing_metrics(self) -> list[str]:
        """Return field names of metrics that could not be extracted."""
        return [name for name, metric in self._iter_metrics() if not metric.is_present]

    @property
    def extraction_coverage(self) -> float:
        """Fraction of metrics successfully extracted (0.0 – 1.0)."""
        all_metrics = list(self._iter_metrics())
        if not all_metrics:
            return 0.0
        present = sum(1 for _, m in all_metrics if m.is_present)
        return round(present / len(all_metrics), 4)

    def _iter_metrics(self):
        """Yield (field_name, MetricValue) for all nine metrics."""
        for name in (
            "revenue", "net_profit", "operating_margin", "ebit_margin",
            "eps", "free_cash_flow", "total_employees", "attrition",
            "constant_currency_growth",
        ):
            yield name, getattr(self, name)
