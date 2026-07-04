"""
Unit tests for app.tools.financial_extractor_tool and app.schemas.financial_metrics.

All LLM calls are fully mocked — no OpenAI API key or network access required.
Tests verify:
  - Schema model behaviour (MetricValue, FinancialMetrics properties)
  - Input validation and truncation (FinancialExtractorInput)
  - Tool happy path (all metrics present)
  - Tool partial extraction (some metrics null)
  - Tool empty extraction (all metrics null)
  - Tool serialisation helpers (run_as_json, run_as_dict)
  - Error handling (LLM failure → ServiceUnavailableError)
  - Anti-hallucination contract (null returned, not estimated value)
  - Async execution

Run with:
    pytest tests/unit/test_financial_extractor_tool.py -v
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.schemas.financial_metrics import FinancialMetrics, MetricValue
from app.tools.financial_extractor_tool import (
    FinancialDataExtractorTool,
    FinancialExtractorInput,
    _ExtractionChain,
    _MAX_INPUT_CHARS,
)
from app.utils.exceptions import DocumentProcessingError, ServiceUnavailableError


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _metric(value: float, unit: str = "USD million", period: str = "Q3 FY2024") -> MetricValue:
    """Convenience factory for a present MetricValue."""
    return MetricValue(
        value=value,
        unit=unit,
        period=period,
        notes=f"Extracted value {value} from report.",
    )


def _null_metric() -> MetricValue:
    """A MetricValue with no extracted data."""
    return MetricValue(value=None, unit=None, period=None, notes=None)


def _full_metrics() -> FinancialMetrics:
    """Return a FinancialMetrics with all 9 metrics populated."""
    return FinancialMetrics(
        revenue=_metric(6128.0, "USD million"),
        net_profit=_metric(1026.0, "USD million"),
        operating_margin=_metric(24.5, "%"),
        ebit_margin=_metric(24.1, "%"),
        eps=_metric(28.46, "INR", notes="Basic EPS for Q3 FY2024"),
        free_cash_flow=_metric(1200.0, "USD million"),
        total_employees=_metric(614795.0, "headcount"),
        attrition=_metric(12.5, "%"),
        constant_currency_growth=_metric(4.4, "%"),
    )


def _partial_metrics() -> FinancialMetrics:
    """Return a FinancialMetrics where only revenue and net_profit are present."""
    return FinancialMetrics(
        revenue=_metric(6128.0),
        net_profit=_metric(1026.0),
        operating_margin=_null_metric(),
        ebit_margin=_null_metric(),
        eps=_null_metric(),
        free_cash_flow=_null_metric(),
        total_employees=_null_metric(),
        attrition=_null_metric(),
        constant_currency_growth=_null_metric(),
    )


def _empty_metrics() -> FinancialMetrics:
    """Return a FinancialMetrics where all metrics are null."""
    return FinancialMetrics(
        revenue=_null_metric(),
        net_profit=_null_metric(),
        operating_margin=_null_metric(),
        ebit_margin=_null_metric(),
        eps=_null_metric(),
        free_cash_flow=_null_metric(),
        total_employees=_null_metric(),
        attrition=_null_metric(),
        constant_currency_growth=_null_metric(),
    )


def _make_mock_llm(return_value: FinancialMetrics) -> MagicMock:
    """Return a mock LLM whose chain always returns ``return_value``."""
    mock_llm = MagicMock()
    structured_llm = MagicMock()
    structured_llm.invoke = MagicMock(return_value=return_value)
    mock_llm.with_structured_output = MagicMock(return_value=structured_llm)
    # Make prompt | structured_llm work by mocking __or__
    chain_mock = MagicMock()
    chain_mock.invoke = MagicMock(return_value=return_value)
    mock_llm.__or__ = MagicMock(return_value=chain_mock)
    return mock_llm


SAMPLE_REPORT = """\
TCS Q3 FY2024 Financial Results

Revenue from operations for Q3 FY24 was $6,128 million, reflecting a
year-on-year growth of 4.0% in USD terms and 4.4% in constant currency.

Net income for the quarter was $1,026 million.

Operating margin for the quarter was 24.5%.  EBIT margin stood at 24.1%.

Earnings per share (Basic EPS) was INR 28.46 for Q3 FY2024.

Free Cash Flow was $1,200 million, representing a FCF conversion of 117%.

Total employee base was 614,795 as of December 31, 2023.

LTM attrition in IT services was 12.5%.
"""

SHORT_REPORT = "Revenue was $100M."


# ---------------------------------------------------------------------------
# MetricValue
# ---------------------------------------------------------------------------


class TestMetricValue:
    def test_is_present_true_when_value_set(self):
        m = _metric(100.0)
        assert m.is_present is True

    def test_is_present_false_when_value_none(self):
        m = _null_metric()
        assert m.is_present is False

    def test_all_fields_none_for_null_metric(self):
        m = _null_metric()
        assert m.value is None
        assert m.unit is None
        assert m.period is None
        assert m.notes is None

    def test_accepts_zero_as_valid_value(self):
        m = MetricValue(value=0.0, unit="%")
        assert m.is_present is True
        assert m.value == 0.0

    def test_accepts_negative_value(self):
        m = MetricValue(value=-50.0, unit="USD million")
        assert m.is_present is True

    def test_model_is_serialisable_to_dict(self):
        m = _metric(500.0)
        d = m.model_dump()
        assert d["value"] == 500.0
        assert "unit" in d


# ---------------------------------------------------------------------------
# FinancialMetrics
# ---------------------------------------------------------------------------


class TestFinancialMetrics:
    def test_present_metrics_returns_only_non_null(self):
        metrics = _partial_metrics()
        present = metrics.present_metrics
        assert "revenue" in present
        assert "net_profit" in present
        assert "operating_margin" not in present

    def test_missing_metrics_returns_only_null_fields(self):
        metrics = _partial_metrics()
        missing = metrics.missing_metrics
        assert "operating_margin" in missing
        assert "revenue" not in missing

    def test_extraction_coverage_all_present(self):
        metrics = _full_metrics()
        assert metrics.extraction_coverage == 1.0

    def test_extraction_coverage_none_present(self):
        metrics = _empty_metrics()
        assert metrics.extraction_coverage == 0.0

    def test_extraction_coverage_partial(self):
        metrics = _partial_metrics()  # 2 of 9 present
        assert metrics.extraction_coverage == pytest.approx(2 / 9, abs=1e-4)

    def test_all_nine_fields_present_in_schema(self):
        fields = set(FinancialMetrics.model_fields.keys())
        expected = {
            "revenue", "net_profit", "operating_margin", "ebit_margin",
            "eps", "free_cash_flow", "total_employees", "attrition",
            "constant_currency_growth",
        }
        assert expected.issubset(fields)

    def test_model_dump_includes_all_nine_metrics(self):
        metrics = _full_metrics()
        d = metrics.model_dump()
        for key in ("revenue", "net_profit", "operating_margin", "ebit_margin",
                    "eps", "free_cash_flow", "total_employees", "attrition",
                    "constant_currency_growth"):
            assert key in d

    def test_model_is_serialisable_to_json(self):
        metrics = _full_metrics()
        json_str = metrics.model_dump_json()
        parsed = json.loads(json_str)
        assert parsed["revenue"]["value"] == 6128.0


# ---------------------------------------------------------------------------
# FinancialExtractorInput — validation
# ---------------------------------------------------------------------------


class TestFinancialExtractorInput:
    def test_valid_input_passes(self):
        inp = FinancialExtractorInput(report_text=SAMPLE_REPORT)
        assert inp.report_text == SAMPLE_REPORT

    def test_too_short_input_raises(self):
        with pytest.raises(Exception):
            FinancialExtractorInput(report_text="short")

    def test_truncation_applied_to_oversized_input(self):
        oversized = "A" * (_MAX_INPUT_CHARS + 10_000)
        inp = FinancialExtractorInput(report_text=oversized)
        assert len(inp.report_text) == _MAX_INPUT_CHARS

    def test_input_within_limit_not_truncated(self):
        normal = "A" * 1000
        inp = FinancialExtractorInput(report_text=normal)
        assert len(inp.report_text) == 1000

    def test_exact_limit_not_truncated(self):
        exact = "B" * _MAX_INPUT_CHARS
        inp = FinancialExtractorInput(report_text=exact)
        assert len(inp.report_text) == _MAX_INPUT_CHARS


# ---------------------------------------------------------------------------
# _ExtractionChain
# ---------------------------------------------------------------------------


class TestExtractionChain:
    def _make_chain(self, return_value: FinancialMetrics) -> _ExtractionChain:
        mock_llm = MagicMock()
        chain_mock = MagicMock()
        chain_mock.invoke.return_value = return_value
        mock_llm.with_structured_output.return_value = chain_mock
        # Patch ChatPromptTemplate.__or__ so prompt | structured_llm returns chain_mock
        with patch("app.tools.financial_extractor_tool.ChatPromptTemplate") as mock_prompt_cls:
            prompt_instance = MagicMock()
            prompt_instance.__or__ = MagicMock(return_value=chain_mock)
            mock_prompt_cls.from_messages.return_value = prompt_instance
            return _ExtractionChain(mock_llm)

    def test_invoke_returns_financial_metrics(self):
        expected = _full_metrics()
        chain = self._make_chain(expected)
        # Directly patch internal chain
        chain._chain = MagicMock()
        chain._chain.invoke.return_value = expected
        result = chain.invoke(SAMPLE_REPORT)
        assert isinstance(result, FinancialMetrics)

    def test_invoke_raises_service_unavailable_on_rate_limit(self):
        chain = self._make_chain(_empty_metrics())
        chain._chain = MagicMock()
        chain._chain.invoke.side_effect = Exception("rate limit exceeded")
        with pytest.raises(ServiceUnavailableError):
            chain.invoke(SAMPLE_REPORT)

    def test_invoke_raises_service_unavailable_on_timeout(self):
        chain = self._make_chain(_empty_metrics())
        chain._chain = MagicMock()
        chain._chain.invoke.side_effect = Exception("connection timeout")
        with pytest.raises(ServiceUnavailableError):
            chain.invoke(SAMPLE_REPORT)

    def test_invoke_raises_document_processing_error_on_schema_error(self):
        chain = self._make_chain(_empty_metrics())
        chain._chain = MagicMock()
        chain._chain.invoke.side_effect = Exception("unexpected schema mismatch")
        with pytest.raises(DocumentProcessingError):
            chain.invoke(SAMPLE_REPORT)


# ---------------------------------------------------------------------------
# FinancialDataExtractorTool — happy path
# ---------------------------------------------------------------------------


class TestFinancialDataExtractorToolHappyPath:
    def _make_tool(self, metrics: FinancialMetrics) -> FinancialDataExtractorTool:
        mock_llm = MagicMock()
        chain_mock = MagicMock()
        chain_mock.invoke.return_value = metrics
        with patch("app.tools.financial_extractor_tool.ChatPromptTemplate") as mock_pt:
            prompt_inst = MagicMock()
            prompt_inst.__or__ = MagicMock(return_value=chain_mock)
            mock_pt.from_messages.return_value = prompt_inst
            tool = FinancialDataExtractorTool(llm=mock_llm)
        # Inject chain directly for full control
        tool._chain._chain = chain_mock
        return tool

    def test_run_returns_financial_metrics(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert isinstance(result, FinancialMetrics)

    def test_run_extracts_revenue_value(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.revenue.value == 6128.0

    def test_run_extracts_net_profit(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.net_profit.value == 1026.0

    def test_run_extracts_operating_margin(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.operating_margin.value == 24.5

    def test_run_extracts_ebit_margin(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.ebit_margin.value == 24.1

    def test_run_extracts_eps(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.eps.value == 28.46

    def test_run_extracts_free_cash_flow(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.free_cash_flow.value == 1200.0

    def test_run_extracts_total_employees(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.total_employees.value == 614795.0

    def test_run_extracts_attrition(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.attrition.value == 12.5

    def test_run_extracts_cc_growth(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.constant_currency_growth.value == 4.4

    def test_full_coverage_when_all_present(self):
        tool = self._make_tool(_full_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.extraction_coverage == 1.0


# ---------------------------------------------------------------------------
# FinancialDataExtractorTool — null / partial extraction
# ---------------------------------------------------------------------------


class TestFinancialDataExtractorToolNullPath:
    def _make_tool(self, metrics: FinancialMetrics) -> FinancialDataExtractorTool:
        mock_llm = MagicMock()
        chain_mock = MagicMock()
        chain_mock.invoke.return_value = metrics
        with patch("app.tools.financial_extractor_tool.ChatPromptTemplate") as mock_pt:
            prompt_inst = MagicMock()
            prompt_inst.__or__ = MagicMock(return_value=chain_mock)
            mock_pt.from_messages.return_value = prompt_inst
            tool = FinancialDataExtractorTool(llm=mock_llm)
        tool._chain._chain = chain_mock
        return tool

    def test_missing_metrics_are_null_not_estimated(self):
        """Core anti-hallucination contract: absent metrics must be None."""
        tool = self._make_tool(_partial_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.operating_margin.value is None
        assert result.attrition.value is None

    def test_partial_coverage_reflects_null_fields(self):
        tool = self._make_tool(_partial_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.extraction_coverage == pytest.approx(2 / 9, abs=1e-4)

    def test_zero_coverage_when_all_null(self):
        tool = self._make_tool(_empty_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert result.extraction_coverage == 0.0

    def test_missing_metrics_list_correct(self):
        tool = self._make_tool(_partial_metrics())
        result = tool._run(SAMPLE_REPORT)
        missing = result.missing_metrics
        for field in ("operating_margin", "ebit_margin", "eps", "free_cash_flow",
                      "total_employees", "attrition", "constant_currency_growth"):
            assert field in missing

    def test_all_nine_fields_listed_as_missing_when_empty(self):
        tool = self._make_tool(_empty_metrics())
        result = tool._run(SAMPLE_REPORT)
        assert len(result.missing_metrics) == 9


# ---------------------------------------------------------------------------
# FinancialDataExtractorTool — serialisation helpers
# ---------------------------------------------------------------------------


class TestFinancialDataExtractorToolSerialisation:
    def _make_tool(self, metrics: FinancialMetrics) -> FinancialDataExtractorTool:
        mock_llm = MagicMock()
        chain_mock = MagicMock()
        chain_mock.invoke.return_value = metrics
        with patch("app.tools.financial_extractor_tool.ChatPromptTemplate") as mock_pt:
            prompt_inst = MagicMock()
            prompt_inst.__or__ = MagicMock(return_value=chain_mock)
            mock_pt.from_messages.return_value = prompt_inst
            tool = FinancialDataExtractorTool(llm=mock_llm)
        tool._chain._chain = chain_mock
        return tool

    def test_run_as_json_returns_valid_json_string(self):
        tool = self._make_tool(_full_metrics())
        json_str = tool.run_as_json(SAMPLE_REPORT)
        parsed = json.loads(json_str)
        assert "revenue" in parsed

    def test_run_as_json_revenue_value_present(self):
        tool = self._make_tool(_full_metrics())
        parsed = json.loads(tool.run_as_json(SAMPLE_REPORT))
        assert parsed["revenue"]["value"] == 6128.0

    def test_run_as_json_null_metrics_serialised_as_none(self):
        tool = self._make_tool(_partial_metrics())
        parsed = json.loads(tool.run_as_json(SAMPLE_REPORT))
        assert parsed["operating_margin"]["value"] is None

    def test_run_as_dict_returns_dict(self):
        tool = self._make_tool(_full_metrics())
        result = tool.run_as_dict(SAMPLE_REPORT)
        assert isinstance(result, dict)
        assert "revenue" in result

    def test_run_as_dict_values_match_model(self):
        tool = self._make_tool(_full_metrics())
        result = tool.run_as_dict(SAMPLE_REPORT)
        assert result["net_profit"]["value"] == 1026.0


# ---------------------------------------------------------------------------
# FinancialDataExtractorTool — error handling
# ---------------------------------------------------------------------------


class TestFinancialDataExtractorToolErrors:
    def _make_tool_with_failing_chain(self, exc: Exception) -> FinancialDataExtractorTool:
        mock_llm = MagicMock()
        chain_mock = MagicMock()
        chain_mock.invoke.side_effect = exc
        with patch("app.tools.financial_extractor_tool.ChatPromptTemplate") as mock_pt:
            prompt_inst = MagicMock()
            prompt_inst.__or__ = MagicMock(return_value=chain_mock)
            mock_pt.from_messages.return_value = prompt_inst
            tool = FinancialDataExtractorTool(llm=mock_llm)
        tool._chain._chain = chain_mock
        return tool

    def test_service_unavailable_on_rate_limit(self):
        tool = self._make_tool_with_failing_chain(
            ServiceUnavailableError("OpenAI API")
        )
        with pytest.raises(ServiceUnavailableError):
            tool._run(SAMPLE_REPORT)

    def test_document_processing_error_on_schema_failure(self):
        tool = self._make_tool_with_failing_chain(
            DocumentProcessingError("LLM returned an unexpected response")
        )
        with pytest.raises(DocumentProcessingError):
            tool._run(SAMPLE_REPORT)

    def test_too_short_input_raises_validation_error(self):
        mock_llm = MagicMock()
        chain_mock = MagicMock()
        with patch("app.tools.financial_extractor_tool.ChatPromptTemplate") as mock_pt:
            prompt_inst = MagicMock()
            prompt_inst.__or__ = MagicMock(return_value=chain_mock)
            mock_pt.from_messages.return_value = prompt_inst
            tool = FinancialDataExtractorTool(llm=mock_llm)
        with pytest.raises(Exception):
            tool._run("too short")


# ---------------------------------------------------------------------------
# FinancialDataExtractorTool — async
# ---------------------------------------------------------------------------


class TestFinancialDataExtractorToolAsync:
    def _make_tool(self, metrics: FinancialMetrics) -> FinancialDataExtractorTool:
        mock_llm = MagicMock()
        chain_mock = MagicMock()
        chain_mock.invoke.return_value = metrics
        with patch("app.tools.financial_extractor_tool.ChatPromptTemplate") as mock_pt:
            prompt_inst = MagicMock()
            prompt_inst.__or__ = MagicMock(return_value=chain_mock)
            mock_pt.from_messages.return_value = prompt_inst
            tool = FinancialDataExtractorTool(llm=mock_llm)
        tool._chain._chain = chain_mock
        return tool

    @pytest.mark.asyncio
    async def test_arun_returns_financial_metrics(self):
        tool = self._make_tool(_full_metrics())
        result = await tool._arun(SAMPLE_REPORT)
        assert isinstance(result, FinancialMetrics)

    @pytest.mark.asyncio
    async def test_arun_returns_same_result_as_run(self):
        tool = self._make_tool(_full_metrics())
        sync_result = tool._run(SAMPLE_REPORT)
        async_result = await tool._arun(SAMPLE_REPORT)
        assert sync_result.model_dump() == async_result.model_dump()


# ---------------------------------------------------------------------------
# Tool metadata
# ---------------------------------------------------------------------------


class TestFinancialDataExtractorToolMetadata:
    def _make_tool(self) -> FinancialDataExtractorTool:
        mock_llm = MagicMock()
        chain_mock = MagicMock()
        chain_mock.invoke.return_value = _empty_metrics()
        with patch("app.tools.financial_extractor_tool.ChatPromptTemplate") as mock_pt:
            prompt_inst = MagicMock()
            prompt_inst.__or__ = MagicMock(return_value=chain_mock)
            mock_pt.from_messages.return_value = prompt_inst
            return FinancialDataExtractorTool(llm=mock_llm)

    def test_tool_name(self):
        tool = self._make_tool()
        assert tool.name == "financial_data_extractor"

    def test_tool_description_mentions_all_metrics(self):
        tool = self._make_tool()
        desc = tool.description.lower()
        for kw in ("revenue", "net profit", "eps", "attrition", "free cash flow"):
            assert kw in desc

    def test_tool_description_mentions_null_policy(self):
        tool = self._make_tool()
        assert "null" in tool.description.lower()

    def test_tool_description_mentions_no_hallucination(self):
        tool = self._make_tool()
        assert "hallucinate" in tool.description.lower() or "does not" in tool.description.lower()

    def test_args_schema_is_financial_extractor_input(self):
        tool = self._make_tool()
        assert tool.args_schema is FinancialExtractorInput
