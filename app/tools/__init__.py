"""
LangChain tools package.

Each tool is a self-contained unit that encapsulates a single capability
consumed by the financial agent.  Tools depend on abstractions (injectable
LLMs, configurable settings) — never on module-level singletons.

Available tools
---------------
FinancialDataExtractorTool
    Extracts 9 structured financial metrics from quarterly report text
    using LLM structured output via Pydantic.  Returns null for any
    metric not present in the source text.
"""

from app.tools.financial_extractor_tool import (
    FinancialDataExtractorTool,
    FinancialExtractorInput,
)

__all__ = [
    "FinancialDataExtractorTool",
    "FinancialExtractorInput",
]
