"""
QualitativeAnalysisTool — LangChain tool for transcript qualitative analysis.

Architecture
------------

    QualitativeAnalysisTool        (LangChain BaseTool)
        │
        ├── RetrieverService       retrieves top-5 relevant transcript chunks
        └── _AnalysisChain         prompt | ChatOpenAI.with_structured_output
                                   → QualitativeAnalysis

Flow per invocation
-------------------
1. Validate and clean the user question.
2. Retrieve the top-5 relevant chunks from the FAISS transcript index.
3. Build a context block by joining the retrieved chunk texts.
4. Pass context + question to the LLM with structured output.
5. Validate and return a QualitativeAnalysis object.

Anti-hallucination guarantees
------------------------------
* System prompt explicitly forbids using knowledge outside the context block.
* ``null`` is required for any dimension not supported by the retrieved chunks.
* Retrieved source filenames are injected into the prompt so the LLM can
  populate the ``sources`` field accurately.
* Temperature = 0.
"""

from __future__ import annotations

from typing import Any, Type

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.rag.retriever import RetrieverService
from app.schemas.qualitative_analysis import QualitativeAnalysis
from app.utils.exceptions import DocumentProcessingError, ServiceUnavailableError
from app.utils.logger import get_logger

logger = get_logger(__name__)

_MAX_RETRIES: int = 3

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a specialist financial analyst assistant. Your only task is to analyze \
earnings call transcript excerpts and extract structured qualitative insights.

## Strict rules — follow them without exception
1. Use ONLY information present in the CONTEXT BLOCK below.
2. For any dimension not discussed in the context, set ``summary`` to null, \
``evidence`` to [], ``confidence`` to null, and ``sources`` to [].
3. Do NOT use your general financial knowledge. Do NOT hallucinate.
4. ``evidence`` must contain verbatim short quotes (≤ 40 words) from the context.
5. ``sources`` must be populated from the filenames listed in the context.
6. Write ``summary`` in 2–4 concise sentences only.
7. Return exactly the JSON schema provided — do not add or remove fields.

## Dimensions to analyze
| Field                  | What to look for                                               |
|------------------------|----------------------------------------------------------------|
| management_sentiment   | CEO/CFO tone: optimistic, cautious, confident, defensive       |
| revenue_commentary     | Revenue growth drivers, headwinds, segment mix                 |
| margin_commentary      | Operating/EBIT margin levers, salary, utilisation, pricing     |
| hiring_trends          | Headcount, attrition, fresher/lateral hiring plans             |
| ai_initiatives         | AI, GenAI, automation, technology investment mentions          |
| client_spending        | Client budget behaviour, discretionary spend, deal ramps       |
| geographical_trends    | Region-specific growth or demand commentary                    |
| demand_outlook         | Pipeline strength, deal wins, TCV, forward demand guidance     |
| risks                  | Explicitly stated headwinds, macro risks, execution concerns   |
| opportunities          | Explicitly stated growth opportunities, tailwinds, deal wins   |
"""

_HUMAN_PROMPT = """\
QUESTION: {question}

--- CONTEXT BLOCK (retrieved transcript excerpts) ---
{context}
--- END CONTEXT BLOCK ---

Analyze the context block and return structured qualitative insights. \
Set summary to null for any dimension not discussed in the context.
"""

# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------


class QualitativeAnalysisInput(BaseModel):
    """Input schema for QualitativeAnalysisTool."""

    question: str = Field(
        description=(
            "A natural-language question about the earnings call transcript. "
            "The tool retrieves relevant transcript chunks and generates "
            "structured qualitative insights based on the retrieved context."
        ),
        min_length=5,
        max_length=500,
    )


# ---------------------------------------------------------------------------
# Internal analysis chain
# ---------------------------------------------------------------------------


class _AnalysisChain:
    """Encapsulates prompt → structured LLM → QualitativeAnalysis."""

    def __init__(self, llm: Any) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [("system", _SYSTEM_PROMPT), ("human", _HUMAN_PROMPT)]
        )
        structured_llm = llm.with_structured_output(
            QualitativeAnalysis,
            include_raw=False,
        )
        self._chain = prompt | structured_llm

    def invoke(self, question: str, context: str) -> QualitativeAnalysis:
        try:
            return self._chain.invoke({"question": question, "context": context})
        except Exception as exc:
            exc_str = str(exc).lower()
            if any(kw in exc_str for kw in ("rate limit", "timeout", "connection", "api")):
                raise ServiceUnavailableError(
                    "OpenAI API",
                    details={"reason": str(exc)},
                ) from exc
            raise DocumentProcessingError(
                "LLM returned an unexpected response during qualitative analysis.",
                details={"reason": str(exc)},
            ) from exc


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


class QualitativeAnalysisTool(BaseTool):
    """LangChain tool for grounded qualitative analysis of earnings transcripts.

    Retrieves relevant chunks from the FAISS transcript vector store and
    passes them as context to the LLM, which produces a structured
    QualitativeAnalysis covering 10 qualitative dimensions.

    Args:
        retriever_service: A loaded :class:`RetrieverService` instance.
        llm:               A LangChain chat model.  Defaults to ChatOpenAI
                           (temperature=0) built from app settings.
        top_k:             Number of transcript chunks to retrieve per query.
                           Defaults to 5.

    Example::

        tool = QualitativeAnalysisTool(retriever_service=retriever)
        analysis: QualitativeAnalysis = tool.run("What did management say about AI?")

        print(analysis.ai_initiatives.summary)
        print(analysis.coverage)
    """

    name: str = "qualitative_analysis"
    description: str = (
        "Analyzes earnings call transcripts to extract structured qualitative insights. "
        "Input must be a natural-language question about the transcript content. "
        "Returns structured JSON covering: Management Sentiment, Revenue Commentary, "
        "Margin Commentary, Hiring Trends, AI Initiatives, Client Spending, "
        "Geographical Trends, Demand Outlook, Risks, and Opportunities. "
        "All answers are grounded in retrieved transcript context. "
        "Returns null for any dimension not covered in the transcripts. "
        "Does not hallucinate."
    )
    args_schema: Type[BaseModel] = QualitativeAnalysisInput

    # Private attributes — bypasses Pydantic field serialisation.
    _retriever: RetrieverService = None        # type: ignore[assignment]
    _chain: _AnalysisChain = None              # type: ignore[assignment]
    _top_k: int = 5

    def __init__(
        self,
        retriever_service: RetrieverService,
        llm: Any = None,
        top_k: int = 5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_retriever", retriever_service)
        object.__setattr__(self, "_top_k", top_k)
        resolved_llm = llm or self._default_llm()
        object.__setattr__(self, "_chain", _AnalysisChain(resolved_llm))

    # ------------------------------------------------------------------
    # BaseTool interface
    # ------------------------------------------------------------------

    def _run(self, question: str, **kwargs: Any) -> QualitativeAnalysis:
        """Retrieve chunks then run structured LLM analysis.

        Args:
            question: Natural-language question about the transcript.

        Returns:
            A validated :class:`QualitativeAnalysis` instance.
        """
        logger.info(
            "QualitativeAnalysisTool invoked",
            extra={"question_chars": len(question), "top_k": self._top_k},
        )

        # Step 1 — retrieve relevant transcript chunks.
        retrieved = self._retriever.retrieve(question, k=self._top_k)

        if not retrieved:
            logger.warning("QualitativeAnalysisTool: no chunks retrieved for question.")

        # Step 2 — build context block with source attribution.
        context = self._build_context(retrieved)

        # Step 3 — run LLM analysis.
        result: QualitativeAnalysis = self._chain.invoke(question, context)

        logger.info(
            "QualitativeAnalysisTool complete",
            extra={
                "coverage": result.coverage,
                "present_dimensions": list(result.present_dimensions.keys()),
                "chunks_used": len(retrieved),
            },
        )

        return result

    async def _arun(self, question: str, **kwargs: Any) -> QualitativeAnalysis:
        """Async entry point — delegates to synchronous implementation."""
        return self._run(question, **kwargs)

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def run_as_json(self, question: str) -> str:
        """Run analysis and return the result as an indented JSON string."""
        return self._run(question).model_dump_json(indent=2)

    def run_as_dict(self, question: str) -> dict:
        """Run analysis and return the result as a plain Python dict."""
        return self._run(question).model_dump()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_context(retrieved) -> str:
        """Format retrieved chunks into a labelled context block.

        Each chunk is prefixed with its source filename and rank so the LLM
        can accurately populate the ``sources`` field.
        """
        if not retrieved:
            return "No relevant transcript excerpts were retrieved."

        parts: list[str] = []
        for chunk in retrieved:
            parts.append(
                f"[Source: {chunk.source} | Rank: {chunk.rank}]\n{chunk.text}"
            )
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _default_llm() -> Any:
        """Build the default ChatGoogleGenerativeAI instance from application settings."""
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "langchain-google-genai is required: pip install langchain-google-genai"
            ) from exc

        from app.utils.config import get_settings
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
