# TCS ForCost — AI-Powered Financial Forecast API

> A production-quality LangChain agent that reads TCS quarterly reports and earnings call transcripts, extracts structured financial metrics and qualitative signals, and generates a grounded next-quarter forecast via a 5-step deterministic pipeline — served over a FastAPI REST endpoint with MySQL persistence.

> **LLM Provider:** Google Gemini (`gemini-2.0-flash`) via `langchain-google-genai`

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture Diagram](#2-architecture-diagram)
3. [Folder Structure](#3-folder-structure)
4. [AI Stack](#4-ai-stack)
5. [LangChain Design](#5-langchain-design)
6. [FinancialDataExtractorTool](#6-financialdataextractortool)
7. [QualitativeAnalysisTool](#7-qualitativeanalysistool)
8. [Agent Workflow](#8-agent-workflow)
9. [Prompt Engineering Strategy](#9-prompt-engineering-strategy)
10. [RAG Pipeline](#10-rag-pipeline)
11. [MySQL Logging](#11-mysql-logging)
12. [Installation](#12-installation)
13. [Configuration](#13-configuration)
14. [Environment Variables](#14-environment-variables)
15. [Running FastAPI](#15-running-fastapi)
16. [Testing the API](#16-testing-the-api)
17. [Future Improvements](#17-future-improvements)
18. [Known Limitations](#18-known-limitations)
19. [Evaluation Strategy](#19-evaluation-strategy)

---

## 1. Project Overview

TCS ForCost is an AI-powered financial forecasting system built for the TCS quarterly results use case. Given a set of quarterly report PDFs and earnings call transcripts, the system:

- Extracts 9 structured financial metrics (revenue, margins, EPS, headcount, attrition, etc.) using an LLM with structured output
- Retrieves semantically relevant transcript passages from a FAISS vector store
- Analyses 10 qualitative dimensions (management sentiment, demand outlook, AI initiatives, risks, opportunities, etc.)
- Synthesises quantitative and qualitative evidence into a unified investment brief
- Generates a structured next-quarter forecast covering Revenue Trend, Margin Outlook, Hiring Outlook, Demand Outlook, Risks, Opportunities, and a Confidence Score
- Persists every request and response to MySQL for auditability
- Serves all of the above through a single authenticated FastAPI endpoint

The architecture is intentionally **deterministic and auditable**. Rather than a ReAct loop where the LLM decides which tools to call, the pipeline executes a fixed 6-step sequence. Every intermediate artifact — raw text, extracted metrics, retrieved chunks, qualitative analysis, synthesis brief, final forecast — is captured in a `PipelineResult` for tracing and debugging.

---

## 2. Architecture Diagram

```mermaid
flowchart TD
    Client([HTTP Client]) -->|POST /api/v1/forecast| Router

    subgraph FastAPI["FastAPI Application"]
        Router[Forecast Router\napp/api/v1/forecast.py]
        Router --> Service[ForecastService\napp/services/forecast_service.py]
        Service -->|thread-pool executor| Agent
        Service -->|persist ForecastLog| MySQL[(MySQL\nforecast_logs)]
    end

    subgraph Agent["FinancialForecastAgent — 6-Step Pipeline"]
        S1[Step 1\nLoad PDFs\nFinancialDocumentLoader]
        S2[Step 2\nExtract Metrics\nFinancialDataExtractorTool]
        S3[Step 3\nLoad Vector DB\nVectorStoreService]
        S4[Step 4\nAnalyse Transcripts\nQualitativeAnalysisTool]
        S5[Step 5\nCombine\nLLM Synthesis Chain]
        S6[Step 6\nForecast\nStructured Output → ForecastReport]
        S1 --> S2 --> S3 --> S4 --> S5 --> S6
    end

    subgraph RAG["RAG Pipeline"]
        PDFs[Quarterly Report PDFs] --> DocLoader[FinancialDocumentLoader\npdfplumber + OCR fallback]
        Transcripts[Earnings Call Transcripts\n.txt / .pdf] --> TLoader[TranscriptLoader]
        TLoader --> Splitter[TextSplitter\nRecursiveCharacterTextSplitter]
        Splitter --> Embeddings[EmbeddingService\ntext-embedding-3-small]
        Embeddings --> FAISS[(FAISS\nVector Index)]
    end

    subgraph LLM["OpenAI"]
        GPT4o[gpt-4o\ntemperature=0]
        Embed[text-embedding-3-small]
    end

    S1 --> DocLoader
    S3 --> FAISS
    S2 --> GPT4o
    S4 --> GPT4o
    S5 --> GPT4o
    S6 --> GPT4o
    Embeddings --> Embed

    Service -->|ForecastResponse JSON| Router
    Router -->|SuccessResponse envelope| Client
```

---

## 3. Folder Structure

```
tcs-forcost/
│
├── app/
│   ├── main.py                        # FastAPI app factory + lifespan (DB init)
│   ├── __init__.py
│   │
│   ├── agent/
│   │   ├── financial_agent.py         # FinancialForecastAgent — 6-step pipeline
│   │   └── prompts.py                 # All LLM prompt templates (centralised)
│   │
│   ├── tools/
│   │   ├── financial_extractor_tool.py  # LangChain tool: extracts financial metrics
│   │   └── qualitative_analysis_tool.py # LangChain tool: analyses transcripts via RAG
│   │
│   ├── rag/
│   │   ├── document_loader.py         # PDF loader — pdfplumber + OCR fallback
│   │   ├── transcript_loader.py       # Transcript loader — .txt and .pdf
│   │   ├── text_splitter.py           # Recursive character text splitter
│   │   ├── embeddings.py              # OpenAI embedding service wrapper
│   │   ├── vector_store.py            # FAISS index build / persist / load
│   │   └── retriever.py               # High-level retrieval facade (top-k, MMR)
│   │
│   ├── schemas/
│   │   ├── financial_metrics.py       # FinancialMetrics — structured output schema
│   │   ├── qualitative_analysis.py    # QualitativeAnalysis — 10 dimensions
│   │   ├── forecast_report.py         # ForecastReport — agent internal schema
│   │   ├── forecast_response.py       # ForecastResponse — public API schema
│   │   ├── forecast.py                # ForecastRequest / ForecastResult
│   │   ├── common.py                  # SuccessResponse / ErrorResponse envelopes
│   │   ├── health.py                  # HealthResponse
│   │   └── __init__.py
│   │
│   ├── services/
│   │   └── forecast_service.py        # Orchestrates agent → DB → response mapping
│   │
│   ├── db/
│   │   ├── database.py                # Async SQLAlchemy engine + session factory
│   │   ├── models.py                  # ForecastLog ORM model
│   │   └── __init__.py
│   │
│   ├── api/
│   │   ├── middleware.py              # Request logging, X-Request-ID, exception handlers
│   │   ├── dependencies.py            # FastAPI Depends() — settings, DB session, auth
│   │   └── v1/
│   │       ├── forecast.py            # POST /api/v1/forecast
│   │       ├── health.py              # GET /api/v1/health
│   │       └── __init__.py
│   │
│   └── utils/
│       ├── config.py                  # Pydantic Settings — all env vars
│       ├── logger.py                  # JSON / text structured logging
│       └── exceptions.py              # Typed exception hierarchy
│
├── tests/
│   └── unit/
│       ├── test_document_loader.py
│       ├── test_financial_extractor_tool.py
│       ├── test_transcript_loader.py
│       └── test_rag_pipeline.py
│
├── documents/                         # Drop PDF reports here (gitignored)
│   ├── reports/
│   └── transcripts/
│
├── data/
│   └── faiss_index/                   # Persisted FAISS index (gitignored)
│
├── requirements.txt
├── .env.example
└── README.md
```


---

## 4. AI Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| LLM | `gemini-2.0-flash` (temperature=0) | Metric extraction, qualitative analysis, synthesis + forecast generation |
| Embeddings | `FakeEmbeddings` (1536-d, dev mode) / Google Embeddings | Encoding transcript chunks for semantic search |
| Agent Framework | LangChain 0.3 | Tool abstraction, prompt templates, structured output chains |
| Vector Store | FAISS (faiss-cpu) | In-process semantic retrieval of transcript passages |
| Structured Output | `with_structured_output()` via Gemini function calling | Type-safe LLM → Pydantic model conversion |
| Document Parsing | pdfplumber + pytesseract | PDF text extraction with OCR fallback for scanned pages |
| API Framework | FastAPI 0.115 + Pydantic v2 | REST endpoint, request validation, response serialisation |
| Database | MySQL + SQLAlchemy 2 async | Persistent audit log of every request and response |
| Async Driver | aiomysql | Non-blocking MySQL queries inside the async event loop |

Every LLM call uses **temperature=0** to maximise determinism. Structured output via Gemini function calling ensures the LLM response is validated through Pydantic before it ever reaches application code.

---

## 5. LangChain Design

### Why a deterministic pipeline, not a ReAct agent?

Financial forecasting requires reproducibility, auditability, and trust. A ReAct agent that autonomously decides which tools to call introduces non-determinism — the same inputs can produce different execution paths and different outputs on different runs. That is acceptable for open-ended assistants; it is unacceptable for a financial analysis system.

This project uses a **fixed 6-step pipeline** instead:

```
Step 1 → Step 2 → Step 3 → Step 4 → Step 5 → Step 6
```

Every step is a private method on `FinancialForecastAgent`. The `run()` method executes them in order via `_execute_step()`, which handles logging, error capture, and optional skip-on-error behaviour. This design means:

- The same inputs always produce the same execution path
- Every intermediate artifact is captured in `PipelineResult` for debugging
- Individual steps can be unit-tested in isolation with mocked collaborators
- Failed steps are logged with the exact error — no hidden LLM reasoning to trace

### Component relationships

```
FinancialForecastAgent
    │
    ├── FinancialDocumentLoader    (step 1 — PDF extraction)
    ├── FinancialDataExtractorTool (step 2 — LangChain BaseTool)
    │       └── _ExtractionChain  (ChatPromptTemplate | ChatOpenAI.with_structured_output)
    ├── VectorStoreService         (step 3 — FAISS load)
    ├── QualitativeAnalysisTool   (step 4 — LangChain BaseTool)
    │       ├── RetrieverService  (top-k FAISS query)
    │       └── _AnalysisChain    (ChatPromptTemplate | ChatOpenAI.with_structured_output)
    ├── LLM Synthesis Chain        (step 5 — plain ChatPromptTemplate | ChatOpenAI)
    └── Forecast Chain             (step 6 — ChatPromptTemplate | ChatOpenAI.with_structured_output → ForecastReport)
```

### Dependency injection

Every collaborator is constructor-injectable. The agent accepts optional `llm`, `document_loader`, `embedding_service`, `extractor_tool`, and `qualitative_tool` arguments. Tests pass mocks. Production uses the defaults built from `app.utils.config`. This makes the entire pipeline testable without hitting any external API.

---

## 6. FinancialDataExtractorTool

**File:** `app/tools/financial_extractor_tool.py`

### What it does

Extracts 9 structured financial metrics from raw quarterly report text using an LLM with structured output. The tool is a `LangChain BaseTool` subclass, making it composable with any LangChain chain or agent.

### Metrics extracted

| Field | What it captures |
|-------|-----------------|
| `revenue` | Total revenue / net revenue / turnover |
| `net_profit` | Net income / profit after tax (PAT) |
| `operating_margin` | Operating margin % |
| `ebit_margin` | EBIT margin % |
| `eps` | Earnings per share (basic or diluted) |
| `free_cash_flow` | FCF = operating cash flow − capex |
| `total_employees` | Total headcount at period end |
| `attrition` | LTM attrition rate % |
| `constant_currency_growth` | Revenue growth in constant-currency terms |

### Internal architecture

```
FinancialDataExtractorTool (BaseTool)
    │
    └── _ExtractionChain
            ├── ChatPromptTemplate  (system: strict extraction rules + metric table)
            │                       (human:  {report_text} wrapped in delimiters)
            └── ChatOpenAI.with_structured_output(FinancialMetrics,
                    method="json_schema", strict=True)
```

### Anti-hallucination guarantees

1. The system prompt explicitly prohibits estimation, interpolation, or inference — only values **explicitly stated** in the text may be extracted
2. Any metric not present in the source text must be returned as `null`
3. Every extracted value requires a `notes` field containing a ≤30-word verbatim excerpt from the source text as evidence
4. `strict=True` in `with_structured_output` enforces the Pydantic schema at the API level
5. Input is silently truncated to 80,000 characters (≈20k tokens) if the report is unusually large

### Coverage reporting

`FinancialMetrics` exposes two convenience properties:

```python
metrics.extraction_coverage  # float 0.0–1.0 — fraction of metrics present
metrics.missing_metrics       # list[str] — names of metrics set to null
metrics.present_metrics       # dict[str, MetricValue] — only populated metrics
```

---

## 7. QualitativeAnalysisTool

**File:** `app/tools/qualitative_analysis_tool.py`

### What it does

Retrieves semantically relevant passages from the FAISS transcript vector store and uses the LLM to produce structured qualitative insights across 10 dimensions. All answers are grounded in the retrieved context — the LLM is explicitly prohibited from using outside knowledge.

### Dimensions analysed

| Dimension | What it captures |
|-----------|-----------------|
| `management_sentiment` | CEO/CFO tone — optimistic, cautious, confident, defensive |
| `revenue_commentary` | Revenue growth drivers, headwinds, segment mix |
| `margin_commentary` | Operating/EBIT margin levers, salary cycle, utilisation |
| `hiring_trends` | Headcount, attrition, fresher/lateral hiring plans |
| `ai_initiatives` | AI, GenAI, automation, technology investment |
| `client_spending` | Client budget behaviour, discretionary spend, deal ramps |
| `geographical_trends` | Region-specific growth or demand commentary |
| `demand_outlook` | Pipeline strength, deal wins, TCV, forward guidance |
| `risks` | Explicitly stated headwinds, macro risks, execution concerns |
| `opportunities` | Explicitly stated growth opportunities and tailwinds |

### Internal architecture

```
QualitativeAnalysisTool (BaseTool)
    │
    ├── RetrieverService.retrieve(question, k=5)
    │       └── FAISS similarity_search → top-5 RetrievedChunk objects
    │
    └── _AnalysisChain
            ├── _build_context()  formats chunks as [Source: file | Rank: n]\n{text}
            ├── ChatPromptTemplate  (system: 10-dimension rules + null contract)
            │                       (human:  {question} + {context})
            └── ChatOpenAI.with_structured_output(QualitativeAnalysis,
                    method="json_schema", strict=True)
```

### Anti-hallucination guarantees

1. Retrieved chunks are injected verbatim into the prompt — the LLM is told to use **only** the context block
2. Any dimension not discussed in the retrieved context must have `summary=null`, `evidence=[]`, `confidence=null`
3. The `evidence` field requires verbatim quotes (≤40 words) from the context, not paraphrases
4. Source filenames from the retrieved chunks are injected so the LLM can populate `sources` accurately
5. Coverage reporting mirrors the extractor tool

```python
analysis.coverage           # float 0.0–1.0 — fraction of dimensions present
analysis.missing_dimensions # list[str] — dimensions with null summary
analysis.present_dimensions # dict[str, QualitativeInsight] — populated dims
```


---

## 8. Agent Workflow

The `FinancialForecastAgent.run()` method executes 6 steps in strict sequence. Each step is wrapped by `_execute_step()` which handles logging, timing, and error capture.

```
┌─────────────────────────────────────────────────────────────────────┐
│                     FinancialForecastAgent.run()                    │
└─────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│  Step 1         │  FinancialDocumentLoader.load(path)
│  Load PDFs      │  → pdfplumber per page, pytesseract OCR fallback
│                 │  → result.report_texts: list[str]
└────────┬────────┘
         ▼
┌─────────────────┐
│  Step 2         │  FinancialDataExtractorTool._run(combined_text)
│  Extract        │  → ChatPromptTemplate | ChatOpenAI.with_structured_output
│  Metrics        │  → result.metrics: FinancialMetrics
└────────┬────────┘
         ▼
┌─────────────────┐
│  Step 3         │  VectorStoreService.load(faiss_index_path)
│  Load Vector DB │  → RetrieverService built over loaded FAISS index
│                 │  → QualitativeAnalysisTool constructed with retriever
└────────┬────────┘
         ▼
┌─────────────────┐
│  Step 4         │  QualitativeAnalysisTool._run(qualitative_query)
│  Analyse        │  → FAISS top-5 retrieval → LLM structured output
│  Transcripts    │  → result.qualitative: QualitativeAnalysis
└────────┬────────┘
         ▼
┌─────────────────┐
│  Step 5         │  ChatPromptTemplate(COMBINE_SYSTEM, COMBINE_HUMAN)
│  Combine        │  → LLM plain text synthesis of metrics + qualitative
│                 │  → result.synthesis: str (200–350 words)
└────────┬────────┘
         ▼
┌─────────────────┐
│  Step 6         │  ChatPromptTemplate(FORECAST_SYSTEM, FORECAST_HUMAN)
│  Generate       │  → ChatOpenAI.with_structured_output(ForecastReport)
│  Forecast       │  → result.forecast: ForecastReport
└─────────────────┘
         │
         ▼
   PipelineResult
   ├── report_texts      (step 1)
   ├── metrics           (step 2)
   ├── qualitative       (step 4)
   ├── synthesis         (step 5)
   ├── forecast          (step 6)
   ├── steps_completed   list[str]
   └── errors            dict[step_name → message]
```

### Error handling

Each step runs inside `_execute_step()`. When `skip_on_step_error=False` (default), any exception aborts the pipeline and is re-raised as `DocumentProcessingError`. When `skip_on_step_error=True`, failures are captured in `PipelineResult.errors` and execution continues with whatever partial data is available.

---

## 9. Prompt Engineering Strategy

All prompts live in `app/agent/prompts.py`. This centralisation means they can be reviewed, versioned, and A/B-tested independently from agent logic.

### Design principles applied

**1. Role specification**
Every system prompt opens with a precise role (`"You are a specialist financial analyst assistant"`). This anchors the model's persona before any instructions are given.

**2. Explicit null contract**
Both tool prompts contain a hard prohibition: *"If a metric/dimension is not present in the provided text, set its value to null. Do NOT estimate, infer, or interpolate."* This contract is the primary defence against hallucination.

**3. Grounded context injection**
The qualitative analysis prompt injects retrieved transcript chunks verbatim inside a labelled `--- CONTEXT BLOCK ---` delimiter. The LLM is told to use *only* the context block — never its parametric memory.

**4. Evidence requirement**
Extracted metrics must include a `notes` field with a ≤30-word verbatim quote. Qualitative insights must include an `evidence` list of ≤40-word verbatim quotes. This makes every output traceable to a specific line in the source document.

**5. Structured output enforcement**
All four LLM calls use `with_structured_output(method="json_schema", strict=True)`. The LLM never returns free-form text — it returns a JSON object that is validated against a Pydantic model before reaching application code. This eliminates all parsing logic and JSON extraction heuristics.

**6. Temperature = 0 everywhere**
Determinism is enforced at the API call level, not just as a guideline. The same input always produces the same output.

**7. Separate synthesis and forecast prompts**
Step 5 (synthesis) and Step 6 (forecast) are intentionally separate. The synthesis step produces a dense narrative that cross-references quantitative and qualitative evidence. The forecast step receives this narrative as input and only needs to format it into a structured schema. Separating them avoids overloading a single prompt with both reasoning and formatting responsibilities.

### Prompt summary

| Step | Template | Output type |
|------|----------|-------------|
| 2 — Extract | `_SYSTEM_PROMPT` + `_HUMAN_PROMPT` in extractor tool | `FinancialMetrics` (Pydantic) |
| 4 — Analyse | `_SYSTEM_PROMPT` + `_HUMAN_PROMPT` in qualitative tool | `QualitativeAnalysis` (Pydantic) |
| 5 — Combine | `COMBINE_SYSTEM_PROMPT` + `COMBINE_HUMAN_PROMPT` | Plain text synthesis |
| 6 — Forecast | `FORECAST_SYSTEM_PROMPT` + `FORECAST_HUMAN_PROMPT` | `ForecastReport` (Pydantic) |

---

## 10. RAG Pipeline

The RAG pipeline is responsible for transforming raw transcript files into a queryable FAISS vector index that the `QualitativeAnalysisTool` can retrieve from at inference time.

### Pipeline stages

```
Transcript files (.txt / .pdf)
        │
        ▼
TranscriptLoader
  ├── TxtFileReader     — reads plain .txt files directly
  └── PdfFileReader     — delegates to FinancialDocumentLoader (pdfplumber + OCR)
        │
        ▼
WhitespaceNormalizer    — strips excess whitespace, normalises line breaks
        │
        ▼
RecursiveCharacterTextSplitter
  chunk_size    = 1000 characters
  chunk_overlap = 200 characters
  separators    = ["\n\n", "\n", ". ", " "]
        │
        ▼
EmbeddingService        — wraps OpenAI text-embedding-3-small
  batch encoding, retry on rate limit
        │
        ▼
VectorStoreService      — FAISS index
  build()   → creates index from DocumentChunk list
  persist() → writes index.faiss + index.pkl to data/faiss_index/
  load()    → restores index from disk at inference time
        │
        ▼
RetrieverService        — high-level retrieval facade
  retrieve(question, k=5)       → top-k similarity search
  retrieve_mmr(question, k=5)   → Maximal Marginal Relevance (diversity)
  as_langchain_retriever()      → LangChain VectorStoreRetriever
```

### Document loader (PDF reports)

`FinancialDocumentLoader` uses the **Strategy pattern** with two strategies:

- **PDFPlumberStrategy** — primary path; fast and accurate on digital PDFs. Extracts text and tables per page using `pdfplumber` with configured table settings.
- **OCRStrategy** — fallback path; handles scanned / image-only pages using `pytesseract` + `Pillow`. Triggered when a page yields fewer than 20 characters of text via pdfplumber.

The loader reports `ocr_page_count` so callers know how many pages required OCR.

### Why FAISS over a hosted vector DB?

FAISS runs in-process with no additional infrastructure. For a single-company quarterly analysis use case — typically a few hundred transcript chunks — in-process FAISS provides sub-millisecond retrieval with zero network overhead. The index is persisted to disk and loaded once at startup.


---

## 11. MySQL Logging

Every forecast request — successful or failed — is persisted to the `forecast_logs` table via `ForecastService`. This gives complete auditability without any manual instrumentation.

### Table schema

| Column | Type | Description |
|--------|------|-------------|
| `id` | `INT AUTO_INCREMENT` | Surrogate primary key |
| `request_id` | `VARCHAR(64)` | Correlation ID from `X-Request-ID` header |
| `company` | `VARCHAR(255)` | Company name from the forecast response |
| `analysis_period` | `VARCHAR(64)` | Period analysed, e.g. `Q3 FY2024` |
| `report_paths` | `TEXT` | JSON array of PDF paths passed to the agent |
| `vector_store_path` | `VARCHAR(512)` | FAISS index path used |
| `request_payload` | `TEXT` | Full JSON of the incoming `ForecastRequest` |
| `response_payload` | `TEXT` | Full JSON of the `ForecastResponse` returned |
| `execution_ms` | `FLOAT` | Wall-clock time of the agent pipeline in milliseconds |
| `steps_completed` | `INT` | Number of pipeline steps that succeeded (0–6) |
| `confidence_score` | `FLOAT` | `confidence_score` from `ForecastResponse` (0–100) |
| `status` | `VARCHAR(16)` | `success` \| `partial` \| `failed` |
| `error_detail` | `TEXT` | Error message on failure; `NULL` on success |
| `created_at` | `DATETIME(TZ)` | UTC timestamp when the request was received |
| `updated_at` | `DATETIME(TZ)` | UTC timestamp of the last status update |

### Indexed columns

- `request_id` — fast lookup by correlation ID
- `company` — filter all forecasts for a given company
- `status` — filter success / failed runs
- `created_at` — date-range queries and cleanup jobs
- `(company, analysis_period)` — composite index for period-specific lookups

### Persistence strategy

`ForecastService` inserts the `ForecastLog` row with `status='failed'` **before** running the agent (pessimistic default). On success, it updates `status`, `execution_ms`, `confidence_score`, `company`, `analysis_period`, and `response_payload` in the same session. On failure, it records `error_detail`. The session is committed by the FastAPI dependency at the end of the request, ensuring atomicity.

### Tables are created automatically

`app/main.py` calls `Base.metadata.create_all()` during the lifespan startup hook. No manual migration step is required for development. In production, use Alembic migrations instead.

---

## 12. Installation

### Prerequisites

| Requirement | Minimum version |
|-------------|----------------|
| Python | 3.11 |
| MySQL | 8.0 |
| Tesseract OCR | 5.x (for scanned PDF fallback) |
| Google Gemini API key | Get from https://aistudio.google.com/app/apikey |

### Step-by-step

```bash
# 1. Clone the repository
git clone https://github.com/vis-110/TCS-Financial-Forecasting-Agent-.git
cd TCS-Financial-Forecasting-Agent-

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install all dependencies (pinned versions)
pip install -r requirements.txt

# 4. Copy the environment template and fill in your values
cp .env.example .env
# Edit .env — set GOOGLE_API_KEY and DATABASE_URL at minimum

# 5. Create the MySQL database
mysql -u root -p -e "CREATE DATABASE tcs_forcost CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"

# 6. Place your documents
#    Quarterly report PDFs  →  documents/reports/
#    Earnings call transcripts (.txt / .pdf)  →  documents/transcripts/

# 7. Build the FAISS transcript index (one-time setup)
python -c "
from app.rag.transcript_loader import TranscriptLoader
from app.rag.text_splitter import TextSplitter
from app.rag.embeddings import EmbeddingService
from app.rag.vector_store import VectorStoreService

docs = TranscriptLoader().load_folder('documents/transcripts')
chunks = TextSplitter().split(docs)
emb = EmbeddingService()
store = VectorStoreService(embedding_service=emb)
store.build(chunks)
store.persist('data/faiss_index')
print(f'Index built: {store.vector_count} vectors')
"
```

### Installing Tesseract (Windows)

Download the installer from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add the install directory to your `PATH`. The OCR fallback is only triggered for scanned / image-only PDF pages — digital PDFs work without Tesseract.


---

## 13. Configuration

All configuration is driven by `app/utils/config.py` using `pydantic-settings`. Values are read from environment variables and the `.env` file. The settings singleton is cached with `@lru_cache` so the `.env` file is parsed exactly once at startup.

```python
# Access settings anywhere in the codebase
from app.utils.config import get_settings
settings = get_settings()
print(settings.OPENAI_MODEL)       # gpt-4o
print(settings.FAISS_INDEX_PATH)   # data/faiss_index
print(settings.is_production)      # False
```

Key settings groups:

| Group | Variables |
|-------|-----------|
| Application | `APP_NAME`, `APP_VERSION`, `ENVIRONMENT`, `DEBUG` |
| Server | `HOST`, `PORT` |
| Database | `DATABASE_URL` |
| OpenAI | `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_EMBEDDING_MODEL`, `OPENAI_TEMPERATURE` |
| Vector store | `FAISS_INDEX_PATH` |
| Documents | `DOCUMENTS_DIR`, `MAX_UPLOAD_SIZE_MB` |
| Logging | `LOG_LEVEL`, `LOG_FORMAT` |

---

## 14. Environment Variables

Copy `.env.example` to `.env` and fill in the required values:

```env
# Application
APP_NAME="TCS ForCost API"
ENVIRONMENT=development          # development | staging | production
DEBUG=false

# Server
HOST=0.0.0.0
PORT=8000

# Database — MySQL
DATABASE_URL=mysql+aiomysql://root:password@localhost:3306/tcs_forcost

# Google Gemini (Required)
GOOGLE_API_KEY=your-gemini-api-key-here   # Get from https://aistudio.google.com/app/apikey
GEMINI_MODEL=gemini-2.0-flash
GEMINI_TEMPERATURE=0.0

# FAISS vector store
FAISS_INDEX_PATH=data/faiss_index

# Embeddings — set true to skip API calls during development
USE_FAKE_EMBEDDINGS=true

# Documents directory
DOCUMENTS_DIR=documents/reports
MAX_UPLOAD_SIZE_MB=20

# Logging
LOG_LEVEL=INFO                   # DEBUG | INFO | WARNING | ERROR | CRITICAL
LOG_FORMAT=text                  # json | text
```

> **Security note:** Never commit the real `.env` file. It is gitignored by default.

---

## 15. Running FastAPI

```bash
# Development — auto-reload on file changes
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production — multiple workers
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

Once running, the following endpoints are available:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/forecast` | `POST` | Run the full forecast pipeline |
| `/api/v1/health` | `GET` | Health check (DB + dependencies) |
| `/docs` | `GET` | Swagger UI (development only) |
| `/redoc` | `GET` | ReDoc documentation (development only) |
| `/` | `GET` | Root — name, version, links |

The Swagger UI at `/docs` provides an interactive interface to test the forecast endpoint directly from the browser.

---

## 16. Testing the API

### Using curl

```bash
curl -X POST http://localhost:8000/api/v1/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "project_id": "TCS-Q3-FY2024",
    "category": "total",
    "start_date": "2024-01-01",
    "end_date": "2024-03-31",
    "granularity": "quarterly",
    "confidence_level": "high",
    "context_query": "What is the revenue and margin outlook for next quarter?"
  }'
```

### Expected response shape

```json
{
  "success": true,
  "message": "Forecast generated successfully.",
  "data": {
    "company": "TCS-Q3-FY2024",
    "analysis_period": "Q3 FY2024",
    "financial_summary": {
      "revenue": 7505.0,
      "revenue_growth_yoy": 4.4,
      "operating_margin": 24.5,
      "headcount": 601546,
      "attrition_rate": 13.0,
      "period": "Q3 FY2024"
    },
    "management_outlook": {
      "overall_sentiment": "positive",
      "revenue_commentary": "Management guided for 4–6% CC growth in Q4.",
      "demand_commentary": "Pipeline strong; large deal momentum continues."
    },
    "forecast": {
      "period": "Q4 FY2024",
      "revenue_trend": {
        "direction": "upward",
        "narrative": "CC growth of 4.4% and strong TCV signal continued momentum.",
        "key_drivers": ["CC growth 4.4%", "TCV $9.8B", "AI deal ramp-up"]
      },
      "margin_outlook": {
        "direction": "stable",
        "narrative": "Margins expected to hold; automation gains offset salary cycle.",
        "key_drivers": ["Operating margin 24.5%", "Automation benefits"]
      },
      "hiring_outlook": { "direction": "upward", "narrative": "...", "key_drivers": [] },
      "demand_outlook": { "direction": "upward", "narrative": "...", "key_drivers": [] }
    },
    "risks": [
      {
        "title": "Macro uncertainty in Europe",
        "description": "Management flagged continued softness in European client spending.",
        "source": "Q3 FY2024 earnings call transcript"
      }
    ],
    "opportunities": [
      {
        "title": "GenAI revenue acceleration",
        "description": "Annualised GenAI revenues crossed $1.5B with strong client adoption.",
        "source": "Q3 FY2024 earnings call transcript"
      }
    ],
    "confidence_score": 90.0,
    "sources": [
      {
        "name": "TCS_Q3_FY2024_Annual_Report.pdf",
        "document_type": "quarterly_report",
        "period": "Q3 FY2024"
      }
    ]
  }
}
```

### Running unit tests

```bash
# Run all unit tests
pytest tests/ -v

# Run a specific test module
pytest tests/unit/test_financial_extractor_tool.py -v

# Run with coverage report
pytest tests/ --cov=app --cov-report=term-missing
```


---

## 17. Future Improvements

| Area | Improvement |
|------|-------------|
| **Multi-company support** | Parameterise the agent with a `company` field so the same system can forecast for multiple companies from a shared document store |
| **Document upload endpoint** | Add `POST /api/v1/documents` to accept PDF uploads and trigger index rebuild automatically |
| **Streaming responses** | Use `StreamingResponse` + SSE to push step-by-step pipeline progress to the client in real time |
| **Alembic migrations** | Replace `create_all()` with versioned Alembic migrations for safe production schema evolution |
| **Async agent steps** | Migrate LangChain chains to `ainvoke` so the pipeline runs natively async without a thread-pool executor |
| **Caching** | Cache `PipelineResult` by document hash so repeated requests on the same documents skip the LLM calls |
| **Re-ranking** | Add a cross-encoder re-ranker after FAISS retrieval to improve transcript passage quality before the qualitative LLM call |
| **Multi-quarter trend analysis** | Load multiple quarters' reports and feed the time series into the synthesis step for trend-aware forecasting |
| **Confidence calibration** | Replace the hard-coded `HIGH/MEDIUM/LOW → 90/65/35` mapping with a calibrated scoring model trained on historical forecasts |
| **Webhook / async job** | Convert the endpoint to an async job pattern (return `job_id`, poll `/jobs/{id}`) so the client does not time out on long-running pipelines |

---

## 18. Known Limitations

**Hallucination risk on sparse transcripts**
If the FAISS index contains very few chunks (e.g. a single short transcript), the qualitative tool will return many `null` dimensions. The forecast will reflect this through a lower confidence score, but it will still be generated. Always verify the index vector count before production use.

**No multi-quarter context in a single run**
The agent processes documents from a single period per request. Cross-quarter trends (e.g. "revenue has grown for 6 consecutive quarters") cannot be observed in a single pipeline run. This is a structural limitation of the current pipeline design.

**Thread-pool blocking**
The agent runs in a `run_in_executor` thread-pool. Under high concurrency (many simultaneous requests), all available threads can become occupied by long-running LLM calls. The executor pool size should be tuned relative to expected concurrency.

**FAISS is not distributed**
The FAISS index lives in-process on a single server. Horizontal scaling requires either sharing the index file (read-only replicas) or migrating to a hosted vector database such as Pinecone or Qdrant.

**OCR quality**
The OCR fallback (pytesseract) works well on clean scans but degrades on poor-quality images, rotated pages, or complex layouts. Extracted text quality directly affects metric extraction accuracy.

**OpenAI JSON schema mode**
`with_structured_output(method="json_schema", strict=True)` is only supported on OpenAI models that implement the structured output API. Switching to a different LLM provider requires updating the structured output calls or adding a custom output parser.

**No authentication in development mode**
The `verify_api_key` dependency is skipped when `ENVIRONMENT=development`. This is intentional for local development but must be replaced with real credential validation before any public deployment.

---

## 19. Evaluation Strategy

A production financial forecasting system must be evaluated at two levels: **extraction accuracy** (does the pipeline read the documents correctly?) and **forecast quality** (are the predictions well-grounded and useful?).

### Extraction accuracy

| Metric | Method |
|--------|--------|
| Metric extraction coverage | Run the extractor on a held-out quarterly report where ground-truth values are known. Measure `extraction_coverage` and compare each extracted value against the actual figure. |
| Null precision | Verify that metrics the extractor returns as `null` are genuinely absent from the source text (no false negatives from hallucination suppression). |
| Notes traceability | For each extracted metric, confirm the `notes` verbatim quote appears in the source document. |
| Qualitative dimension coverage | Run the qualitative tool on a transcript with known discussion topics. Verify that all discussed dimensions are populated and undiscussed ones are `null`. |

### Forecast quality

| Metric | Method |
|--------|--------|
| Directional accuracy | Compare forecast `direction` (upward / stable / downward) against the actual next-quarter result. Target ≥ 70% directional accuracy over a rolling 8-quarter backtest. |
| Confidence calibration | Group forecasts by `overall_confidence`. Verify that `HIGH` forecasts are directionally correct significantly more often than `LOW` forecasts. |
| Evidence grounding | Manually review `key_drivers` for each dimension. Every item must be traceable to a specific line in the source documents. Flag any items that appear to come from the LLM's parametric memory. |
| Hallucination rate | Count the fraction of `key_drivers` and `risks` / `opportunities` items that cannot be traced back to the source material. Target < 2% ungrounded items. |

### Regression testing

Unit tests in `tests/unit/` mock all LLM and FAISS calls. This ensures that pipeline logic, schema validation, and mapping code can be verified in CI without any API cost or latency. When prompts are updated, run the full unit test suite before deploying.

### A/B prompt testing

Because all prompts live in `app/agent/prompts.py`, alternative prompt variants can be tested by injecting different prompt strings into the agent constructor without modifying application logic. Compare extraction coverage and hallucination rate between variants on the same held-out document set.

---

*Built with LangChain 0.3, FastAPI 0.115, OpenAI gpt-4o, FAISS, SQLAlchemy 2 async, and Pydantic v2.*
