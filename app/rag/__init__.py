"""
RAG (Retrieval-Augmented Generation) pipeline package.

Full pipeline flow
------------------

    1. Load           FinancialDocumentLoader / TranscriptLoader
                          ↓  LoadedDocument / TranscriptDocument
    2. Split          TextSplitterService  (chunk_size=1000, overlap=150)
                          ↓  List[DocumentChunk]
    3. Embed & Index  VectorStoreService   (OpenAI embeddings → FAISS)
                          ↓  persisted FAISS index
    4. Retrieve       RetrieverService     (top-5 similarity / MMR)
                          ↓  List[RetrievedChunk]
    5. Generate       LangChain agent / LLM chain

Modules
-------
document_loader    — PDF ingestion with pdfplumber + pytesseract OCR fallback.
transcript_loader  — Multi-format transcript loader (.txt, .pdf) with
                     whitespace normalisation and folder discovery.
text_splitter      — DocumentChunk value object + TextSplitterService
                     (RecursiveCharacterTextSplitter, size=1000, overlap=150).
embeddings         — EmbeddingService wrapping OpenAIEmbeddings, injectable.
vector_store       — VectorStoreService: build, add, persist, load FAISS index.
retriever          — RetrieverService: top-5 similarity / MMR retrieval.
"""

from app.rag.document_loader import (
    ExtractionStrategy,
    FinancialDocumentLoader,
    LoadedDocument,
    OCRStrategy,
    PDFPlumberStrategy,
    TextCleaner,
)
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import DEFAULT_TOP_K, RetrievedChunk, RetrieverService
from app.rag.text_splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentChunk,
    SplitterConfig,
    TextSplitterService,
)
from app.rag.transcript_loader import (
    FileReaderStrategy,
    LoadSummary,
    PdfFileReader,
    TranscriptDocument,
    TranscriptLoader,
    TxtFileReader,
    WhitespaceNormalizer,
)
from app.rag.vector_store import VectorStoreService

__all__ = [
    # document_loader
    "ExtractionStrategy",
    "FinancialDocumentLoader",
    "LoadedDocument",
    "OCRStrategy",
    "PDFPlumberStrategy",
    "TextCleaner",
    # transcript_loader
    "FileReaderStrategy",
    "LoadSummary",
    "PdfFileReader",
    "TranscriptDocument",
    "TranscriptLoader",
    "TxtFileReader",
    "WhitespaceNormalizer",
    # text_splitter
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DocumentChunk",
    "SplitterConfig",
    "TextSplitterService",
    # embeddings
    "EmbeddingService",
    # vector_store
    "VectorStoreService",
    # retriever
    "DEFAULT_TOP_K",
    "RetrievedChunk",
    "RetrieverService",
]
