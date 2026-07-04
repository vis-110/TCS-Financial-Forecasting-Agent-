"""
Text splitter for the RAG pipeline.

Responsibility
--------------
Convert a long document text (from ``LoadedDocument`` or ``TranscriptDocument``)
into a list of overlapping ``DocumentChunk`` objects that fit inside an
embedding model's context window.

Architecture
------------

    DocumentChunk          frozen value object — one chunk of text + metadata
    SplitterConfig         validated configuration (chunk_size, overlap, …)
    TextSplitterService    thin wrapper around LangChain's
                           RecursiveCharacterTextSplitter

The service is stateless: every call to ``split_text`` or ``split_documents``
creates a fresh list of chunks.  No shared mutable state.

Usage
-----
    from app.rag.text_splitter import TextSplitterService, SplitterConfig

    service = TextSplitterService()
    chunks  = service.split_text(
        text      = loaded_doc.text,
        source    = "Q3_2024.pdf",
        metadata  = {"quarter": "Q3", "fiscal_year": "2024"},
    )

    for chunk in chunks:
        print(chunk.index, chunk.char_count, chunk.text[:80])
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.utils.exceptions import DocumentProcessingError
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Defaults — aligned with requirements
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE: int = 1000
DEFAULT_CHUNK_OVERLAP: int = 150

# Separator hierarchy used by RecursiveCharacterTextSplitter.
# Ordered from coarsest to finest so the splitter preserves semantic units
# (paragraphs → sentences → words) before splitting on bare whitespace.
DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""]


# ---------------------------------------------------------------------------
# Value object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DocumentChunk:
    """Immutable representation of a single text chunk ready for embedding.

    Attributes:
        text:        The chunk text content.
        source:      Filename or identifier of the originating document.
        chunk_index: Zero-based position of this chunk within its source document.
        chunk_id:    Deterministic SHA-256 hex digest of ``source + chunk_index + text``.
                     Stable across runs — safe for deduplication.
        char_count:  Number of characters in ``text``.
        metadata:    Arbitrary key/value pairs forwarded from the source document
                     (e.g. quarter, fiscal year, document type).  The ``source``
                     and ``chunk_index`` keys are always present here as well.
    """

    text: str
    source: str
    chunk_index: int
    chunk_id: str
    char_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def word_count(self) -> int:
        return len(self.text.split())


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class SplitterConfig(BaseModel):
    """Validated configuration for TextSplitterService.

    All defaults align with the project requirements
    (chunk_size=1000, overlap=150).
    """

    chunk_size: int = Field(
        default=DEFAULT_CHUNK_SIZE,
        ge=50,
        le=8000,
        description="Maximum number of characters per chunk.",
    )
    chunk_overlap: int = Field(
        default=DEFAULT_CHUNK_OVERLAP,
        ge=0,
        description="Number of characters shared between consecutive chunks.",
    )
    separators: list[str] = Field(
        default_factory=lambda: DEFAULT_SEPARATORS.copy(),
        description="Ordered list of separator strings for recursive splitting.",
    )
    strip_whitespace: bool = Field(
        default=True,
        description="Strip leading/trailing whitespace from each chunk.",
    )

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_must_be_less_than_size(cls, overlap: int, info) -> int:
        chunk_size = info.data.get("chunk_size", DEFAULT_CHUNK_SIZE)
        if overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({overlap}) must be less than "
                f"chunk_size ({chunk_size})."
            )
        return overlap


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class TextSplitterService:
    """Splits document text into overlapping chunks for downstream embedding.

    The service wraps LangChain's ``RecursiveCharacterTextSplitter`` and
    adds:
    * Per-chunk ``DocumentChunk`` value objects with stable ``chunk_id``.
    * Automatic propagation of source metadata into every chunk.
    * Batch processing of multiple documents.

    Args:
        config: Optional ``SplitterConfig``.  Defaults to
                ``SplitterConfig()`` which uses the project-standard
                chunk_size=1000, overlap=150.

    Example::

        service = TextSplitterService()
        chunks  = service.split_text(text, source="Q3_2024.pdf")
        # chunks is List[DocumentChunk], ready for EmbeddingService
    """

    def __init__(self, config: SplitterConfig | None = None) -> None:
        self._config = config or SplitterConfig()
        self._splitter = self._build_splitter()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def split_text(
        self,
        text: str,
        source: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """Split a single text string into overlapping DocumentChunks.

        Args:
            text:     The full document text to split.
            source:   Human-readable identifier (filename / document name).
            metadata: Optional key/value pairs attached to every chunk.

        Returns:
            Ordered list of :class:`DocumentChunk` objects.

        Raises:
            DocumentProcessingError: If the text is empty or splitting fails.
        """
        if not text or not text.strip():
            raise DocumentProcessingError(
                "Cannot split empty text.",
                details={"source": source},
            )

        try:
            raw_chunks: list[str] = self._splitter.split_text(text)
        except Exception as exc:
            raise DocumentProcessingError(
                f"Text splitting failed for source '{source}'.",
                details={"source": source, "reason": str(exc)},
            ) from exc

        chunks = [
            self._make_chunk(raw_text, source, idx, metadata or {})
            for idx, raw_text in enumerate(raw_chunks)
            if raw_text.strip()  # discard whitespace-only fragments
        ]

        logger.info(
            "TextSplitterService: '%s' → %d chunks "
            "(size=%d, overlap=%d)",
            source,
            len(chunks),
            self._config.chunk_size,
            self._config.chunk_overlap,
        )

        return chunks

    def split_documents(
        self,
        documents: list[tuple[str, str, dict[str, Any]]],
    ) -> list[DocumentChunk]:
        """Split multiple documents in one call.

        Args:
            documents: A list of ``(text, source, metadata)`` tuples.

        Returns:
            Flat list of :class:`DocumentChunk` objects from all documents,
            in the same order as the input list.

        Raises:
            DocumentProcessingError: If any individual split fails.
        """
        all_chunks: list[DocumentChunk] = []
        for text, source, metadata in documents:
            chunks = self.split_text(text, source, metadata)
            all_chunks.extend(chunks)
        return all_chunks

    @property
    def config(self) -> SplitterConfig:
        """Return the active splitter configuration (read-only)."""
        return self._config

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_splitter(self):
        """Instantiate the LangChain RecursiveCharacterTextSplitter."""
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError:
            try:
                from langchain.text_splitter import RecursiveCharacterTextSplitter
            except ImportError as exc:
                raise ImportError(
                    "RecursiveCharacterTextSplitter not found. "
                    "Install langchain-text-splitters: "
                    "pip install langchain-text-splitters"
                ) from exc

        return RecursiveCharacterTextSplitter(
            chunk_size=self._config.chunk_size,
            chunk_overlap=self._config.chunk_overlap,
            separators=self._config.separators,
            strip_whitespace=self._config.strip_whitespace,
            length_function=len,
            is_separator_regex=False,
        )

    @staticmethod
    def _make_chunk(
        text: str,
        source: str,
        index: int,
        base_metadata: dict[str, Any],
    ) -> DocumentChunk:
        """Construct a single DocumentChunk with a stable chunk_id."""
        fingerprint = f"{source}::{index}::{text}"
        chunk_id = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()

        metadata = {
            **base_metadata,
            "source": source,
            "chunk_index": index,
        }

        return DocumentChunk(
            text=text,
            source=source,
            chunk_index=index,
            chunk_id=chunk_id,
            char_count=len(text),
            metadata=metadata,
        )
