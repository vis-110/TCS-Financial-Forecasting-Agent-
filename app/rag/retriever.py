"""
Retriever service for the RAG pipeline.

Responsibility
--------------
Provide a clean, high-level retrieval interface over ``VectorStoreService``.
Route queries to the correct search mode and return typed ``RetrievedChunk``
objects that downstream agents and chains can consume directly.

Architecture
------------

    RetrievedChunk     value object — one retrieved result with text,
                       metadata, similarity score, and rank
    RetrieverService   facade over VectorStoreService
        • retrieve()        top-k similarity search (default k=5)
        • retrieve_mmr()    MMR search for diverse results
        • retrieve_filtered() similarity search with metadata filter
        • as_langchain_retriever()  LangChain retriever for chain integration

Usage
-----
    from app.rag.retriever     import RetrieverService
    from app.rag.vector_store  import VectorStoreService

    store = VectorStoreService()
    store.load("data/faiss_index")

    retriever = RetrieverService(vector_store=store)
    results   = retriever.retrieve("What was the operating margin in Q3?")

    for r in results:
        print(f"[{r.rank}] score={r.score:.4f}  {r.text[:80]}")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.rag.vector_store import VectorStoreService
from app.utils.exceptions import DocumentProcessingError
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Default number of chunks to return — aligned with requirements.
DEFAULT_TOP_K: int = 5


# ---------------------------------------------------------------------------
# Value object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievedChunk:
    """Immutable result of a single retrieval hit.

    Attributes:
        text:       The chunk text content.
        source:     Source document identifier (filename / path).
        score:      Similarity score returned by FAISS.
                    For L2 distance: lower = more similar.
                    For cosine similarity (normalised index): higher = more similar.
        rank:       1-based position in the ranked result list.
        metadata:   Full metadata dict from the vector store document.
        chunk_index: Original chunk index within the source document
                    (from metadata, ``-1`` if not present).
    """

    text: str
    source: str
    score: float
    rank: int
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_index: int = -1

    @property
    def is_relevant(self) -> bool:
        """Heuristic: True when this chunk has a non-trivially low L2 score.

        FAISS L2 distance of 0 = identical vector.  Chunks with distance
        above 2.0 are typically noise for OpenAI embeddings (768-dim space
        normalised to unit sphere).  Override this threshold if needed.
        """
        return self.score < 2.0


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class RetrieverService:
    """High-level retrieval facade over VectorStoreService.

    Args:
        vector_store: A built/loaded :class:`VectorStoreService` instance.
        default_k:    Default number of results per query (default 5).

    Example::

        retriever = RetrieverService(vector_store=store, default_k=5)

        # Simple similarity search
        chunks = retriever.retrieve("What was free cash flow in Q3?")

        # MMR search for diverse results
        chunks = retriever.retrieve_mmr("revenue growth")

        # Filtered search — only chunks from a specific document
        chunks = retriever.retrieve_filtered(
            "operating margin",
            filter={"source": "Q3_FY2024.pdf"},
        )
    """

    def __init__(
        self,
        vector_store: VectorStoreService,
        default_k: int = DEFAULT_TOP_K,
    ) -> None:
        if not isinstance(vector_store, VectorStoreService):
            raise TypeError(
                "vector_store must be an instance of VectorStoreService."
            )
        self._store = vector_store
        self._default_k = default_k

    # ------------------------------------------------------------------
    # Public retrieval methods
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k most similar chunks for a query.

        Args:
            query:  Natural-language question or keyword string.
            k:      Number of results.  Defaults to ``default_k`` (5).
            filter: Optional metadata filter
                    (e.g. ``{"source": "Q3_2024.pdf"}``).

        Returns:
            List of :class:`RetrievedChunk` objects, ranked by ascending
            L2 distance (most relevant first).

        Raises:
            DocumentProcessingError: If the vector store is not loaded or
                                     the query is empty.
        """
        query = self._validate_query(query)
        top_k = k or self._default_k

        logger.info(
            "RetrieverService.retrieve: query='%s' k=%d filter=%s",
            query[:80],
            top_k,
            filter,
        )

        raw_results = self._store.similarity_search(query, k=top_k, filter=filter)
        chunks = self._to_retrieved_chunks(raw_results, scored=True)

        logger.info(
            "RetrieverService.retrieve: returned %d chunks.", len(chunks)
        )
        return chunks

    def retrieve_mmr(
        self,
        query: str,
        k: int | None = None,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve diverse chunks using Maximal Marginal Relevance.

        Reduces redundancy when multiple chunks from the same document
        contain near-identical content (e.g. the same metric mentioned
        multiple times in a report).

        Args:
            query:       Query text.
            k:           Number of results.  Defaults to ``default_k`` (5).
            fetch_k:     Candidate pool size before MMR re-ranking.
            lambda_mult: Relevance/diversity trade-off (0=diverse, 1=relevant).
            filter:      Optional metadata filter.

        Returns:
            List of :class:`RetrievedChunk` objects (no score for MMR).
        """
        query = self._validate_query(query)
        top_k = k or self._default_k

        logger.info(
            "RetrieverService.retrieve_mmr: query='%s' k=%d lambda=%.2f",
            query[:80],
            top_k,
            lambda_mult,
        )

        raw_results = self._store.mmr_search(
            query=query,
            k=top_k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter=filter,
        )

        # MMR returns Documents without scores — use 0.0 as placeholder.
        chunks = self._to_retrieved_chunks(
            [(doc, 0.0) for doc in raw_results], scored=False
        )

        logger.info(
            "RetrieverService.retrieve_mmr: returned %d chunks.", len(chunks)
        )
        return chunks

    def retrieve_filtered(
        self,
        query: str,
        filter: dict[str, Any],
        k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Similarity search restricted to chunks matching a metadata filter.

        This is a convenience alias for ``retrieve(query, k=k, filter=filter)``
        that makes the filtering intent explicit in the call site.

        Args:
            query:  Query text.
            filter: Metadata filter (e.g. ``{"source": "Q3_2024.pdf"}``).
            k:      Number of results.

        Returns:
            List of :class:`RetrievedChunk` objects.
        """
        return self.retrieve(query=query, k=k, filter=filter)

    def as_langchain_retriever(
        self,
        k: int | None = None,
        search_type: str = "similarity",
        filter: dict[str, Any] | None = None,
    ) -> Any:
        """Return a LangChain ``VectorStoreRetriever`` for chain integration.

        This is the entry point when plugging the retriever into a
        LangChain ``RetrievalQA`` chain or a LangChain agent tool.

        Args:
            k:           Number of documents to retrieve.
            search_type: ``"similarity"`` (default) or ``"mmr"``.
            filter:      Optional metadata filter.

        Returns:
            A LangChain ``VectorStoreRetriever`` instance.
        """
        return self._store.as_retriever(
            k=k or self._default_k,
            search_type=search_type,
            filter=filter,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def default_k(self) -> int:
        """Default number of results returned per query."""
        return self._default_k

    @property
    def vector_store(self) -> VectorStoreService:
        """The underlying VectorStoreService instance."""
        return self._store

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_query(query: str) -> str:
        """Strip and validate the query string."""
        cleaned = query.strip()
        if not cleaned:
            raise DocumentProcessingError(
                "Retrieval query must not be empty.",
            )
        return cleaned

    @staticmethod
    def _to_retrieved_chunks(
        raw: list[tuple[Any, float]],
        *,
        scored: bool,
    ) -> list[RetrievedChunk]:
        """Convert LangChain (Document, score) pairs to RetrievedChunk objects.

        Args:
            raw:    List of ``(Document, score)`` tuples from FAISS.
            scored: When ``False``, the score column is a placeholder (MMR).

        Returns:
            List of :class:`RetrievedChunk` with 1-based rank.
        """
        chunks: list[RetrievedChunk] = []

        for rank, (doc, score) in enumerate(raw, start=1):
            page_content: str = getattr(doc, "page_content", "") or ""
            metadata: dict = getattr(doc, "metadata", {}) or {}

            chunks.append(
                RetrievedChunk(
                    text=page_content,
                    source=metadata.get("source", "unknown"),
                    score=float(score) if scored else 0.0,
                    rank=rank,
                    metadata=metadata,
                    chunk_index=int(metadata.get("chunk_index", -1)),
                )
            )

        return chunks
