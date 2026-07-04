"""
FAISS vector store service for the RAG pipeline.

Responsibility
--------------
Build, persist, reload, and query a FAISS index from ``DocumentChunk`` objects.

Architecture
------------

    VectorStoreService     manages the lifecycle of a single FAISS index:
        • build()      — create index from a list of DocumentChunks
        • add()        — incrementally add chunks to an existing index
        • persist()    — save the index to disk (local folder)
        • load()       — restore the index from disk
        • as_retriever()  — return a LangChain VectorStoreRetriever for
                            integration with chains and agents

The service owns one FAISS index at a time.  To manage multiple indexes
(e.g. one per document collection), instantiate one service per index.

Persistence layout
------------------
FAISS writes two files to ``index_path``:

    <index_path>/index.faiss   — raw FAISS binary index
    <index_path>/index.pkl     — Python pickle of the docstore + mapping

Both files are required to load the index.

Usage
-----
    from app.rag.vector_store import VectorStoreService
    from app.rag.embeddings   import EmbeddingService

    emb_svc   = EmbeddingService()
    store_svc = VectorStoreService(embedding_service=emb_svc)

    # Build index from chunks
    store_svc.build(chunks)
    store_svc.persist("data/faiss_index")

    # Later: reload and query
    store_svc.load("data/faiss_index")
    results = store_svc.similarity_search("operating margin", k=5)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.rag.embeddings import EmbeddingService
from app.rag.text_splitter import DocumentChunk
from app.utils.config import get_settings
from app.utils.exceptions import DocumentProcessingError, ServiceUnavailableError
from app.utils.logger import get_logger

logger = get_logger(__name__)

# FAISS index filenames written by LangChain.
_INDEX_FAISS_FILE = "index.faiss"
_INDEX_PKL_FILE = "index.pkl"


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class VectorStoreService:
    """Manages the FAISS vector index lifecycle for the RAG pipeline.

    Args:
        embedding_service: An :class:`EmbeddingService` instance.  If
                           ``None``, a default instance is created from
                           application settings.
        index_path:        Default persistence path.  Falls back to
                           ``settings.FAISS_INDEX_PATH`` when ``None``.
                           Can be overridden per call to ``persist``/``load``.

    Attributes:
        is_loaded:   ``True`` once the index has been built or loaded.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        index_path: str | Path | None = None,
    ) -> None:
        self._embedding_service = embedding_service or EmbeddingService()
        self._index_path = Path(
            index_path or get_settings().FAISS_INDEX_PATH
        )
        self._store: Any = None  # langchain_community.vectorstores.FAISS

    # ------------------------------------------------------------------
    # Index lifecycle
    # ------------------------------------------------------------------

    def build(self, chunks: list[DocumentChunk]) -> None:
        """Create a new FAISS index from a list of DocumentChunks.

        Replaces any previously held index.  Call ``persist()`` afterward
        to save the index to disk.

        Args:
            chunks: Non-empty list of :class:`DocumentChunk` objects to index.

        Raises:
            DocumentProcessingError: If ``chunks`` is empty or indexing fails.
            ServiceUnavailableError: If the embedding API is unreachable.
        """
        if not chunks:
            raise DocumentProcessingError(
                "Cannot build FAISS index from an empty chunk list.",
            )

        FAISS = self._import_faiss()

        texts = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]

        logger.info(
            "VectorStoreService: building FAISS index from %d chunks.", len(chunks)
        )

        try:
            self._store = FAISS.from_texts(
                texts=texts,
                embedding=self._embedding_service.underlying,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise DocumentProcessingError(
                "Failed to build FAISS index.",
                details={"chunk_count": len(chunks), "reason": str(exc)},
            ) from exc

        logger.info(
            "VectorStoreService: index built — %d vectors.", self._store.index.ntotal
        )

    def add(self, chunks: list[DocumentChunk]) -> None:
        """Add DocumentChunks to an existing index.

        The index must have been built or loaded before calling this method.

        Args:
            chunks: Chunks to add.

        Raises:
            DocumentProcessingError: If the index has not been initialised.
        """
        self._require_loaded()

        if not chunks:
            logger.warning("VectorStoreService.add() called with empty chunk list.")
            return

        texts = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]

        logger.info("VectorStoreService: adding %d chunks to index.", len(chunks))

        try:
            self._store.add_texts(texts=texts, metadatas=metadatas)
        except Exception as exc:
            raise DocumentProcessingError(
                "Failed to add chunks to FAISS index.",
                details={"chunk_count": len(chunks), "reason": str(exc)},
            ) from exc

        logger.info(
            "VectorStoreService: index now has %d vectors.", self._store.index.ntotal
        )

    def persist(self, path: str | Path | None = None) -> Path:
        """Save the FAISS index to disk.

        Args:
            path: Directory path to save into.  Defaults to
                  ``self._index_path``.  Created automatically if absent.

        Returns:
            The resolved directory path where the index was saved.

        Raises:
            DocumentProcessingError: If the index has not been built/loaded,
                                     or if writing fails.
        """
        self._require_loaded()
        save_path = Path(path or self._index_path).resolve()
        save_path.mkdir(parents=True, exist_ok=True)

        logger.info("VectorStoreService: persisting index to '%s'.", save_path)

        try:
            self._store.save_local(str(save_path))
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to persist FAISS index to '{save_path}'.",
                details={"path": str(save_path), "reason": str(exc)},
            ) from exc

        logger.info("VectorStoreService: index persisted successfully.")
        return save_path

    def load(self, path: str | Path | None = None) -> None:
        """Load a persisted FAISS index from disk.

        Args:
            path: Directory path to load from.  Defaults to
                  ``self._index_path``.

        Raises:
            DocumentProcessingError: If the path or index files are missing,
                                     or if loading fails.
        """
        FAISS = self._import_faiss()
        load_path = Path(path or self._index_path).resolve()

        self._validate_index_path(load_path)

        logger.info("VectorStoreService: loading index from '%s'.", load_path)

        try:
            self._store = FAISS.load_local(
                folder_path=str(load_path),
                embeddings=self._embedding_service.underlying,
                allow_dangerous_deserialization=True,  # required by LangChain ≥ 0.2
            )
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to load FAISS index from '{load_path}'.",
                details={"path": str(load_path), "reason": str(exc)},
            ) from exc

        logger.info(
            "VectorStoreService: loaded index with %d vectors.", self._store.index.ntotal
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter: dict[str, Any] | None = None,
    ) -> list[tuple[Any, float]]:
        """Search the index by cosine similarity and return the top-k results.

        Args:
            query:  Query text string.
            k:      Number of results to return.
            filter: Optional metadata filter dict
                    (e.g. ``{"source": "Q3_2024.pdf"}``).

        Returns:
            List of ``(LangChain Document, score)`` tuples, ordered by
            descending similarity score.  Score is L2 distance from FAISS —
            lower is more similar.

        Raises:
            DocumentProcessingError: If the index has not been loaded.
        """
        self._require_loaded()

        logger.debug(
            "VectorStoreService.similarity_search: query='%s', k=%d", query[:60], k
        )

        try:
            results = self._store.similarity_search_with_score(
                query=query, k=k, filter=filter
            )
        except Exception as exc:
            raise DocumentProcessingError(
                "FAISS similarity search failed.",
                details={"query": query[:100], "reason": str(exc)},
            ) from exc

        logger.debug(
            "VectorStoreService.similarity_search: returned %d results.", len(results)
        )
        return results

    def mmr_search(
        self,
        query: str,
        k: int = 5,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: dict[str, Any] | None = None,
    ) -> list[Any]:
        """Maximal Marginal Relevance search — balances relevance and diversity.

        MMR is preferred over pure similarity search when the retrieved
        chunks might contain redundant content (e.g. the same revenue figure
        mentioned on multiple pages).

        Args:
            query:       Query text string.
            k:           Number of results to return.
            fetch_k:     Candidate pool size before MMR re-ranking (≥ k).
            lambda_mult: Trade-off factor.  1.0 = pure similarity,
                         0.0 = maximum diversity.
            filter:      Optional metadata filter dict.

        Returns:
            List of LangChain ``Document`` objects.

        Raises:
            DocumentProcessingError: If the index has not been loaded.
        """
        self._require_loaded()

        logger.debug(
            "VectorStoreService.mmr_search: query='%s', k=%d, lambda=%.2f",
            query[:60],
            k,
            lambda_mult,
        )

        try:
            results = self._store.max_marginal_relevance_search(
                query=query,
                k=k,
                fetch_k=max(fetch_k, k * 2),
                lambda_mult=lambda_mult,
                filter=filter,
            )
        except Exception as exc:
            raise DocumentProcessingError(
                "FAISS MMR search failed.",
                details={"query": query[:100], "reason": str(exc)},
            ) from exc

        return results

    def as_retriever(
        self,
        k: int = 5,
        search_type: str = "similarity",
        filter: dict[str, Any] | None = None,
    ) -> Any:
        """Return a LangChain VectorStoreRetriever for use in chains.

        Args:
            k:           Number of documents to retrieve.
            search_type: ``"similarity"`` or ``"mmr"``.
            filter:      Optional metadata filter.

        Returns:
            A LangChain ``VectorStoreRetriever`` instance.

        Raises:
            DocumentProcessingError: If the index is not loaded.
        """
        self._require_loaded()

        search_kwargs: dict[str, Any] = {"k": k}
        if filter:
            search_kwargs["filter"] = filter

        return self._store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        """True when the index has been built or loaded."""
        return self._store is not None

    @property
    def vector_count(self) -> int:
        """Number of vectors currently in the index.  0 if not loaded."""
        if not self.is_loaded:
            return 0
        try:
            return self._store.index.ntotal
        except AttributeError:
            return 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _require_loaded(self) -> None:
        if not self.is_loaded:
            raise DocumentProcessingError(
                "FAISS index is not loaded. "
                "Call build() or load() before performing operations.",
            )

    @staticmethod
    def _import_faiss() -> Any:
        """Import the LangChain FAISS wrapper, raising a clear error if absent."""
        try:
            from langchain_community.vectorstores import FAISS
            return FAISS
        except ImportError as exc:
            raise ImportError(
                "langchain-community and faiss-cpu are required. "
                "Install with: pip install langchain-community faiss-cpu"
            ) from exc

    @staticmethod
    def _validate_index_path(path: Path) -> None:
        """Confirm that both FAISS index files exist at the given path."""
        if not path.exists():
            raise DocumentProcessingError(
                f"FAISS index directory not found: {path}",
                details={"path": str(path)},
            )
        for fname in (_INDEX_FAISS_FILE, _INDEX_PKL_FILE):
            if not (path / fname).exists():
                raise DocumentProcessingError(
                    f"FAISS index file missing: {path / fname}",
                    details={"path": str(path), "missing_file": fname},
                )
