"""
Embedding service for the RAG pipeline.

Responsibility
--------------
Convert text strings into dense vector representations using OpenAI's
embedding API (``text-embedding-3-small`` by default).

Architecture
------------

    EmbeddingService       thin injectable wrapper around OpenAIEmbeddings
                           — exposes embed_texts() and embed_query()

The service accepts any LangChain ``Embeddings``-compatible object so
tests can inject a ``FakeEmbeddings`` or any other provider without
touching environment variables.

Usage
-----
    from app.rag.embeddings import EmbeddingService

    svc    = EmbeddingService()
    vecs   = svc.embed_texts(["Revenue grew 4%", "Margin at 24.5%"])
    query  = svc.embed_query("What was the operating margin?")
"""

from __future__ import annotations

from typing import Any

from app.utils.config import get_settings
from app.utils.exceptions import ServiceUnavailableError
from app.utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Thin wrapper around a LangChain Embeddings provider.

    By default uses ``ChatOpenAI``'s embedding counterpart
    (``OpenAIEmbeddings``), but any LangChain-compatible embeddings object
    can be injected — making this service trivial to test without hitting
    the OpenAI API.

    Args:
        embeddings: A LangChain ``Embeddings`` instance.  If ``None``,
                    ``OpenAIEmbeddings`` is created from ``app.utils.config``.

    Raises:
        ServiceUnavailableError: At construction time if ``OPENAI_API_KEY``
                                 is missing and no embeddings object is injected.
    """

    def __init__(self, embeddings: Any = None) -> None:
        self._embeddings = embeddings or self._default_embeddings()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of text strings.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            List of float vectors, one per input string.
            Order is preserved.

        Raises:
            DocumentProcessingError: On API or encoding failure.
            ServiceUnavailableError: On OpenAI connectivity failure.
        """
        if not texts:
            return []

        logger.debug("EmbeddingService: embedding %d text(s).", len(texts))

        try:
            vectors = self._embeddings.embed_documents(texts)
        except Exception as exc:
            self._raise_on_api_error(exc, context="embed_texts")

        logger.debug("EmbeddingService: embedded %d text(s) successfully.", len(texts))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string.

        Uses the provider's dedicated query embedding endpoint when available
        (OpenAI uses the same model but a different API path for queries).

        Args:
            query: The search query text.

        Returns:
            A single float vector.

        Raises:
            ServiceUnavailableError: On OpenAI connectivity failure.
        """
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")

        logger.debug("EmbeddingService: embedding query (%d chars).", len(query))

        try:
            vector = self._embeddings.embed_query(query)
        except Exception as exc:
            self._raise_on_api_error(exc, context="embed_query")

        return vector

    @property
    def underlying(self) -> Any:
        """Return the raw LangChain Embeddings object.

        Used by ``VectorStoreService`` to pass to FAISS directly —
        FAISS's ``from_texts`` accepts a LangChain embeddings instance.
        """
        return self._embeddings

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _default_embeddings() -> Any:
        """Build the default embeddings instance.

        When ``USE_FAKE_EMBEDDINGS=true`` in the environment (e.g. for
        development / demo mode), returns a ``FakeEmbeddings`` instance so
        the FAISS index can be loaded without spending OpenAI quota.
        The fake embeddings use a fixed 1536-dimensional zero vector and are
        compatible with any pre-built FAISS index.
        """
        settings = get_settings()

        if settings.USE_FAKE_EMBEDDINGS:
            logger.info(
                "EmbeddingService: USE_FAKE_EMBEDDINGS=true — "
                "using FakeEmbeddings (no OpenAI API calls for retrieval)."
            )
            try:
                from langchain_community.embeddings.fake import FakeEmbeddings
            except ImportError:
                # Older LangChain path
                from langchain.embeddings.fake import FakeEmbeddings  # type: ignore[no-redef]
            return FakeEmbeddings(size=1536)

        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as exc:
            raise ImportError(
                "langchain-openai is required. "
                "Install with: pip install langchain-openai"
            ) from exc

        if not settings.OPENAI_API_KEY:
            raise ServiceUnavailableError(
                "OpenAI API",
                details={"reason": "OPENAI_API_KEY is not configured."},
            )

        return OpenAIEmbeddings(
            model=settings.OPENAI_EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
        )

    @staticmethod
    def _raise_on_api_error(exc: Exception, context: str) -> None:
        """Re-raise ``exc`` as the appropriate domain exception."""
        from app.utils.exceptions import DocumentProcessingError

        exc_str = str(exc).lower()
        if any(kw in exc_str for kw in ("rate limit", "timeout", "connection", "api", "auth")):
            raise ServiceUnavailableError(
                "OpenAI Embeddings API",
                details={"context": context, "reason": str(exc)},
            ) from exc
        raise DocumentProcessingError(
            f"Embedding failed during {context}.",
            details={"context": context, "reason": str(exc)},
        ) from exc
