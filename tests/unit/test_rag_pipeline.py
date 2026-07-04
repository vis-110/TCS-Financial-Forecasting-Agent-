"""
Unit tests for the complete RAG pipeline.

Covers:
  - TextSplitterService + DocumentChunk + SplitterConfig
  - EmbeddingService
  - VectorStoreService (build, add, persist, load, search)
  - RetrieverService (retrieve, retrieve_mmr, retrieve_filtered)

All OpenAI and FAISS calls are fully mocked.
No API key or FAISS install required to run.

Run with:
    pytest tests/unit/test_rag_pipeline.py -v
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch, call
from typing import Any

import pytest

from app.rag.text_splitter import (
    DocumentChunk,
    SplitterConfig,
    TextSplitterService,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
)
from app.rag.embeddings import EmbeddingService
from app.rag.vector_store import VectorStoreService
from app.rag.retriever import RetrievedChunk, RetrieverService, DEFAULT_TOP_K
from app.utils.exceptions import DocumentProcessingError, ServiceUnavailableError


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

SAMPLE_TEXT = (
    "TCS reported revenue of $6,128 million in Q3 FY2024.\n\n"
    "Operating margin for the quarter was 24.5%.\n\n"
    "Net income stood at $1,026 million with an EPS of INR 28.46.\n\n"
    "Free cash flow conversion was 117% of net income.\n\n"
    "Total headcount was 614,795 as of December 31, 2023.\n\n"
    "LTM attrition in IT services declined to 12.5%.\n\n"
    "Constant currency revenue growth was 4.4% year-on-year.\n\n"
    "The company declared an interim dividend of INR 27 per share.\n\n"
    "Deal wins totalled $8.1 billion TCV for the quarter.\n\n"
    "BFSI vertical grew 3.2% in constant currency terms.\n\n"
)

SAMPLE_SOURCE = "Q3_FY2024.pdf"


def _make_chunk(
    text: str = "Revenue grew 4.4%",
    source: str = SAMPLE_SOURCE,
    index: int = 0,
) -> DocumentChunk:
    fingerprint = f"{source}::{index}::{text}"
    chunk_id = hashlib.sha256(fingerprint.encode()).hexdigest()
    return DocumentChunk(
        text=text,
        source=source,
        chunk_index=index,
        chunk_id=chunk_id,
        char_count=len(text),
        metadata={"source": source, "chunk_index": index},
    )


def _make_lc_document(text: str = "Revenue grew 4.4%", source: str = SAMPLE_SOURCE) -> MagicMock:
    """Simulate a LangChain Document object returned by FAISS."""
    doc = MagicMock()
    doc.page_content = text
    doc.metadata = {"source": source, "chunk_index": 0}
    return doc


def _make_fake_embeddings() -> MagicMock:
    """Return a mock LangChain Embeddings object."""
    emb = MagicMock()
    emb.embed_documents.return_value = [[0.1, 0.2, 0.3]] * 10
    emb.embed_query.return_value = [0.1, 0.2, 0.3]
    return emb


def _make_fake_faiss_store(n_vectors: int = 5) -> MagicMock:
    """Return a mock FAISS vector store."""
    store = MagicMock()
    store.index.ntotal = n_vectors
    results = [(_make_lc_document(f"chunk {i}"), float(i) * 0.1) for i in range(n_vectors)]
    store.similarity_search_with_score.return_value = results
    store.max_marginal_relevance_search.return_value = [r[0] for r in results]
    store.add_texts.return_value = None
    store.save_local.return_value = None
    return store


# ---------------------------------------------------------------------------
# SplitterConfig
# ---------------------------------------------------------------------------

class TestSplitterConfig:
    def test_defaults_match_requirements(self):
        cfg = SplitterConfig()
        assert cfg.chunk_size == 1000
        assert cfg.chunk_overlap == 150

    def test_custom_values_accepted(self):
        cfg = SplitterConfig(chunk_size=500, chunk_overlap=50)
        assert cfg.chunk_size == 500
        assert cfg.chunk_overlap == 50

    def test_overlap_must_be_less_than_size(self):
        with pytest.raises(Exception):
            SplitterConfig(chunk_size=100, chunk_overlap=100)

    def test_overlap_equal_to_size_raises(self):
        with pytest.raises(Exception):
            SplitterConfig(chunk_size=200, chunk_overlap=200)

    def test_chunk_size_minimum_enforced(self):
        with pytest.raises(Exception):
            SplitterConfig(chunk_size=10)

    def test_separators_default_non_empty(self):
        cfg = SplitterConfig()
        assert len(cfg.separators) > 0

    def test_custom_separators_accepted(self):
        cfg = SplitterConfig(separators=["\n\n", "\n", " "])
        assert cfg.separators == ["\n\n", "\n", " "]


# ---------------------------------------------------------------------------
# DocumentChunk
# ---------------------------------------------------------------------------

class TestDocumentChunk:
    def test_is_frozen(self):
        chunk = _make_chunk()
        with pytest.raises((AttributeError, TypeError)):
            chunk.text = "mutated"  # type: ignore[misc]

    def test_chunk_id_is_deterministic(self):
        a = _make_chunk("hello", "doc.pdf", 0)
        b = _make_chunk("hello", "doc.pdf", 0)
        assert a.chunk_id == b.chunk_id

    def test_chunk_id_differs_for_different_text(self):
        a = _make_chunk("hello", "doc.pdf", 0)
        b = _make_chunk("world", "doc.pdf", 0)
        assert a.chunk_id != b.chunk_id

    def test_chunk_id_differs_for_different_index(self):
        a = _make_chunk("hello", "doc.pdf", 0)
        b = _make_chunk("hello", "doc.pdf", 1)
        assert a.chunk_id != b.chunk_id

    def test_is_empty_false_for_content(self):
        assert _make_chunk("Revenue grew").is_empty is False

    def test_is_empty_true_for_whitespace(self):
        chunk = _make_chunk("   ")
        assert chunk.is_empty is True

    def test_word_count(self):
        chunk = _make_chunk("Revenue grew four percent")
        assert chunk.word_count == 4

    def test_char_count_matches(self):
        text = "hello world"
        chunk = _make_chunk(text)
        assert chunk.char_count == len(text)

    def test_metadata_contains_source_and_index(self):
        chunk = _make_chunk()
        assert chunk.metadata["source"] == SAMPLE_SOURCE
        assert "chunk_index" in chunk.metadata


# ---------------------------------------------------------------------------
# TextSplitterService
# ---------------------------------------------------------------------------

class TestTextSplitterService:
    def _make_service(self) -> TextSplitterService:
        """Return a service with a mocked LangChain splitter."""
        svc = TextSplitterService.__new__(TextSplitterService)
        svc._config = SplitterConfig()
        mock_splitter = MagicMock()
        mock_splitter.split_text.return_value = [
            SAMPLE_TEXT[i : i + 200] for i in range(0, len(SAMPLE_TEXT), 200)
        ]
        svc._splitter = mock_splitter
        return svc

    def test_split_text_returns_list_of_document_chunks(self):
        svc = self._make_service()
        chunks = svc.split_text(SAMPLE_TEXT, SAMPLE_SOURCE)
        assert all(isinstance(c, DocumentChunk) for c in chunks)

    def test_split_text_chunks_have_correct_source(self):
        svc = self._make_service()
        chunks = svc.split_text(SAMPLE_TEXT, SAMPLE_SOURCE)
        assert all(c.source == SAMPLE_SOURCE for c in chunks)

    def test_split_text_chunks_have_sequential_indices(self):
        svc = self._make_service()
        chunks = svc.split_text(SAMPLE_TEXT, SAMPLE_SOURCE)
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_split_text_raises_on_empty_input(self):
        svc = self._make_service()
        with pytest.raises(DocumentProcessingError, match="empty"):
            svc.split_text("", SAMPLE_SOURCE)

    def test_split_text_raises_on_whitespace_only(self):
        svc = self._make_service()
        with pytest.raises(DocumentProcessingError):
            svc.split_text("   \n  ", SAMPLE_SOURCE)

    def test_split_text_metadata_propagated_to_chunks(self):
        svc = self._make_service()
        meta = {"quarter": "Q3", "year": "2024"}
        chunks = svc.split_text(SAMPLE_TEXT, SAMPLE_SOURCE, metadata=meta)
        assert all(c.metadata.get("quarter") == "Q3" for c in chunks)

    def test_split_text_chunk_ids_are_unique(self):
        svc = self._make_service()
        chunks = svc.split_text(SAMPLE_TEXT, SAMPLE_SOURCE)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_split_documents_aggregates_all_chunks(self):
        svc = self._make_service()
        docs = [
            (SAMPLE_TEXT, "doc1.pdf", {}),
            (SAMPLE_TEXT, "doc2.pdf", {}),
        ]
        chunks = svc.split_documents(docs)
        sources = {c.source for c in chunks}
        assert "doc1.pdf" in sources
        assert "doc2.pdf" in sources

    def test_config_property_returns_splitter_config(self):
        svc = self._make_service()
        assert isinstance(svc.config, SplitterConfig)

    def test_splitter_error_raises_document_processing_error(self):
        svc = self._make_service()
        svc._splitter.split_text.side_effect = RuntimeError("splitter crashed")
        with pytest.raises(DocumentProcessingError):
            svc.split_text(SAMPLE_TEXT, SAMPLE_SOURCE)



# ---------------------------------------------------------------------------
# EmbeddingService
# ---------------------------------------------------------------------------

class TestEmbeddingService:
    def _make_service(self) -> EmbeddingService:
        return EmbeddingService(embeddings=_make_fake_embeddings())

    def test_embed_texts_returns_list_of_vectors(self):
        svc = self._make_service()
        result = svc.embed_texts(["Revenue", "Margin"])
        assert isinstance(result, list)
        assert all(isinstance(v, list) for v in result)

    def test_embed_texts_returns_one_vector_per_input(self):
        svc = self._make_service()
        texts = ["a", "b", "c"]
        svc._embeddings.embed_documents.return_value = [[0.1]] * 3
        result = svc.embed_texts(texts)
        assert len(result) == 3

    def test_embed_texts_empty_list_returns_empty(self):
        svc = self._make_service()
        result = svc.embed_texts([])
        assert result == []

    def test_embed_query_returns_single_vector(self):
        svc = self._make_service()
        result = svc.embed_query("What was revenue?")
        assert isinstance(result, list)
        assert len(result) == 3  # fake embeddings return [0.1, 0.2, 0.3]

    def test_embed_query_empty_raises(self):
        svc = self._make_service()
        with pytest.raises(ValueError):
            svc.embed_query("")

    def test_embed_query_whitespace_only_raises(self):
        svc = self._make_service()
        with pytest.raises(ValueError):
            svc.embed_query("   ")

    def test_underlying_property_returns_embeddings_object(self):
        fake = _make_fake_embeddings()
        svc = EmbeddingService(embeddings=fake)
        assert svc.underlying is fake

    def test_embed_texts_rate_limit_raises_service_unavailable(self):
        svc = self._make_service()
        svc._embeddings.embed_documents.side_effect = Exception("rate limit exceeded")
        with pytest.raises(ServiceUnavailableError):
            svc.embed_texts(["text"])

    def test_embed_texts_api_error_raises_service_unavailable(self):
        svc = self._make_service()
        svc._embeddings.embed_documents.side_effect = Exception("api connection error")
        with pytest.raises(ServiceUnavailableError):
            svc.embed_texts(["text"])

    def test_embed_texts_schema_error_raises_document_processing_error(self):
        svc = self._make_service()
        svc._embeddings.embed_documents.side_effect = Exception("unexpected encoding failure")
        with pytest.raises(DocumentProcessingError):
            svc.embed_texts(["text"])

    def test_embed_query_connectivity_error_raises_service_unavailable(self):
        svc = self._make_service()
        svc._embeddings.embed_query.side_effect = Exception("timeout")
        with pytest.raises(ServiceUnavailableError):
            svc.embed_query("What was FCF?")


# ---------------------------------------------------------------------------
# VectorStoreService — build and add
# ---------------------------------------------------------------------------

class TestVectorStoreServiceBuildAndAdd:
    def _make_service(self, fake_store: MagicMock | None = None) -> VectorStoreService:
        fake_emb = _make_fake_embeddings()
        svc = VectorStoreService(
            embedding_service=EmbeddingService(embeddings=fake_emb),
            index_path="/tmp/faiss_test",
        )
        svc._store = fake_store
        return svc

    @patch("app.rag.vector_store.VectorStoreService._import_faiss")
    def test_build_creates_index_from_chunks(self, mock_import):
        fake_store = _make_fake_faiss_store()
        mock_faiss_cls = MagicMock()
        mock_faiss_cls.from_texts.return_value = fake_store
        mock_import.return_value = mock_faiss_cls

        svc = VectorStoreService(
            embedding_service=EmbeddingService(embeddings=_make_fake_embeddings()),
            index_path="/tmp/faiss_test",
        )
        chunks = [_make_chunk(f"text {i}", SAMPLE_SOURCE, i) for i in range(3)]
        svc.build(chunks)

        mock_faiss_cls.from_texts.assert_called_once()
        assert svc.is_loaded is True

    @patch("app.rag.vector_store.VectorStoreService._import_faiss")
    def test_build_passes_texts_and_metadatas(self, mock_import):
        fake_store = _make_fake_faiss_store()
        mock_faiss_cls = MagicMock()
        mock_faiss_cls.from_texts.return_value = fake_store
        mock_import.return_value = mock_faiss_cls

        svc = VectorStoreService(
            embedding_service=EmbeddingService(embeddings=_make_fake_embeddings()),
        )
        chunks = [_make_chunk("revenue text", SAMPLE_SOURCE, 0)]
        svc.build(chunks)

        _, kwargs = mock_faiss_cls.from_texts.call_args
        assert kwargs["texts"] == ["revenue text"]
        assert kwargs["metadatas"][0]["source"] == SAMPLE_SOURCE

    def test_build_raises_on_empty_chunks(self):
        svc = self._make_service()
        svc._store = None
        with pytest.raises(DocumentProcessingError, match="empty"):
            svc.build([])

    def test_add_appends_to_existing_index(self):
        fake_store = _make_fake_faiss_store()
        svc = self._make_service(fake_store)
        chunks = [_make_chunk(f"new chunk {i}", SAMPLE_SOURCE, i) for i in range(2)]
        svc.add(chunks)
        fake_store.add_texts.assert_called_once()

    def test_add_raises_when_index_not_loaded(self):
        svc = self._make_service(fake_store=None)
        with pytest.raises(DocumentProcessingError):
            svc.add([_make_chunk()])

    def test_add_empty_list_is_no_op(self):
        fake_store = _make_fake_faiss_store()
        svc = self._make_service(fake_store)
        svc.add([])
        fake_store.add_texts.assert_not_called()

    def test_is_loaded_false_before_build(self):
        svc = self._make_service(fake_store=None)
        assert svc.is_loaded is False

    def test_is_loaded_true_after_store_set(self):
        svc = self._make_service(_make_fake_faiss_store())
        assert svc.is_loaded is True

    def test_vector_count_returns_ntotal(self):
        fake_store = _make_fake_faiss_store(n_vectors=7)
        svc = self._make_service(fake_store)
        assert svc.vector_count == 7

    def test_vector_count_zero_when_not_loaded(self):
        svc = self._make_service(fake_store=None)
        assert svc.vector_count == 0


# ---------------------------------------------------------------------------
# VectorStoreService — persist and load
# ---------------------------------------------------------------------------

class TestVectorStoreServicePersistLoad:
    def _make_service(self, fake_store: MagicMock | None = None) -> VectorStoreService:
        svc = VectorStoreService(
            embedding_service=EmbeddingService(embeddings=_make_fake_embeddings()),
            index_path="/tmp/faiss_test",
        )
        svc._store = fake_store
        return svc

    def test_persist_calls_save_local(self, tmp_path):
        fake_store = _make_fake_faiss_store()
        svc = self._make_service(fake_store)
        svc.persist(tmp_path)
        fake_store.save_local.assert_called_once_with(str(tmp_path))

    def test_persist_creates_directory(self, tmp_path):
        fake_store = _make_fake_faiss_store()
        svc = self._make_service(fake_store)
        new_dir = tmp_path / "subdir" / "index"
        svc.persist(new_dir)
        assert new_dir.exists()

    def test_persist_raises_when_not_loaded(self, tmp_path):
        svc = self._make_service(fake_store=None)
        with pytest.raises(DocumentProcessingError):
            svc.persist(tmp_path)

    def test_persist_returns_path(self, tmp_path):
        fake_store = _make_fake_faiss_store()
        svc = self._make_service(fake_store)
        returned = svc.persist(tmp_path)
        assert returned == tmp_path.resolve()

    @patch("app.rag.vector_store.VectorStoreService._import_faiss")
    def test_load_calls_load_local(self, mock_import, tmp_path):
        # Create the required index files so validation passes.
        (tmp_path / "index.faiss").write_bytes(b"fake")
        (tmp_path / "index.pkl").write_bytes(b"fake")

        fake_store = _make_fake_faiss_store()
        mock_faiss_cls = MagicMock()
        mock_faiss_cls.load_local.return_value = fake_store
        mock_import.return_value = mock_faiss_cls

        svc = VectorStoreService(
            embedding_service=EmbeddingService(embeddings=_make_fake_embeddings()),
        )
        svc.load(tmp_path)

        mock_faiss_cls.load_local.assert_called_once()
        assert svc.is_loaded is True

    def test_load_raises_when_folder_missing(self, tmp_path):
        svc = self._make_service()
        with pytest.raises(DocumentProcessingError, match="not found"):
            svc.load(tmp_path / "nonexistent")

    def test_load_raises_when_faiss_file_missing(self, tmp_path):
        (tmp_path / "index.pkl").write_bytes(b"fake")
        svc = self._make_service()
        with pytest.raises(DocumentProcessingError, match="missing"):
            svc.load(tmp_path)

    def test_load_raises_when_pkl_file_missing(self, tmp_path):
        (tmp_path / "index.faiss").write_bytes(b"fake")
        svc = self._make_service()
        with pytest.raises(DocumentProcessingError, match="missing"):
            svc.load(tmp_path)



# ---------------------------------------------------------------------------
# VectorStoreService — similarity_search and mmr_search
# ---------------------------------------------------------------------------

class TestVectorStoreServiceSearch:
    def _make_service(self) -> VectorStoreService:
        fake_store = _make_fake_faiss_store(n_vectors=5)
        svc = VectorStoreService(
            embedding_service=EmbeddingService(embeddings=_make_fake_embeddings()),
        )
        svc._store = fake_store
        return svc

    def test_similarity_search_returns_tuples(self):
        svc = self._make_service()
        results = svc.similarity_search("revenue", k=5)
        assert isinstance(results, list)
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)

    def test_similarity_search_default_k_5(self):
        svc = self._make_service()
        svc.similarity_search("operating margin")
        svc._store.similarity_search_with_score.assert_called_once_with(
            query="operating margin", k=5, filter=None
        )

    def test_similarity_search_passes_filter(self):
        svc = self._make_service()
        svc.similarity_search("revenue", k=3, filter={"source": "q3.pdf"})
        svc._store.similarity_search_with_score.assert_called_once_with(
            query="revenue", k=3, filter={"source": "q3.pdf"}
        )

    def test_similarity_search_raises_when_not_loaded(self):
        svc = VectorStoreService(
            embedding_service=EmbeddingService(embeddings=_make_fake_embeddings()),
        )
        with pytest.raises(DocumentProcessingError):
            svc.similarity_search("revenue")

    def test_similarity_search_propagates_faiss_error(self):
        svc = self._make_service()
        svc._store.similarity_search_with_score.side_effect = RuntimeError("FAISS crash")
        with pytest.raises(DocumentProcessingError):
            svc.similarity_search("revenue")

    def test_mmr_search_returns_documents(self):
        svc = self._make_service()
        results = svc.mmr_search("margin", k=5)
        assert isinstance(results, list)

    def test_mmr_search_raises_when_not_loaded(self):
        svc = VectorStoreService(
            embedding_service=EmbeddingService(embeddings=_make_fake_embeddings()),
        )
        with pytest.raises(DocumentProcessingError):
            svc.mmr_search("revenue")

    def test_as_retriever_raises_when_not_loaded(self):
        svc = VectorStoreService(
            embedding_service=EmbeddingService(embeddings=_make_fake_embeddings()),
        )
        with pytest.raises(DocumentProcessingError):
            svc.as_retriever()

    def test_as_retriever_returns_langchain_retriever(self):
        svc = self._make_service()
        svc._store.as_retriever.return_value = MagicMock()
        retriever = svc.as_retriever(k=5)
        svc._store.as_retriever.assert_called_once_with(
            search_type="similarity",
            search_kwargs={"k": 5},
        )


# ---------------------------------------------------------------------------
# RetrievedChunk
# ---------------------------------------------------------------------------

class TestRetrievedChunk:
    def _make(self, score: float = 0.5, rank: int = 1) -> RetrievedChunk:
        return RetrievedChunk(
            text="Revenue grew 4.4%",
            source=SAMPLE_SOURCE,
            score=score,
            rank=rank,
            metadata={"source": SAMPLE_SOURCE, "chunk_index": 0},
            chunk_index=0,
        )

    def test_is_frozen(self):
        chunk = self._make()
        with pytest.raises((AttributeError, TypeError)):
            chunk.text = "mutated"  # type: ignore[misc]

    def test_is_relevant_true_for_low_score(self):
        assert self._make(score=0.3).is_relevant is True

    def test_is_relevant_false_for_high_score(self):
        assert self._make(score=2.5).is_relevant is False

    def test_is_relevant_boundary_at_2(self):
        assert self._make(score=1.99).is_relevant is True
        assert self._make(score=2.0).is_relevant is False

    def test_rank_is_preserved(self):
        assert self._make(rank=3).rank == 3

    def test_chunk_index_default_minus_one(self):
        chunk = RetrievedChunk(
            text="text", source="src", score=0.1, rank=1
        )
        assert chunk.chunk_index == -1


# ---------------------------------------------------------------------------
# RetrieverService — retrieve (top-5)
# ---------------------------------------------------------------------------

class TestRetrieverServiceRetrieve:
    def _make_service(self, n_results: int = 5) -> RetrieverService:
        fake_store_svc = MagicMock(spec=VectorStoreService)
        fake_store_svc.is_loaded = True
        fake_results = [
            (_make_lc_document(f"chunk {i}", SAMPLE_SOURCE), float(i) * 0.1)
            for i in range(n_results)
        ]
        fake_store_svc.similarity_search.return_value = fake_results
        fake_store_svc.mmr_search.return_value = [r[0] for r in fake_results]
        fake_store_svc.as_retriever.return_value = MagicMock()
        return RetrieverService(vector_store=fake_store_svc, default_k=5)

    def test_retrieve_returns_list_of_retrieved_chunks(self):
        svc = self._make_service()
        results = svc.retrieve("What was revenue?")
        assert all(isinstance(r, RetrievedChunk) for r in results)

    def test_retrieve_returns_top_5_by_default(self):
        svc = self._make_service(n_results=5)
        results = svc.retrieve("revenue")
        assert len(results) == 5

    def test_retrieve_rank_starts_at_1(self):
        svc = self._make_service()
        results = svc.retrieve("revenue")
        assert results[0].rank == 1

    def test_retrieve_rank_is_sequential(self):
        svc = self._make_service()
        results = svc.retrieve("revenue")
        assert [r.rank for r in results] == list(range(1, len(results) + 1))

    def test_retrieve_passes_query_to_vector_store(self):
        svc = self._make_service()
        svc.retrieve("operating margin")
        svc._store.similarity_search.assert_called_once_with(
            "operating margin", k=5, filter=None
        )

    def test_retrieve_custom_k_overrides_default(self):
        svc = self._make_service(n_results=3)
        svc._store.similarity_search.return_value = [
            (_make_lc_document(f"c{i}"), 0.1 * i) for i in range(3)
        ]
        results = svc.retrieve("revenue", k=3)
        svc._store.similarity_search.assert_called_once_with(
            "revenue", k=3, filter=None
        )

    def test_retrieve_passes_filter(self):
        svc = self._make_service()
        svc.retrieve("revenue", filter={"source": "Q3.pdf"})
        svc._store.similarity_search.assert_called_once_with(
            "revenue", k=5, filter={"source": "Q3.pdf"}
        )

    def test_retrieve_empty_query_raises(self):
        svc = self._make_service()
        with pytest.raises(DocumentProcessingError):
            svc.retrieve("")

    def test_retrieve_whitespace_query_raises(self):
        svc = self._make_service()
        with pytest.raises(DocumentProcessingError):
            svc.retrieve("   ")

    def test_retrieve_source_extracted_from_metadata(self):
        svc = self._make_service()
        results = svc.retrieve("revenue")
        assert all(r.source == SAMPLE_SOURCE for r in results)

    def test_retrieve_score_preserved(self):
        svc = self._make_service(n_results=3)
        svc._store.similarity_search.return_value = [
            (_make_lc_document("text"), 0.42)
        ]
        results = svc.retrieve("revenue", k=1)
        assert results[0].score == pytest.approx(0.42)


# ---------------------------------------------------------------------------
# RetrieverService — retrieve_mmr
# ---------------------------------------------------------------------------

class TestRetrieverServiceMMR:
    def _make_service(self) -> RetrieverService:
        fake_store_svc = MagicMock(spec=VectorStoreService)
        docs = [_make_lc_document(f"chunk {i}") for i in range(5)]
        fake_store_svc.mmr_search.return_value = docs
        return RetrieverService(vector_store=fake_store_svc, default_k=5)

    def test_retrieve_mmr_returns_retrieved_chunks(self):
        svc = self._make_service()
        results = svc.retrieve_mmr("revenue diversity")
        assert all(isinstance(r, RetrievedChunk) for r in results)

    def test_retrieve_mmr_score_is_zero_placeholder(self):
        svc = self._make_service()
        results = svc.retrieve_mmr("revenue")
        assert all(r.score == 0.0 for r in results)

    def test_retrieve_mmr_passes_lambda(self):
        svc = self._make_service()
        svc.retrieve_mmr("revenue", lambda_mult=0.8)
        svc._store.mmr_search.assert_called_once_with(
            query="revenue",
            k=5,
            fetch_k=20,
            lambda_mult=0.8,
            filter=None,
        )

    def test_retrieve_mmr_empty_query_raises(self):
        svc = self._make_service()
        with pytest.raises(DocumentProcessingError):
            svc.retrieve_mmr("")


# ---------------------------------------------------------------------------
# RetrieverService — retrieve_filtered
# ---------------------------------------------------------------------------

class TestRetrieverServiceFiltered:
    def _make_service(self) -> RetrieverService:
        fake_store_svc = MagicMock(spec=VectorStoreService)
        fake_store_svc.similarity_search.return_value = [
            (_make_lc_document("filtered chunk"), 0.2)
        ]
        return RetrieverService(vector_store=fake_store_svc)

    def test_retrieve_filtered_passes_filter_to_store(self):
        svc = self._make_service()
        svc.retrieve_filtered("revenue", filter={"source": "Q3.pdf"})
        svc._store.similarity_search.assert_called_once_with(
            "revenue", k=5, filter={"source": "Q3.pdf"}
        )

    def test_retrieve_filtered_returns_retrieved_chunks(self):
        svc = self._make_service()
        results = svc.retrieve_filtered("revenue", filter={"source": "Q3.pdf"})
        assert all(isinstance(r, RetrievedChunk) for r in results)


# ---------------------------------------------------------------------------
# RetrieverService — as_langchain_retriever
# ---------------------------------------------------------------------------

class TestRetrieverServiceLangchainRetriever:
    def _make_service(self) -> RetrieverService:
        fake_store_svc = MagicMock(spec=VectorStoreService)
        fake_store_svc.as_retriever.return_value = MagicMock()
        return RetrieverService(vector_store=fake_store_svc)

    def test_as_langchain_retriever_delegates_to_store(self):
        svc = self._make_service()
        svc.as_langchain_retriever(k=5)
        svc._store.as_retriever.assert_called_once_with(
            k=5, search_type="similarity", filter=None
        )

    def test_as_langchain_retriever_mmr_mode(self):
        svc = self._make_service()
        svc.as_langchain_retriever(k=5, search_type="mmr")
        svc._store.as_retriever.assert_called_once_with(
            k=5, search_type="mmr", filter=None
        )

    def test_default_k_is_5(self):
        svc = self._make_service()
        assert svc.default_k == 5


# ---------------------------------------------------------------------------
# RetrieverService — constructor validation
# ---------------------------------------------------------------------------

class TestRetrieverServiceConstructor:
    def test_raises_on_wrong_type(self):
        with pytest.raises(TypeError):
            RetrieverService(vector_store="not a store")  # type: ignore

    def test_vector_store_property(self):
        fake_store = MagicMock(spec=VectorStoreService)
        svc = RetrieverService(vector_store=fake_store)
        assert svc.vector_store is fake_store

    def test_default_k_matches_module_constant(self):
        fake_store = MagicMock(spec=VectorStoreService)
        svc = RetrieverService(vector_store=fake_store)
        assert svc.default_k == DEFAULT_TOP_K
