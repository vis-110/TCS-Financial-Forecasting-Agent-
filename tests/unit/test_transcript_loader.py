"""
Unit tests for app.rag.transcript_loader.

Strategy
--------
* TxtFileReader tests use real files written to pytest ``tmp_path`` — no mocking
  needed because reading text files has no external dependencies.
* PdfFileReader tests inject a mock ``FinancialDocumentLoader`` so no real PDF
  or pdfplumber install is required.
* TranscriptLoader tests use real ``.txt`` files in ``tmp_path`` for end-to-end
  coverage of the full pipeline, plus injected mock readers for PDF paths.

Run with:
    pytest tests/unit/test_transcript_loader.py -v
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.rag.transcript_loader import (
    FileReaderStrategy,
    LoadSummary,
    PdfFileReader,
    TranscriptDocument,
    TranscriptLoader,
    TxtFileReader,
    WhitespaceNormalizer,
    _SUPPORTED_EXTENSIONS,
)
from app.utils.exceptions import DocumentProcessingError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SAMPLE_TRANSCRIPT = """\
Operator: Welcome to the TCS Q3 FY2024 Earnings Call.

CEO: Thank you. We are pleased to report strong results.
Revenue grew 4.4% in constant currency terms.

CFO: Operating margin for the quarter was 24.5%.
Free Cash Flow conversion stood at 117%.

Operator: We will now open the floor for questions.
"""

_MESSY_TRANSCRIPT = (
    "Revenue  grew  4.4%%.\r\n"
    "Operating\r\n"
    "margin\r\n"
    "\r\n"
    "\r\n"
    "\r\n"
    "was  24.5%.\r\n"
)


def _write_txt(tmp_path: Path, name: str, content: str, encoding: str = "utf-8") -> Path:
    p = tmp_path / name
    p.write_text(content, encoding=encoding)
    return p


def _make_mock_loaded_document(text: str = _SAMPLE_TRANSCRIPT, page_count: int = 3) -> MagicMock:
    doc = MagicMock()
    doc.text = text.replace("\n", "\f")  # simulate form-feed separator
    doc.page_count = page_count
    doc.ocr_page_count = 0
    doc.used_ocr = False
    doc.metadata = {"Title": "Q3 Earnings", "Author": "TCS IR"}
    return doc


# ---------------------------------------------------------------------------
# WhitespaceNormalizer
# ---------------------------------------------------------------------------


class TestWhitespaceNormalizer:
    def setup_method(self):
        self.norm = WhitespaceNormalizer()

    def test_empty_string_returns_empty(self):
        assert self.norm.normalize("") == ""

    def test_normalizes_crlf_line_endings(self):
        result = self.norm.normalize("Line 1\r\nLine 2\r\nLine 3")
        assert "\r" not in result
        assert result == "Line 1\nLine 2\nLine 3"

    def test_normalizes_bare_cr_line_endings(self):
        result = self.norm.normalize("Line 1\rLine 2")
        assert "\r" not in result

    def test_collapses_inline_spaces(self):
        result = self.norm.normalize("Revenue  grew   4.4%.")
        assert "  " not in result
        assert "Revenue grew 4.4%." == result

    def test_collapses_multiple_blank_lines_to_one(self):
        result = self.norm.normalize("Para 1\n\n\n\n\nPara 2")
        assert result == "Para 1\n\nPara 2"

    def test_preserves_single_blank_line(self):
        result = self.norm.normalize("A\n\nB")
        assert result == "A\n\nB"

    def test_strips_outer_whitespace(self):
        result = self.norm.normalize("   hello world   ")
        assert result == "hello world"

    def test_removes_null_bytes(self):
        result = self.norm.normalize("Revenue\x00 2024")
        assert "\x00" not in result
        assert "Revenue" in result

    def test_removes_other_control_chars(self):
        result = self.norm.normalize("Hello\x01\x02\x03World")
        assert "\x01" not in result
        assert "HelloWorld" in result

    def test_preserves_newlines(self):
        text = "CEO: Revenue grew.\n\nCFO: Margin improved."
        result = self.norm.normalize(text)
        assert "\n" in result

    def test_strips_trailing_whitespace_per_line(self):
        text = "Line 1   \nLine 2   \nLine 3   "
        result = self.norm.normalize(text)
        for line in result.splitlines():
            assert line == line.rstrip()

    def test_full_messy_transcript(self):
        result = self.norm.normalize(_MESSY_TRANSCRIPT)
        assert "\r" not in result
        assert "  " not in result
        assert result.count("\n\n") <= result.count("\n")


# ---------------------------------------------------------------------------
# TranscriptDocument
# ---------------------------------------------------------------------------


class TestTranscriptDocument:
    def _make(self, text: str = _SAMPLE_TRANSCRIPT) -> TranscriptDocument:
        return TranscriptDocument(
            text=text,
            filename="Q3_2024.txt",
            source_path="/transcripts/Q3_2024.txt",
            format="txt",
            char_count=len(text),
        )

    def test_is_frozen(self):
        doc = self._make()
        with pytest.raises((AttributeError, TypeError)):
            doc.text = "mutated"  # type: ignore[misc]

    def test_is_empty_false_for_content(self):
        assert self._make().is_empty is False

    def test_is_empty_true_for_blank_text(self):
        doc = self._make(text="   \n  ")
        assert doc.is_empty is True

    def test_word_count_positive(self):
        assert self._make().word_count > 0

    def test_word_count_zero_for_empty(self):
        doc = self._make(text="")
        assert doc.word_count == 0

    def test_char_count_matches_text_length(self):
        doc = self._make()
        assert doc.char_count == len(doc.text)

    def test_format_field(self):
        assert self._make().format == "txt"

    def test_metadata_defaults_to_empty_dict(self):
        doc = TranscriptDocument(
            text="hello",
            filename="x.txt",
            source_path="/x.txt",
            format="txt",
            char_count=5,
        )
        assert doc.metadata == {}


# ---------------------------------------------------------------------------
# TxtFileReader — real file I/O via tmp_path
# ---------------------------------------------------------------------------


class TestTxtFileReader:
    def test_reads_utf8_file(self, tmp_path):
        p = _write_txt(tmp_path, "q1.txt", _SAMPLE_TRANSCRIPT)
        reader = TxtFileReader()
        text, meta = reader.read(p)
        assert "CEO" in text
        assert meta["encoding"] == "utf-8"

    def test_reads_utf8_bom_file(self, tmp_path):
        p = _write_txt(tmp_path, "q2.txt", _SAMPLE_TRANSCRIPT, encoding="utf-8-sig")
        reader = TxtFileReader()
        text, meta = reader.read(p)
        assert "CEO" in text

    def test_reads_latin1_file(self, tmp_path):
        content = "Résultat financier: €1 000M\n" * 5
        p = tmp_path / "q3.txt"
        p.write_bytes(content.encode("latin-1"))
        reader = TxtFileReader()
        text, meta = reader.read(p)
        assert len(text) > 0

    def test_metadata_contains_line_count(self, tmp_path):
        p = _write_txt(tmp_path, "q4.txt", "line1\nline2\nline3")
        _, meta = TxtFileReader().read(p)
        assert meta["line_count"] == 3

    def test_metadata_contains_raw_char_count(self, tmp_path):
        content = "hello world\n"
        p = _write_txt(tmp_path, "q5.txt", content)
        _, meta = TxtFileReader().read(p)
        assert meta["raw_char_count"] == len(content)

    def test_raises_on_undecodable_file(self, tmp_path):
        p = tmp_path / "bad.txt"
        # Write bytes that are invalid in utf-8, utf-8-sig, and latin-1 — impossible
        # for latin-1 (it covers all 256 values), so test with a reader that only
        # tries utf-8 to simulate exhausted encodings.
        p.write_bytes(b"\xff\xfe" + "hello".encode("utf-16-le"))
        reader = TxtFileReader(encodings=("ascii",))  # ascii will fail on non-ASCII
        with pytest.raises(DocumentProcessingError):
            reader.read(p)

    def test_raises_on_nonexistent_file(self, tmp_path):
        reader = TxtFileReader()
        with pytest.raises((DocumentProcessingError, FileNotFoundError, OSError)):
            reader.read(tmp_path / "does_not_exist.txt")

    def test_empty_file_returns_empty_string(self, tmp_path):
        p = _write_txt(tmp_path, "empty.txt", "")
        text, _ = TxtFileReader().read(p)
        assert text == ""


# ---------------------------------------------------------------------------
# PdfFileReader — injected mock FinancialDocumentLoader
# ---------------------------------------------------------------------------


class TestPdfFileReader:
    def _make_reader(self, loaded_doc=None) -> PdfFileReader:
        mock_loader = MagicMock()
        mock_loader.load.return_value = loaded_doc or _make_mock_loaded_document()
        return PdfFileReader(document_loader=mock_loader)

    def test_read_returns_text(self, tmp_path):
        pdf_path = tmp_path / "q1.pdf"
        pdf_path.write_bytes(b"%PDF fake")
        reader = self._make_reader()
        text, _ = reader.read(pdf_path)
        assert len(text) > 0

    def test_form_feeds_replaced_with_blank_lines(self, tmp_path):
        doc = _make_mock_loaded_document(text="Page1\fPage2\fPage3")
        reader = self._make_reader(doc)
        pdf_path = tmp_path / "q1.pdf"
        pdf_path.write_bytes(b"%PDF fake")
        text, _ = reader.read(pdf_path)
        assert "\f" not in text
        assert "\n\n" in text

    def test_metadata_includes_page_count(self, tmp_path):
        doc = _make_mock_loaded_document(page_count=5)
        reader = self._make_reader(doc)
        pdf_path = tmp_path / "q1.pdf"
        pdf_path.write_bytes(b"%PDF fake")
        _, meta = reader.read(pdf_path)
        assert meta["page_count"] == 5

    def test_metadata_includes_ocr_flag(self, tmp_path):
        doc = _make_mock_loaded_document()
        doc.used_ocr = True
        doc.ocr_page_count = 2
        reader = self._make_reader(doc)
        pdf_path = tmp_path / "q1.pdf"
        pdf_path.write_bytes(b"%PDF fake")
        _, meta = reader.read(pdf_path)
        assert meta["used_ocr"] is True
        assert meta["ocr_page_count"] == 2

    def test_propagates_document_processing_error(self, tmp_path):
        mock_loader = MagicMock()
        mock_loader.load.side_effect = DocumentProcessingError("PDF corrupted")
        reader = PdfFileReader(document_loader=mock_loader)
        with pytest.raises(DocumentProcessingError):
            reader.read(tmp_path / "bad.pdf")

    def test_lazy_default_loader_is_created_when_none(self):
        reader = PdfFileReader(document_loader=None)
        assert reader._loader is None
        # Accessing _get_loader should instantiate FinancialDocumentLoader.
        with patch("app.rag.transcript_loader.FinancialDocumentLoader") as mock_cls:
            mock_cls.return_value = MagicMock()
            loader = reader._get_loader()
            mock_cls.assert_called_once()


# ---------------------------------------------------------------------------
# TranscriptLoader.load_folder — real txt files
# ---------------------------------------------------------------------------


class TestTranscriptLoaderLoadFolder:
    def test_loads_txt_files_in_folder(self, tmp_path):
        for name in ("q1.txt", "q2.txt", "q3.txt"):
            _write_txt(tmp_path, name, _SAMPLE_TRANSCRIPT)
        loader = TranscriptLoader()
        docs, summary = loader.load_folder(tmp_path)
        assert len(docs) == 3
        assert summary.loaded_count == 3
        assert summary.failed_count == 0

    def test_returns_transcript_document_objects(self, tmp_path):
        _write_txt(tmp_path, "q1.txt", _SAMPLE_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_folder(tmp_path)
        assert isinstance(docs[0], TranscriptDocument)

    def test_documents_sorted_by_filename(self, tmp_path):
        for name in ("charlie.txt", "alpha.txt", "bravo.txt"):
            _write_txt(tmp_path, name, _SAMPLE_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_folder(tmp_path)
        names = [d.filename for d in docs]
        assert names == sorted(names, key=str.lower)

    def test_normalised_text_has_no_double_spaces(self, tmp_path):
        _write_txt(tmp_path, "messy.txt", _MESSY_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_folder(tmp_path)
        assert "  " not in docs[0].text

    def test_normalised_text_has_no_crlf(self, tmp_path):
        _write_txt(tmp_path, "crlf.txt", _MESSY_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_folder(tmp_path)
        assert "\r" not in docs[0].text

    def test_ignores_unsupported_file_extensions(self, tmp_path):
        _write_txt(tmp_path, "report.txt", _SAMPLE_TRANSCRIPT)
        (tmp_path / "notes.docx").write_bytes(b"fake docx")
        (tmp_path / "data.csv").write_text("col1,col2\n1,2\n")
        docs, summary = TranscriptLoader().load_folder(tmp_path)
        assert len(docs) == 1
        assert summary.skipped_count == 2

    def test_empty_folder_returns_empty_list(self, tmp_path):
        docs, summary = TranscriptLoader().load_folder(tmp_path)
        assert docs == []
        assert summary.loaded_count == 0

    def test_raises_on_nonexistent_folder(self, tmp_path):
        loader = TranscriptLoader()
        with pytest.raises(DocumentProcessingError, match="not found"):
            loader.load_folder(tmp_path / "nonexistent")

    def test_raises_when_path_is_file_not_folder(self, tmp_path):
        f = _write_txt(tmp_path, "file.txt", "content")
        with pytest.raises(DocumentProcessingError):
            TranscriptLoader().load_folder(f)

    def test_format_field_is_txt(self, tmp_path):
        _write_txt(tmp_path, "q.txt", _SAMPLE_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_folder(tmp_path)
        assert docs[0].format == "txt"

    def test_source_path_is_absolute(self, tmp_path):
        _write_txt(tmp_path, "q.txt", _SAMPLE_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_folder(tmp_path)
        assert Path(docs[0].source_path).is_absolute()

    def test_char_count_matches_text_length(self, tmp_path):
        _write_txt(tmp_path, "q.txt", _SAMPLE_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_folder(tmp_path)
        assert docs[0].char_count == len(docs[0].text)


# ---------------------------------------------------------------------------
# TranscriptLoader — recursive discovery
# ---------------------------------------------------------------------------


class TestTranscriptLoaderRecursive:
    def test_non_recursive_does_not_descend(self, tmp_path):
        sub = tmp_path / "subdir"
        sub.mkdir()
        _write_txt(tmp_path, "root.txt", _SAMPLE_TRANSCRIPT)
        _write_txt(sub, "nested.txt", _SAMPLE_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_folder(tmp_path, recursive=False)
        filenames = [d.filename for d in docs]
        assert "root.txt" in filenames
        assert "nested.txt" not in filenames

    def test_recursive_descends_into_subdirectories(self, tmp_path):
        sub = tmp_path / "subdir"
        sub.mkdir()
        _write_txt(tmp_path, "root.txt", _SAMPLE_TRANSCRIPT)
        _write_txt(sub, "nested.txt", _SAMPLE_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_folder(tmp_path, recursive=True)
        filenames = [d.filename for d in docs]
        assert "root.txt" in filenames
        assert "nested.txt" in filenames


# ---------------------------------------------------------------------------
# TranscriptLoader — skip_on_error behaviour
# ---------------------------------------------------------------------------


class TestTranscriptLoaderErrorHandling:
    def test_skip_on_error_true_continues_on_bad_file(self, tmp_path):
        _write_txt(tmp_path, "good.txt", _SAMPLE_TRANSCRIPT)
        bad = tmp_path / "bad.txt"
        bad.write_bytes(b"")  # will produce text below min_text_length
        # Produce a genuine decode failure using a reader with impossible encodings.
        bad2 = tmp_path / "bad2.txt"
        bad2.write_bytes(b"\xff\xfe\xfd")

        # Use a reader that always raises to simulate a hard failure.
        class _AlwaysFailReader(FileReaderStrategy):
            def read(self, path):
                raise DocumentProcessingError(f"Simulated failure: {path.name}")

        loader = TranscriptLoader(
            txt_reader=_AlwaysFailReader(),
            skip_on_error=True,
        )
        docs, summary = loader.load_folder(tmp_path)
        assert summary.failed_count == 2
        assert summary.loaded_count == 0  # all txt files use the failing reader

    def test_skip_on_error_false_raises_on_first_failure(self, tmp_path):
        _write_txt(tmp_path, "a.txt", _SAMPLE_TRANSCRIPT)
        _write_txt(tmp_path, "b.txt", _SAMPLE_TRANSCRIPT)

        class _AlwaysFailReader(FileReaderStrategy):
            def read(self, path):
                raise DocumentProcessingError(f"Simulated failure: {path.name}")

        loader = TranscriptLoader(
            txt_reader=_AlwaysFailReader(),
            skip_on_error=False,
        )
        with pytest.raises(DocumentProcessingError):
            loader.load_folder(tmp_path)

    def test_failure_recorded_in_summary_failures_dict(self, tmp_path):
        class _FailingReader(FileReaderStrategy):
            def read(self, path):
                raise DocumentProcessingError("read error")

        loader = TranscriptLoader(txt_reader=_FailingReader(), skip_on_error=True)
        _write_txt(tmp_path, "q.txt", _SAMPLE_TRANSCRIPT)
        _, summary = loader.load_folder(tmp_path)
        assert "q.txt" in summary.failures

    def test_empty_file_is_skipped_not_failed(self, tmp_path):
        _write_txt(tmp_path, "empty.txt", "")
        _write_txt(tmp_path, "valid.txt", _SAMPLE_TRANSCRIPT)
        docs, summary = TranscriptLoader(min_text_length=10).load_folder(tmp_path)
        assert summary.loaded_count == 1
        assert summary.skipped_count == 1
        assert summary.failed_count == 0


# ---------------------------------------------------------------------------
# TranscriptLoader.load_files
# ---------------------------------------------------------------------------


class TestTranscriptLoaderLoadFiles:
    def test_loads_specific_files(self, tmp_path):
        p1 = _write_txt(tmp_path, "q1.txt", _SAMPLE_TRANSCRIPT)
        p2 = _write_txt(tmp_path, "q2.txt", _SAMPLE_TRANSCRIPT)
        docs, summary = TranscriptLoader().load_files([p1, p2])
        assert len(docs) == 2
        assert summary.loaded_count == 2

    def test_load_files_accepts_string_paths(self, tmp_path):
        p = _write_txt(tmp_path, "q1.txt", _SAMPLE_TRANSCRIPT)
        docs, _ = TranscriptLoader().load_files([str(p)])
        assert len(docs) == 1

    def test_load_files_empty_list_returns_empty(self):
        docs, summary = TranscriptLoader().load_files([])
        assert docs == []
        assert summary.loaded_count == 0


# ---------------------------------------------------------------------------
# TranscriptLoader — PDF integration via injected mock reader
# ---------------------------------------------------------------------------


class TestTranscriptLoaderPdfIntegration:
    def test_loads_pdf_via_injected_reader(self, tmp_path):
        pdf_path = tmp_path / "q1.pdf"
        pdf_path.write_bytes(b"%PDF fake")

        mock_pdf_reader = MagicMock(spec=FileReaderStrategy)
        mock_pdf_reader.read.return_value = (_SAMPLE_TRANSCRIPT, {"page_count": 3})

        loader = TranscriptLoader(pdf_reader=mock_pdf_reader)
        docs, summary = loader.load_folder(tmp_path)

        assert len(docs) == 1
        assert docs[0].format == "pdf"
        assert summary.loaded_count == 1

    def test_mixed_txt_and_pdf(self, tmp_path):
        _write_txt(tmp_path, "q1.txt", _SAMPLE_TRANSCRIPT)
        (tmp_path / "q2.pdf").write_bytes(b"%PDF fake")

        mock_pdf_reader = MagicMock(spec=FileReaderStrategy)
        mock_pdf_reader.read.return_value = (_SAMPLE_TRANSCRIPT, {"page_count": 2})

        loader = TranscriptLoader(pdf_reader=mock_pdf_reader)
        docs, summary = loader.load_folder(tmp_path)

        assert summary.loaded_count == 2
        formats = {d.format for d in docs}
        assert formats == {"txt", "pdf"}


# ---------------------------------------------------------------------------
# LoadSummary
# ---------------------------------------------------------------------------


class TestLoadSummary:
    def test_success_rate_zero_when_no_files(self):
        s = LoadSummary()
        assert s.success_rate == 0.0

    def test_success_rate_one_when_all_loaded(self):
        s = LoadSummary(total_files_found=3, loaded_count=3)
        assert s.success_rate == 1.0

    def test_success_rate_partial(self):
        s = LoadSummary(total_files_found=4, loaded_count=2)
        assert s.success_rate == pytest.approx(0.5)

    def test_failures_dict_populated_correctly(self):
        s = LoadSummary()
        s.failures["bad.txt"] = "decode error"
        assert s.failures["bad.txt"] == "decode error"


# ---------------------------------------------------------------------------
# Supported extensions constant
# ---------------------------------------------------------------------------


class TestSupportedExtensions:
    def test_txt_is_supported(self):
        assert ".txt" in _SUPPORTED_EXTENSIONS

    def test_pdf_is_supported(self):
        assert ".pdf" in _SUPPORTED_EXTENSIONS

    def test_docx_is_not_supported(self):
        assert ".docx" not in _SUPPORTED_EXTENSIONS

    def test_csv_is_not_supported(self):
        assert ".csv" not in _SUPPORTED_EXTENSIONS
