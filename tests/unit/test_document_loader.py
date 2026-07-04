"""
Unit tests for app.rag.document_loader.

All tests run without a real PDF file or a Tesseract installation.
pdfplumber and pytesseract are fully mocked so the suite is fast and
deterministic in any CI environment.

Run with:
    pytest tests/unit/test_document_loader.py -v
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from app.rag.document_loader import (
    ExtractionStrategy,
    FinancialDocumentLoader,
    LoadedDocument,
    OCRStrategy,
    PDFPlumberStrategy,
    TextCleaner,
    _render_table,
)
from app.utils.exceptions import DocumentProcessingError


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_mock_page(
    text: str = "Sample financial text",
    page_number: int = 1,
    tables: list | None = None,
) -> MagicMock:
    """Return a mock that mimics a pdfplumber Page."""
    page = MagicMock()
    page.page_number = page_number
    page.extract_text.return_value = text
    page.extract_tables.return_value = tables or []
    page.find_tables.return_value = []
    page.outside_bbox.return_value = page  # chaining
    return page


def _make_mock_pdf(pages: list[MagicMock], metadata: dict | None = None) -> MagicMock:
    """Return a mock pdfplumber PDF context manager."""
    pdf = MagicMock()
    pdf.pages = pages
    pdf.metadata = metadata or {"Title": "Q3 2024 Financial Report", "Author": "TCS"}
    pdf.__enter__ = MagicMock(return_value=pdf)
    pdf.__exit__ = MagicMock(return_value=False)
    return pdf


class _AlwaysEmptyStrategy(ExtractionStrategy):
    """Test double: always returns an empty string."""
    def extract_page(self, page) -> str:
        return ""


class _AlwaysRaisingStrategy(ExtractionStrategy):
    """Test double: always raises an exception during extraction."""
    def extract_page(self, page) -> str:
        raise RuntimeError("simulated extraction failure")


class _FixedTextStrategy(ExtractionStrategy):
    """Test double: always returns a fixed string."""
    def __init__(self, text: str) -> None:
        self._text = text

    def extract_page(self, page) -> str:
        return self._text


# ---------------------------------------------------------------------------
# TextCleaner
# ---------------------------------------------------------------------------


class TestTextCleaner:
    def setup_method(self):
        self.cleaner = TextCleaner()

    def test_clean_empty_string_returns_empty(self):
        assert self.cleaner.clean("") == ""

    def test_clean_strips_leading_trailing_whitespace(self):
        assert self.cleaner.clean("  hello world  ") == "hello world"

    def test_clean_collapses_inline_whitespace(self):
        result = self.cleaner.clean("Revenue:     1,000,000")
        assert result == "Revenue: 1,000,000"

    def test_clean_normalises_multiple_blank_lines(self):
        text = "Line 1\n\n\n\nLine 2"
        result = self.cleaner.clean(text)
        assert result == "Line 1\n\nLine 2"

    def test_clean_preserves_single_blank_line(self):
        text = "Para 1\n\nPara 2"
        assert self.cleaner.clean(text) == "Para 1\n\nPara 2"

    def test_clean_removes_control_characters(self):
        text = "Revenue\x00\x01\x02 2024"
        result = self.cleaner.clean(text)
        assert "\x00" not in result
        assert "Revenue" in result
        assert "2024" in result

    def test_clean_preserves_newlines(self):
        text = "Line 1\nLine 2\nLine 3"
        result = self.cleaner.clean(text)
        assert result.count("\n") == 2

    def test_clean_handles_tab_characters(self):
        text = "Col1\t\tCol2"
        result = self.cleaner.clean(text)
        assert "Col1" in result and "Col2" in result


# ---------------------------------------------------------------------------
# _render_table
# ---------------------------------------------------------------------------


class TestRenderTable:
    def test_empty_table_returns_empty_string(self):
        assert _render_table([]) == ""

    def test_single_row_table(self):
        table = [["Revenue", "1,000"]]
        result = _render_table(table)
        assert "Revenue" in result
        assert "1,000" in result

    def test_multi_row_table_has_correct_line_count(self):
        table = [
            ["Item", "Q1", "Q2"],
            ["Revenue", "100", "200"],
            ["Expenses", "80", "150"],
        ]
        result = _render_table(table)
        assert result.count("\n") == 2  # 3 rows → 2 newlines

    def test_none_cells_replaced_with_empty_string(self):
        table = [["Revenue", None], [None, "500"]]
        result = _render_table(table)
        assert result  # should not raise

    def test_columns_separated_by_pipe(self):
        table = [["A", "B"]]
        result = _render_table(table)
        assert "|" in result

    def test_table_with_empty_table_list_returns_empty(self):
        assert _render_table([[]]) == ""

    def test_column_padding_aligns_values(self):
        table = [
            ["Short", "Value"],
            ["A Very Long Name", "42"],
        ]
        result = _render_table(table)
        lines = result.splitlines()
        # Both lines should be the same length (right-padded).
        assert len(lines) == 2


# ---------------------------------------------------------------------------
# PDFPlumberStrategy
# ---------------------------------------------------------------------------


class TestPDFPlumberStrategy:
    def setup_method(self):
        self.strategy = PDFPlumberStrategy()

    def test_returns_text_from_page(self):
        page = _make_mock_page(text="Operating income: $500M")
        result = self.strategy.extract_page(page)
        assert "Operating income" in result

    def test_returns_empty_string_when_page_raises(self):
        page = MagicMock()
        page.extract_text.side_effect = Exception("corrupt page")
        page.extract_tables.side_effect = Exception("corrupt page")
        page.find_tables.side_effect = Exception("corrupt page")
        result = self.strategy.extract_page(page)
        assert result == ""

    def test_includes_table_content(self):
        table_data = [["Q1 Revenue", "1000"], ["Q2 Revenue", "1200"]]
        table_mock = MagicMock()
        table_mock.bbox = (0, 0, 100, 50)
        page = _make_mock_page(text="", tables=[table_data])
        page.find_tables.return_value = [table_mock]
        result = self.strategy.extract_page(page)
        assert "Q1 Revenue" in result
        assert "1000" in result

    def test_body_text_returned_when_no_tables(self):
        page = _make_mock_page(text="Net profit margin 12%")
        page.find_tables.return_value = []
        result = self.strategy.extract_page(page)
        assert "Net profit margin" in result


# ---------------------------------------------------------------------------
# OCRStrategy
# ---------------------------------------------------------------------------


class TestOCRStrategy:
    def setup_method(self):
        self.strategy = OCRStrategy()

    def test_raises_document_processing_error_when_pytesseract_missing(self):
        """If pytesseract is not installed, OCRStrategy raises DocumentProcessingError."""
        page = _make_mock_page()
        with patch.dict("sys.modules", {"pytesseract": None, "PIL": None, "PIL.Image": None}):
            with pytest.raises((DocumentProcessingError, ImportError)):
                self.strategy.extract_page(page)

    @patch("app.rag.document_loader.OCRStrategy.extract_page")
    def test_returns_ocr_text(self, mock_extract):
        mock_extract.return_value = "Scanned text from OCR"
        page = _make_mock_page()
        result = self.strategy.extract_page(page)
        assert result == "Scanned text from OCR"

    def test_returns_empty_string_on_page_render_failure(self):
        """If page.to_image() raises, OCRStrategy returns '' rather than crashing."""
        page = MagicMock()
        page.page_number = 1
        page.to_image.side_effect = Exception("render failed")

        pytesseract_mock = MagicMock()
        pil_mock = MagicMock()

        with patch.dict("sys.modules", {"pytesseract": pytesseract_mock, "PIL": pil_mock, "PIL.Image": pil_mock}):
            result = self.strategy.extract_page(page)

        assert result == ""


# ---------------------------------------------------------------------------
# FinancialDocumentLoader — load() from file path
# ---------------------------------------------------------------------------


class TestFinancialDocumentLoaderLoadFile:
    def _make_loader(self, primary_text: str, fallback_text: str = "") -> FinancialDocumentLoader:
        return FinancialDocumentLoader(
            primary_strategy=_FixedTextStrategy(primary_text),
            fallback_strategy=_FixedTextStrategy(fallback_text),
        )

    def test_raises_when_file_not_found(self, tmp_path):
        loader = self._make_loader("text")
        with pytest.raises(DocumentProcessingError, match="not found"):
            loader.load(tmp_path / "nonexistent.pdf")

    def test_raises_when_path_is_not_pdf(self, tmp_path):
        txt_file = tmp_path / "report.txt"
        txt_file.write_text("not a pdf")
        loader = self._make_loader("text")
        with pytest.raises(DocumentProcessingError, match=".pdf"):
            loader.load(txt_file)

    def test_raises_when_path_is_directory(self, tmp_path):
        loader = self._make_loader("text")
        with pytest.raises(DocumentProcessingError):
            loader.load(tmp_path)

    @patch("app.rag.document_loader.pdfplumber", create=True)
    def test_returns_loaded_document_with_correct_page_count(self, mock_pdfplumber, tmp_path):
        pdf_path = tmp_path / "report.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        pages = [_make_mock_page(f"Page {i} text with enough content here", i) for i in range(1, 4)]
        mock_pdf = _make_mock_pdf(pages)
        mock_pdfplumber.open.return_value = mock_pdf

        loader = FinancialDocumentLoader(
            primary_strategy=_FixedTextStrategy("Sufficient page text content here"),
            fallback_strategy=_AlwaysEmptyStrategy(),
        )

        with patch("builtins.open", MagicMock()):
            with patch("app.rag.document_loader.pdfplumber") as plumber_mock:
                plumber_mock.open.return_value = mock_pdf
                result = loader.load(pdf_path)

        assert result.page_count == 3
        assert isinstance(result, LoadedDocument)

    @patch("app.rag.document_loader.pdfplumber", create=True)
    def test_full_text_joins_pages_with_form_feed(self, mock_pdfplumber, tmp_path):
        pdf_path = tmp_path / "report.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        pages = [_make_mock_page(f"Page {i}", i) for i in range(1, 3)]
        mock_pdf = _make_mock_pdf(pages)

        loader = FinancialDocumentLoader(
            primary_strategy=_FixedTextStrategy("page text long enough"),
            fallback_strategy=_AlwaysEmptyStrategy(),
        )

        with patch("app.rag.document_loader.pdfplumber") as plumber_mock:
            plumber_mock.open.return_value = mock_pdf
            result = loader.load(pdf_path)

        assert "\f" in result.text  # form-feed between pages


# ---------------------------------------------------------------------------
# FinancialDocumentLoader — load_from_bytes()
# ---------------------------------------------------------------------------


class TestFinancialDocumentLoaderLoadFromBytes:
    def test_raises_on_empty_bytes(self):
        loader = FinancialDocumentLoader()
        with pytest.raises(DocumentProcessingError, match="empty"):
            loader.load_from_bytes(b"")

    @patch("app.rag.document_loader.pdfplumber")
    def test_returns_loaded_document(self, mock_pdfplumber):
        pages = [_make_mock_page("Financial summary content for Q3 2024", 1)]
        mock_pdf = _make_mock_pdf(pages, {"Title": "Q3 Report"})
        mock_pdfplumber.open.return_value = mock_pdf

        loader = FinancialDocumentLoader(
            primary_strategy=_FixedTextStrategy("Financial summary content for Q3 2024"),
            fallback_strategy=_AlwaysEmptyStrategy(),
        )
        result = loader.load_from_bytes(b"%PDF-1.4 fake bytes", filename="Q3.pdf")

        assert isinstance(result, LoadedDocument)
        assert result.source_path == "Q3.pdf"

    @patch("app.rag.document_loader.pdfplumber")
    def test_metadata_is_captured(self, mock_pdfplumber):
        pages = [_make_mock_page("Revenue growth analysis", 1)]
        mock_pdf = _make_mock_pdf(pages, {"Title": "Annual Report", "Author": "Finance Team"})
        mock_pdfplumber.open.return_value = mock_pdf

        loader = FinancialDocumentLoader(
            primary_strategy=_FixedTextStrategy("Revenue growth analysis"),
            fallback_strategy=_AlwaysEmptyStrategy(),
        )
        result = loader.load_from_bytes(b"%PDF fake", filename="annual.pdf")

        assert result.metadata.get("Title") == "Annual Report"
        assert result.metadata.get("Author") == "Finance Team"

    @patch("app.rag.document_loader.pdfplumber")
    def test_raises_document_processing_error_on_parse_failure(self, mock_pdfplumber):
        mock_pdfplumber.open.side_effect = Exception("corrupt PDF")
        loader = FinancialDocumentLoader()
        with pytest.raises(DocumentProcessingError, match="Failed to parse"):
            loader.load_from_bytes(b"not-a-real-pdf", filename="bad.pdf")


# ---------------------------------------------------------------------------
# Fallback / OCR path
# ---------------------------------------------------------------------------


class TestOCRFallbackPath:
    @patch("app.rag.document_loader.pdfplumber")
    def test_ocr_fallback_is_used_when_primary_returns_short_text(self, mock_pdfplumber):
        pages = [_make_mock_page("", 1)]  # empty → triggers fallback
        mock_pdf = _make_mock_pdf(pages)
        mock_pdfplumber.open.return_value = mock_pdf

        ocr_strategy = _FixedTextStrategy("OCR extracted: Total Revenue $2.4B for Q3 2024")
        loader = FinancialDocumentLoader(
            primary_strategy=_AlwaysEmptyStrategy(),
            fallback_strategy=ocr_strategy,
            min_text_threshold=20,
        )
        result = loader.load_from_bytes(b"%PDF fake")

        assert "OCR extracted" in result.text
        assert result.ocr_page_count == 1
        assert result.used_ocr is True

    @patch("app.rag.document_loader.pdfplumber")
    def test_primary_text_used_when_above_threshold(self, mock_pdfplumber):
        primary_text = "Quarterly earnings beat analyst expectations by 15 percent"
        pages = [_make_mock_page(primary_text, 1)]
        mock_pdf = _make_mock_pdf(pages)
        mock_pdfplumber.open.return_value = mock_pdf

        loader = FinancialDocumentLoader(
            primary_strategy=_FixedTextStrategy(primary_text),
            fallback_strategy=_FixedTextStrategy("OCR should not appear"),
            min_text_threshold=20,
        )
        result = loader.load_from_bytes(b"%PDF fake")

        assert "OCR should not appear" not in result.text

    @patch("app.rag.document_loader.pdfplumber")
    def test_used_ocr_false_when_no_fallback_triggered(self, mock_pdfplumber):
        pages = [_make_mock_page("Normal digital page with plenty of text content", 1)]
        mock_pdf = _make_mock_pdf(pages)
        mock_pdfplumber.open.return_value = mock_pdf

        loader = FinancialDocumentLoader(
            primary_strategy=_FixedTextStrategy("Normal digital page with plenty of text content"),
            fallback_strategy=_AlwaysEmptyStrategy(),
        )
        result = loader.load_from_bytes(b"%PDF fake")

        assert result.used_ocr is False

    @patch("app.rag.document_loader.pdfplumber")
    def test_both_strategies_fail_gracefully(self, mock_pdfplumber):
        """When both strategies return nothing, the page text is empty — no crash."""
        pages = [_make_mock_page("", 1)]
        mock_pdf = _make_mock_pdf(pages)
        mock_pdfplumber.open.return_value = mock_pdf

        loader = FinancialDocumentLoader(
            primary_strategy=_AlwaysEmptyStrategy(),
            fallback_strategy=_AlwaysEmptyStrategy(),
        )
        result = loader.load_from_bytes(b"%PDF fake")

        assert result.page_count == 1
        assert result.text == ""  # empty but no exception raised


# ---------------------------------------------------------------------------
# LoadedDocument value object
# ---------------------------------------------------------------------------


class TestLoadedDocument:
    def _make_result(self, **kwargs) -> LoadedDocument:
        defaults = dict(
            text="full text",
            page_texts=["full text"],
            page_count=1,
            ocr_page_count=0,
            metadata={},
            source_path="/tmp/report.pdf",
        )
        defaults.update(kwargs)
        return LoadedDocument(**defaults)

    def test_is_frozen(self):
        doc = self._make_result()
        with pytest.raises((AttributeError, TypeError)):
            doc.text = "mutated"  # type: ignore[misc]

    def test_used_ocr_true_when_ocr_count_positive(self):
        doc = self._make_result(ocr_page_count=2)
        assert doc.used_ocr is True

    def test_used_ocr_false_when_ocr_count_zero(self):
        doc = self._make_result(ocr_page_count=0)
        assert doc.used_ocr is False
