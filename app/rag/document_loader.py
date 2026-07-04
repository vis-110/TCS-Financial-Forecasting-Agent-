"""
Financial document loader for the RAG pipeline.

Architecture
------------
FinancialDocumentLoader orchestrates two extraction strategies via the
Strategy pattern:

    PDFPlumberStrategy  — primary path; fast, accurate on digital PDFs.
    OCRStrategy         — fallback path; handles scanned / image-only pages
                          using pytesseract + Pillow.

The loader decides per-page which strategy succeeded and assembles
a final cleaned text string.

Usage
-----
    from app.rag.document_loader import FinancialDocumentLoader

    loader = FinancialDocumentLoader()
    result = loader.load("documents/reports/Q3_2024.pdf")

    print(result.text)           # full extracted text
    print(result.page_count)     # total pages in document
    print(result.ocr_page_count) # pages that fell back to OCR
    print(result.metadata)       # title, author, creation date …
"""

from __future__ import annotations

import io
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.utils.exceptions import DocumentProcessingError
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# A page is considered "empty" (and will trigger OCR fallback) when the
# stripped text extracted by pdfplumber is shorter than this threshold.
_MIN_TEXT_LENGTH_THRESHOLD: int = 20

# pdfplumber table extraction settings.
_TABLE_SETTINGS: dict = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "snap_tolerance": 3,
    "join_tolerance": 3,
}


# ---------------------------------------------------------------------------
# Value object returned by the loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedDocument:
    """Immutable result object produced by FinancialDocumentLoader.

    Attributes:
        text:          Full extracted text, pages joined by ``\\f`` (form feed).
        page_texts:    Per-page text list (index 0 = page 1).
        page_count:    Total number of pages in the source PDF.
        ocr_page_count: Number of pages that required OCR fallback.
        metadata:      PDF metadata dict (title, author, creation date, …).
        source_path:   Resolved path of the source PDF.
    """

    text: str
    page_texts: list[str]
    page_count: int
    ocr_page_count: int
    metadata: dict
    source_path: str

    @property
    def used_ocr(self) -> bool:
        """True if at least one page required OCR."""
        return self.ocr_page_count > 0


# ---------------------------------------------------------------------------
# Extraction strategy protocol / base class
# ---------------------------------------------------------------------------


class ExtractionStrategy(ABC):
    """Abstract base for a single-page text extraction strategy.

    Each concrete strategy receives a page-level input object and returns
    the extracted text string.  Returning an empty string signals that the
    strategy produced no usable output; the caller should try the next strategy.
    """

    @abstractmethod
    def extract_page(self, page) -> str:
        """Extract text from a single pdfplumber Page object.

        Args:
            page: A ``pdfplumber.page.Page`` instance.

        Returns:
            Extracted text, or an empty string on failure / empty page.
        """


# ---------------------------------------------------------------------------
# Strategy 1 — pdfplumber (primary)
# ---------------------------------------------------------------------------


class PDFPlumberStrategy(ExtractionStrategy):
    """Extract text using pdfplumber's native text and table extraction.

    Tables are converted to a whitespace-aligned plain-text representation
    so their content survives the RAG chunking stage as coherent rows.
    """

    def extract_page(self, page) -> str:
        """Extract text + tables from a pdfplumber page.

        Tables are extracted first, then the remaining body text is
        extracted with table bounding boxes masked out to avoid duplication.
        """
        try:
            parts: list[str] = []

            # --- Tables ---
            tables = page.extract_tables(_TABLE_SETTINGS)
            table_bboxes = [t.bbox for t in page.find_tables(_TABLE_SETTINGS)]

            for table in tables:
                rendered = _render_table(table)
                if rendered:
                    parts.append(rendered)

            # --- Body text (outside table bounding boxes) ---
            if table_bboxes:
                # Crop away table regions to prevent text duplication.
                remaining_page = page
                for bbox in table_bboxes:
                    remaining_page = remaining_page.outside_bbox(bbox)
                body = remaining_page.extract_text(x_tolerance=3, y_tolerance=3) or ""
            else:
                body = page.extract_text(x_tolerance=3, y_tolerance=3) or ""

            if body.strip():
                parts.append(body)

            return "\n\n".join(parts)

        except Exception as exc:
            logger.warning(
                "pdfplumber extraction failed on page %s: %s",
                getattr(page, "page_number", "?"),
                exc,
            )
            return ""


# ---------------------------------------------------------------------------
# Strategy 2 — pytesseract OCR (fallback)
# ---------------------------------------------------------------------------


class OCRStrategy(ExtractionStrategy):
    """Extract text from a page image using pytesseract.

    The page is rendered to a high-DPI PIL Image, then passed to
    pytesseract.  This handles scanned PDFs and image-only pages that
    contain no selectable text.

    Raises:
        DocumentProcessingError: If pytesseract or Pillow are not installed.
    """

    # Render at 300 DPI for a good balance of accuracy vs. speed.
    _DPI: int = 300

    # Tesseract page segmentation mode 3 = fully automatic (default).
    _TESSERACT_CONFIG: str = "--psm 3 --oem 3"

    def extract_page(self, page) -> str:
        """Render page to image and run OCR.

        Args:
            page: A ``pdfplumber.page.Page`` instance.

        Returns:
            OCR text string, or empty string if OCR produces nothing.

        Raises:
            DocumentProcessingError: If required libraries are missing.
        """
        try:
            import pytesseract
            from PIL import Image
        except ImportError as exc:
            raise DocumentProcessingError(
                "OCR fallback requires 'pytesseract' and 'Pillow'. "
                "Install them with: pip install pytesseract Pillow",
                details={"missing_dependency": str(exc)},
            ) from exc

        try:
            # pdfplumber exposes the underlying pdfminer page; we use
            # the page image via the to_image() helper.
            page_image = page.to_image(resolution=self._DPI)
            pil_image: Image.Image = page_image.original

            ocr_text: str = pytesseract.image_to_string(
                pil_image,
                config=self._TESSERACT_CONFIG,
            )
            return ocr_text.strip()

        except DocumentProcessingError:
            raise
        except Exception as exc:
            logger.warning(
                "OCR extraction failed on page %s: %s",
                getattr(page, "page_number", "?"),
                exc,
            )
            return ""


# ---------------------------------------------------------------------------
# Text post-processing
# ---------------------------------------------------------------------------


class TextCleaner:
    """Stateless helper that normalises extracted text.

    Applies a deterministic sequence of transformations designed for
    financial report content:

    * Collapses runs of whitespace within a line.
    * Removes non-printable / control characters (preserving newlines).
    * Normalises multiple blank lines to a single separator.
    * Strips leading / trailing whitespace per page.
    """

    # Matches two or more consecutive blank lines.
    _BLANK_LINE_RE = re.compile(r"\n{3,}")

    # Matches any control character except newline and tab.
    _CONTROL_CHAR_RE = re.compile(r"[^\S\n\t ]+")

    # Matches runs of spaces / tabs (but not newlines).
    _INLINE_WHITESPACE_RE = re.compile(r"[ \t]{2,}")

    def clean(self, text: str) -> str:
        """Apply all normalisation steps and return the cleaned string."""
        if not text:
            return ""
        text = self._CONTROL_CHAR_RE.sub("", text)
        text = self._INLINE_WHITESPACE_RE.sub(" ", text)
        text = self._BLANK_LINE_RE.sub("\n\n", text)
        return text.strip()


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------


class FinancialDocumentLoader:
    """Load a financial report PDF and return its full text content.

    Extraction pipeline per page:
      1. Try PDFPlumberStrategy (fast, accurate for digital PDFs).
      2. If the result is below the minimum text threshold, fall back to
         OCRStrategy (handles scanned / image-only pages).
      3. Apply TextCleaner normalisation to each page's text.
      4. Assemble a LoadedDocument with per-page texts and aggregate metadata.

    The class is designed for dependency injection: custom strategies and
    a custom cleaner can be passed in, which simplifies unit testing without
    needing real PDF files.

    Args:
        primary_strategy:  Strategy used first for each page.
                           Defaults to PDFPlumberStrategy.
        fallback_strategy: Strategy used when the primary produces too little
                           text.  Defaults to OCRStrategy.
        cleaner:           Text normaliser.  Defaults to TextCleaner.
        min_text_threshold: Character count below which a page is considered
                           empty and the fallback strategy is invoked.
    """

    def __init__(
        self,
        primary_strategy: ExtractionStrategy | None = None,
        fallback_strategy: ExtractionStrategy | None = None,
        cleaner: TextCleaner | None = None,
        min_text_threshold: int = _MIN_TEXT_LENGTH_THRESHOLD,
    ) -> None:
        self._primary = primary_strategy or PDFPlumberStrategy()
        self._fallback = fallback_strategy or OCRStrategy()
        self._cleaner = cleaner or TextCleaner()
        self._min_threshold = min_text_threshold

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def load(self, pdf_path: str | Path) -> LoadedDocument:
        """Extract text from a PDF file.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            A :class:`LoadedDocument` with the extracted text and metadata.

        Raises:
            DocumentProcessingError: If the file is missing, unreadable,
                                     password-protected, or corrupted.
        """
        path = self._validate_path(pdf_path)
        logger.info("Loading document: %s", path)

        try:
            import pdfplumber
        except ImportError as exc:
            raise DocumentProcessingError(
                "pdfplumber is required. Install it with: pip install pdfplumber",
                details={"missing_dependency": str(exc)},
            ) from exc

        try:
            with pdfplumber.open(path) as pdf:
                metadata = self._extract_metadata(pdf)
                page_texts, ocr_page_count = self._extract_all_pages(pdf)

        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to open or parse PDF: {path.name}",
                details={"path": str(path), "reason": str(exc)},
            ) from exc

        full_text = "\f".join(page_texts)  # form-feed separator between pages

        logger.info(
            "Document loaded: %s | pages=%d | ocr_pages=%d | chars=%d",
            path.name,
            len(page_texts),
            ocr_page_count,
            len(full_text),
        )

        return LoadedDocument(
            text=full_text,
            page_texts=page_texts,
            page_count=len(page_texts),
            ocr_page_count=ocr_page_count,
            metadata=metadata,
            source_path=str(path),
        )

    def load_from_bytes(self, data: bytes, filename: str = "document.pdf") -> LoadedDocument:
        """Extract text from PDF bytes (e.g. an in-memory upload).

        Args:
            data:     Raw PDF bytes.
            filename: Display name used in log messages and the result.

        Returns:
            A :class:`LoadedDocument`.

        Raises:
            DocumentProcessingError: On parse failure or empty input.
        """
        if not data:
            raise DocumentProcessingError(
                "Cannot load document: provided bytes are empty.",
                details={"filename": filename},
            )

        try:
            import pdfplumber
        except ImportError as exc:
            raise DocumentProcessingError(
                "pdfplumber is required. Install it with: pip install pdfplumber",
                details={"missing_dependency": str(exc)},
            ) from exc

        logger.info("Loading document from bytes: %s (%d bytes)", filename, len(data))

        try:
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                metadata = self._extract_metadata(pdf)
                page_texts, ocr_page_count = self._extract_all_pages(pdf)

        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to parse PDF bytes: {filename}",
                details={"filename": filename, "reason": str(exc)},
            ) from exc

        full_text = "\f".join(page_texts)

        logger.info(
            "Document loaded from bytes: %s | pages=%d | ocr_pages=%d | chars=%d",
            filename,
            len(page_texts),
            ocr_page_count,
            len(full_text),
        )

        return LoadedDocument(
            text=full_text,
            page_texts=page_texts,
            page_count=len(page_texts),
            ocr_page_count=ocr_page_count,
            metadata=metadata,
            source_path=filename,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_path(self, pdf_path: str | Path) -> Path:
        """Resolve and validate the PDF path.

        Raises:
            DocumentProcessingError: If the file is missing or not a PDF.
        """
        path = Path(pdf_path).resolve()

        if not path.exists():
            raise DocumentProcessingError(
                f"PDF file not found: {pdf_path}",
                details={"path": str(path)},
            )
        if not path.is_file():
            raise DocumentProcessingError(
                f"Path is not a file: {pdf_path}",
                details={"path": str(path)},
            )
        if path.suffix.lower() != ".pdf":
            raise DocumentProcessingError(
                f"Expected a .pdf file, got: {path.suffix}",
                details={"path": str(path), "suffix": path.suffix},
            )

        return path

    def _extract_all_pages(self, pdf) -> tuple[list[str], int]:
        """Iterate over every page, applying primary then fallback strategy.

        Returns:
            A tuple of (per_page_text_list, ocr_fallback_count).
        """
        page_texts: list[str] = []
        ocr_count: int = 0

        for page in pdf.pages:
            page_num = page.page_number  # 1-indexed in pdfplumber
            text = self._extract_single_page(page, page_num)
            page_texts.append(text)
            if self._page_needed_ocr(page, page_num):
                ocr_count += 1

        return page_texts, ocr_count

    def _extract_single_page(self, page, page_num: int) -> str:
        """Apply the extraction pipeline for a single page.

        1. Run the primary strategy.
        2. If the result is below the threshold, run the fallback.
        3. Clean the winning text.
        """
        # Primary attempt
        primary_text = self._primary.extract_page(page)
        cleaned_primary = self._cleaner.clean(primary_text)

        if len(cleaned_primary) >= self._min_threshold:
            logger.debug("Page %d: primary extraction OK (%d chars)", page_num, len(cleaned_primary))
            return cleaned_primary

        # Fallback to OCR
        logger.info(
            "Page %d: primary text too short (%d chars), invoking OCR fallback.",
            page_num,
            len(cleaned_primary),
        )
        ocr_text = self._fallback.extract_page(page)
        cleaned_ocr = self._cleaner.clean(ocr_text)

        if cleaned_ocr:
            logger.debug("Page %d: OCR fallback OK (%d chars)", page_num, len(cleaned_ocr))
            return cleaned_ocr

        # Both strategies produced nothing — return whatever primary gave us.
        logger.warning("Page %d: both strategies produced no text.", page_num)
        return cleaned_primary

    def _page_needed_ocr(self, page, page_num: int) -> bool:
        """Heuristic: did this page's primary extraction fall below threshold?

        Re-runs a lightweight check rather than storing per-page state.
        """
        try:
            body = page.extract_text() or ""
            return len(body.strip()) < self._min_threshold
        except Exception:
            return False

    @staticmethod
    def _extract_metadata(pdf) -> dict:
        """Extract and normalise PDF document metadata.

        pdfplumber exposes metadata via ``pdf.metadata`` (a dict of raw
        PDF info-dict entries).  Keys may be absent or contain binary
        strings in older PDFs; we normalise everything to plain strings.
        """
        raw: dict = pdf.metadata or {}
        normalised: dict = {}

        for key, value in raw.items():
            try:
                if isinstance(value, bytes):
                    normalised[key] = value.decode("utf-8", errors="replace")
                else:
                    normalised[key] = str(value) if value is not None else ""
            except Exception:
                normalised[key] = ""

        normalised.setdefault("page_count", len(pdf.pages))
        return normalised


# ---------------------------------------------------------------------------
# Table rendering helper (module-level, not tied to any strategy)
# ---------------------------------------------------------------------------


def _render_table(table: list[list[str | None]]) -> str:
    """Convert a pdfplumber table (list of rows) to a plain-text string.

    Each cell is padded to the column's maximum width so the output is
    human-readable and preserves column alignment — important for
    financial tables where numeric alignment carries meaning.

    Args:
        table: A list of rows; each row is a list of cell strings or None.

    Returns:
        A formatted multi-line string, or empty string for an empty table.
    """
    if not table:
        return ""

    # Replace None cells with an empty string.
    cleaned: list[list[str]] = [
        [cell if cell is not None else "" for cell in row]
        for row in table
    ]

    if not cleaned or not cleaned[0]:
        return ""

    # Compute column widths.
    col_count = max(len(row) for row in cleaned)
    col_widths: list[int] = [0] * col_count

    for row in cleaned:
        for col_idx, cell in enumerate(row):
            if col_idx < col_count:
                col_widths[col_idx] = max(col_widths[col_idx], len(cell))

    # Format rows.
    lines: list[str] = []
    for row in cleaned:
        padded_cells = [
            cell.ljust(col_widths[col_idx])
            for col_idx, cell in enumerate(row)
            if col_idx < col_count
        ]
        lines.append(" | ".join(padded_cells).rstrip())

    return "\n".join(lines)
