"""
TranscriptLoader — loads earnings call transcripts from a folder.

Architecture
------------
The module follows the same Strategy + Orchestrator pattern used in
``document_loader.py``, applied to multi-file folder ingestion:

    FileReaderStrategy          (abstract)
        ├── TxtFileReader       reads plain-text .txt files
        └── PdfFileReader       reads .pdf files via FinancialDocumentLoader

    WhitespaceNormalizer        stateless text cleaner for transcripts

    TranscriptDocument          frozen value object (one per file)

    TranscriptLoader            orchestrator
        • discovers supported files in a folder (or accepts a list of paths)
        • dispatches each file to the correct FileReaderStrategy
        • applies WhitespaceNormalizer
        • returns List[TranscriptDocument]

Adding support for a new format (e.g. .docx) requires only:
  1. A new FileReaderStrategy subclass.
  2. One line in TranscriptLoader._readers mapping.
  No other code changes needed (OCP).

Usage
-----
    from app.rag.transcript_loader import TranscriptLoader

    loader = TranscriptLoader()
    docs = loader.load_folder("documents/transcripts/")

    for doc in docs:
        print(doc.filename, doc.format, len(doc.text))

    # Or load specific files:
    docs = loader.load_files(["Q1.txt", "Q2.pdf"])
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from app.utils.exceptions import DocumentProcessingError
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Supported file extensions (lower-cased)
# ---------------------------------------------------------------------------

_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".pdf"})


# ---------------------------------------------------------------------------
# Value object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TranscriptDocument:
    """Immutable representation of a single loaded transcript file.

    Attributes:
        text:        Normalised full text content of the transcript.
        filename:    Bare filename including extension (e.g. ``Q3_2024.txt``).
        source_path: Absolute path to the source file.
        format:      Lower-cased file extension without the dot (``"txt"`` or ``"pdf"``).
        char_count:  Number of characters in the normalised text.
        metadata:    Format-specific metadata.  For PDFs this includes the
                     document info dict.  For TXT files it contains encoding
                     and line-count information.
    """

    text: str
    filename: str
    source_path: str
    format: str
    char_count: int
    metadata: dict = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """True when the extracted text is blank after normalisation."""
        return not self.text.strip()

    @property
    def word_count(self) -> int:
        """Approximate word count of the transcript text."""
        return len(self.text.split())


# ---------------------------------------------------------------------------
# Whitespace normaliser
# ---------------------------------------------------------------------------


class WhitespaceNormalizer:
    """Stateless normaliser that cleans transcript text.

    Transformations applied in order:
    1. Replace Windows line endings (``\\r\\n``) with Unix (``\\n``).
    2. Remove non-printable control characters (except ``\\n`` and ``\\t``).
    3. Collapse runs of horizontal whitespace (spaces/tabs) to a single space.
    4. Strip trailing whitespace from every line.
    5. Collapse runs of 3+ consecutive blank lines to exactly two ``\\n``.
    6. Strip leading and trailing whitespace from the whole document.

    These steps preserve paragraph structure and speaker-turn breaks that
    are semantically important in earnings call transcripts.
    """

    # Matches Windows / old Mac line endings.
    _CRLF_RE = re.compile(r"\r\n|\r")

    # Non-printable ASCII control chars except \n (0x0A) and \t (0x09).
    _CONTROL_RE = re.compile(r"[^\S\n\t ]+|[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]")

    # Two or more spaces / tabs on a single line (does not touch newlines).
    _INLINE_WS_RE = re.compile(r"[ \t]{2,}")

    # Three or more consecutive newlines → two newlines (one blank line).
    _MULTI_BLANK_RE = re.compile(r"\n{3,}")

    def normalize(self, text: str) -> str:
        """Return the normalised text.

        Args:
            text: Raw text extracted from a transcript file.

        Returns:
            Cleaned, whitespace-normalised string.
        """
        if not text:
            return ""

        text = self._CRLF_RE.sub("\n", text)
        text = self._CONTROL_RE.sub("", text)
        text = self._INLINE_WS_RE.sub(" ", text)

        # Strip trailing whitespace per line without touching line structure.
        lines = [line.rstrip() for line in text.splitlines()]
        text = "\n".join(lines)

        text = self._MULTI_BLANK_RE.sub("\n\n", text)
        return text.strip()


# ---------------------------------------------------------------------------
# File reader strategies
# ---------------------------------------------------------------------------


class FileReaderStrategy(ABC):
    """Abstract strategy for reading a single transcript file.

    Each concrete strategy handles exactly one file format.
    The strategy returns a tuple of (raw_text, metadata_dict).
    """

    @abstractmethod
    def read(self, path: Path) -> tuple[str, dict]:
        """Read the file and return its text content and metadata.

        Args:
            path: Resolved path to the file.

        Returns:
            A tuple of ``(raw_text, metadata)`` where ``raw_text`` is the
            unprocessed extracted content and ``metadata`` is a dict of
            format-specific properties.

        Raises:
            DocumentProcessingError: On any read or parse failure.
        """


class TxtFileReader(FileReaderStrategy):
    """Read a plain-text transcript file (.txt).

    Attempts UTF-8 decoding first, then falls back to latin-1 to handle
    transcripts exported from older Windows tools.

    Args:
        encodings: Ordered list of encodings to attempt.
    """

    _DEFAULT_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "latin-1")

    def __init__(self, encodings: tuple[str, ...] | None = None) -> None:
        self._encodings = encodings or self._DEFAULT_ENCODINGS

    def read(self, path: Path) -> tuple[str, dict]:
        """Read the .txt file and return (text, metadata).

        Raises:
            DocumentProcessingError: If the file cannot be decoded with
                                     any of the configured encodings.
        """
        last_exc: Exception | None = None

        for encoding in self._encodings:
            try:
                text = path.read_text(encoding=encoding)
                lines = text.splitlines()
                metadata = {
                    "encoding": encoding,
                    "line_count": len(lines),
                    "raw_char_count": len(text),
                }
                logger.debug(
                    "TxtFileReader: read %s (%d chars, encoding=%s)",
                    path.name,
                    len(text),
                    encoding,
                )
                return text, metadata

            except (UnicodeDecodeError, LookupError) as exc:
                last_exc = exc
                logger.debug(
                    "TxtFileReader: encoding %s failed for %s, trying next.",
                    encoding,
                    path.name,
                )
                continue

            except OSError as exc:
                raise DocumentProcessingError(
                    f"Cannot read file: {path.name}",
                    details={"path": str(path), "reason": str(exc)},
                ) from exc

        raise DocumentProcessingError(
            f"Could not decode '{path.name}' with any of the configured "
            f"encodings: {self._encodings}.",
            details={"path": str(path), "tried_encodings": list(self._encodings)},
        ) from last_exc


class PdfFileReader(FileReaderStrategy):
    """Read a PDF transcript file (.pdf) via FinancialDocumentLoader.

    Delegates all PDF parsing and OCR fallback logic to the existing
    ``FinancialDocumentLoader``, keeping this class thin.

    Args:
        document_loader: An instance of ``FinancialDocumentLoader``.
                         If ``None``, a default instance is created lazily.
    """

    def __init__(self, document_loader=None) -> None:
        self._loader = document_loader

    def _get_loader(self):
        """Return the loader, instantiating the default one lazily."""
        if self._loader is None:
            from app.rag.document_loader import FinancialDocumentLoader
            self._loader = FinancialDocumentLoader()
        return self._loader

    def read(self, path: Path) -> tuple[str, dict]:
        """Load the PDF and return (full_text, metadata).

        The full text is the page texts joined by a single newline so the
        transcript reads as a continuous document (form-feed characters
        from ``LoadedDocument`` are replaced with blank lines for readability).

        Raises:
            DocumentProcessingError: On any PDF parse failure (propagated
                                     from FinancialDocumentLoader).
        """
        loaded = self._get_loader().load(path)

        # Replace page form-feeds with a blank line for readable text flow.
        text = loaded.text.replace("\f", "\n\n")

        metadata = {
            **loaded.metadata,
            "page_count": loaded.page_count,
            "ocr_page_count": loaded.ocr_page_count,
            "used_ocr": loaded.used_ocr,
        }

        logger.debug(
            "PdfFileReader: read %s (%d pages, %d chars, ocr=%s)",
            path.name,
            loaded.page_count,
            len(text),
            loaded.used_ocr,
        )

        return text, metadata


# ---------------------------------------------------------------------------
# Load result summary
# ---------------------------------------------------------------------------


@dataclass
class LoadSummary:
    """Summary of a TranscriptLoader.load_folder() run.

    Attributes:
        total_files_found:    Files with a supported extension in the folder.
        loaded_count:         Files successfully loaded.
        failed_count:         Files that raised an error.
        skipped_count:        Files skipped (unsupported extension).
        failures:             Mapping of filename → error message for failures.
    """

    total_files_found: int = 0
    loaded_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    failures: dict[str, str] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        """Fraction of discovered files that loaded successfully."""
        if self.total_files_found == 0:
            return 0.0
        return round(self.loaded_count / self.total_files_found, 4)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class TranscriptLoader:
    """Load earnings call transcripts from a folder or a list of file paths.

    Orchestrates file discovery, format dispatch, text extraction,
    and whitespace normalisation.  Returns a list of
    :class:`TranscriptDocument` objects ready for chunking and embedding.

    Supported formats: ``.txt``, ``.pdf``.

    Args:
        normalizer:      Whitespace normaliser.  Defaults to
                         ``WhitespaceNormalizer()``.
        txt_reader:      Strategy for ``.txt`` files.  Defaults to
                         ``TxtFileReader()``.
        pdf_reader:      Strategy for ``.pdf`` files.  Defaults to
                         ``PdfFileReader()``.
        skip_on_error:   When ``True`` (default), a file that fails to
                         load is recorded in the ``LoadSummary`` and
                         skipped rather than aborting the entire run.
                         Set to ``False`` to raise immediately on the
                         first failure.
        min_text_length: Minimum character count after normalisation for a
                         document to be included in results.  Documents
                         shorter than this are treated as empty and skipped.

    Example::

        loader = TranscriptLoader()

        # Load all transcripts in a folder
        docs, summary = loader.load_folder("documents/transcripts/")
        print(f"Loaded {summary.loaded_count} transcripts.")

        # Load specific files
        docs, summary = loader.load_files(["Q1_2024.txt", "Q2_2024.pdf"])
    """

    def __init__(
        self,
        normalizer: WhitespaceNormalizer | None = None,
        txt_reader: FileReaderStrategy | None = None,
        pdf_reader: FileReaderStrategy | None = None,
        skip_on_error: bool = True,
        min_text_length: int = 10,
    ) -> None:
        self._normalizer = normalizer or WhitespaceNormalizer()
        self._skip_on_error = skip_on_error
        self._min_text_length = min_text_length

        # Map each extension to its reader strategy.
        self._readers: dict[str, FileReaderStrategy] = {
            ".txt": txt_reader or TxtFileReader(),
            ".pdf": pdf_reader or PdfFileReader(),
        }

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def load_folder(
        self,
        folder: str | Path,
        *,
        recursive: bool = False,
    ) -> tuple[list[TranscriptDocument], LoadSummary]:
        """Discover and load all supported transcript files in a folder.

        Args:
            folder:    Path to the directory containing transcripts.
            recursive: When ``True``, descend into sub-directories.

        Returns:
            A tuple of ``(documents, summary)`` where ``documents`` is a
            list of :class:`TranscriptDocument` objects sorted by filename,
            and ``summary`` is a :class:`LoadSummary` with run statistics.

        Raises:
            DocumentProcessingError: If ``folder`` does not exist or is not
                                     a directory.
        """
        folder_path = self._validate_folder(folder)
        paths = self._discover_files(folder_path, recursive=recursive)

        logger.info(
            "TranscriptLoader: found %d supported file(s) in '%s'.",
            len(paths),
            folder_path,
        )

        return self._load_paths(paths)

    def load_files(
        self,
        paths: list[str | Path],
    ) -> tuple[list[TranscriptDocument], LoadSummary]:
        """Load a specific list of transcript files.

        Args:
            paths: List of file paths to load.

        Returns:
            A tuple of ``(documents, summary)``.

        Raises:
            DocumentProcessingError: If any path is invalid and
                                     ``skip_on_error`` is ``False``.
        """
        resolved = [Path(p).resolve() for p in paths]
        return self._load_paths(resolved)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_paths(
        self, paths: list[Path]
    ) -> tuple[list[TranscriptDocument], LoadSummary]:
        """Core loop: load each path and collect results."""
        summary = LoadSummary(total_files_found=len(paths))
        documents: list[TranscriptDocument] = []

        for path in paths:
            ext = path.suffix.lower()

            if ext not in self._readers:
                logger.debug("Skipping unsupported file: %s", path.name)
                summary.skipped_count += 1
                continue

            try:
                doc = self._load_single(path)
                if doc is not None:
                    documents.append(doc)
                    summary.loaded_count += 1
                else:
                    # File loaded but produced no content — count as skipped.
                    summary.skipped_count += 1

            except DocumentProcessingError as exc:
                summary.failed_count += 1
                summary.failures[path.name] = exc.message
                logger.warning(
                    "Failed to load transcript '%s': %s",
                    path.name,
                    exc.message,
                )
                if not self._skip_on_error:
                    raise

            except Exception as exc:
                summary.failed_count += 1
                summary.failures[path.name] = str(exc)
                logger.exception("Unexpected error loading '%s'", path.name)
                if not self._skip_on_error:
                    raise DocumentProcessingError(
                        f"Unexpected error loading '{path.name}'.",
                        details={"path": str(path), "reason": str(exc)},
                    ) from exc

        # Return documents sorted alphabetically by filename for determinism.
        documents.sort(key=lambda d: d.filename.lower())

        logger.info(
            "TranscriptLoader complete: loaded=%d failed=%d skipped=%d",
            summary.loaded_count,
            summary.failed_count,
            summary.skipped_count,
        )

        return documents, summary

    def _load_single(self, path: Path) -> TranscriptDocument | None:
        """Load, normalise, and wrap a single transcript file.

        Returns:
            A :class:`TranscriptDocument`, or ``None`` if the normalised
            text is shorter than ``min_text_length``.

        Raises:
            DocumentProcessingError: Propagated from the reader strategy.
        """
        ext = path.suffix.lower()
        reader = self._readers[ext]

        raw_text, metadata = reader.read(path)
        normalised = self._normalizer.normalize(raw_text)

        if len(normalised) < self._min_text_length:
            logger.warning(
                "Transcript '%s' produced only %d chars after normalisation "
                "(min_text_length=%d) — skipping.",
                path.name,
                len(normalised),
                self._min_text_length,
            )
            return None

        return TranscriptDocument(
            text=normalised,
            filename=path.name,
            source_path=str(path),
            format=ext.lstrip("."),
            char_count=len(normalised),
            metadata=metadata,
        )

    def _validate_folder(self, folder: str | Path) -> Path:
        """Resolve and validate the folder path.

        Raises:
            DocumentProcessingError: If the path does not exist or is not a dir.
        """
        path = Path(folder).resolve()

        if not path.exists():
            raise DocumentProcessingError(
                f"Transcript folder not found: {folder}",
                details={"path": str(path)},
            )
        if not path.is_dir():
            raise DocumentProcessingError(
                f"Expected a directory, got a file: {folder}",
                details={"path": str(path)},
            )

        return path

    def _discover_files(
        self, folder: Path, *, recursive: bool
    ) -> list[Path]:
        """Return all files with a supported extension, sorted by name.

        Args:
            folder:    Validated directory path.
            recursive: Whether to descend into sub-directories.

        Returns:
            Sorted list of :class:`pathlib.Path` objects.
        """
        pattern = "**/*" if recursive else "*"
        all_files = [
            p for p in folder.glob(pattern)
            if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS
        ]
        return sorted(all_files, key=lambda p: p.name.lower())
