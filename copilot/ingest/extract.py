"""Turn an uploaded file into text, page by page.

Page by page rather than one long string, because the page number is what
an answer cites later. Flattening the document first and trying to work out
the page afterwards means guessing, and a guessed citation is worse than
none -- a reviewer who opens page 4 and finds nothing stops trusting every
other number in the answer.

Plain text and Markdown have no pages, so their page number is None and a
citation falls back to the filename alone. Inventing "page 1" for a 40KB
Markdown file would be a lie told for the sake of a tidy data model.
"""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


class UnsupportedFile(ValueError):
    """The file is not a type we can read."""


class ExtractionFailed(RuntimeError):
    """The file is the right type but could not be read."""


@dataclass(frozen=True)
class Page:
    """One unit of a document. `number` is 1-based, or None for flat text."""

    number: int | None
    text: str


def extract(path: Path) -> list[Page]:
    """Read a file into pages, skipping any that hold no text."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UnsupportedFile(
            f"{suffix or 'that file type'} is not supported. "
            f"Upload a PDF, .txt or .md file."
        )
    if suffix == ".pdf":
        return _extract_pdf(path)
    return _extract_text(path)


def _extract_pdf(path: Path) -> list[Page]:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            # An empty password unlocks most "protected" PDFs. If it does
            # not, say so plainly rather than returning zero pages and
            # letting it look like an empty document.
            if not reader.decrypt(""):
                raise ExtractionFailed(
                    "This PDF is password protected. Remove the password and "
                    "upload it again."
                )
        pages = [
            Page(number=i, text=(page.extract_text() or "").strip())
            for i, page in enumerate(reader.pages, start=1)
        ]
    except ExtractionFailed:
        raise
    except (PdfReadError, OSError, ValueError) as exc:
        raise ExtractionFailed(f"Could not read this PDF: {exc}") from exc

    kept = [p for p in pages if p.text]
    if not kept:
        # Almost always a scan. We do not OCR, so saying so is more useful
        # than storing a document with no searchable content.
        raise ExtractionFailed(
            f"No text found in {len(pages)} page(s). If this is a scanned "
            f"document it needs OCR first, which this app does not do."
        )
    return kept


def _extract_text(path: Path) -> list[Page]:
    try:
        # errors="replace" so one bad byte in an otherwise fine file does
        # not lose the whole upload.
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        raise ExtractionFailed(f"Could not read this file: {exc}") from exc

    if not text:
        raise ExtractionFailed("The file is empty.")
    return [Page(number=None, text=text)]
