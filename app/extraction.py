"""PDF text extraction with PyMuPDF. Framework-agnostic: bytes in, pages out."""

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import pymupdf

from app.config import OCR_IMAGE_COVERAGE_THRESHOLD, OCR_MIN_TEXT_CHARS
from app.errors import CorruptedPDFError, EncryptedPDFError
from app.pdf_lock import pymupdf_session

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class PageText:
    page_number: int  # 1-based, matches document order
    text: str
    needs_ocr: bool


@dataclass(frozen=True, slots=True)
class LayoutLine:
    """One visual line, located inside the unchanged PageText.text.

    Invariant: page.text[start:end] is exactly the line's (stripped) text.
    """

    start: int
    end: int
    font_size: float  # dominant size, weighted by non-whitespace characters
    block_index: int


@dataclass(frozen=True, slots=True)
class PageLayout:
    """Best-effort layout hints. Lines that could not be located are omitted;
    their text is still present in PageText.text."""

    page_number: int
    lines: tuple[LayoutLine, ...]


def extract_pages(data: bytes) -> list[PageText]:
    """Extract selectable text from every page, in document order."""
    return _map_pages(data, _extract_page)


def extract_pages_with_layout(data: bytes) -> list[tuple[PageText, PageLayout]]:
    """Same PageText as extract_pages, plus layout hints for chunking."""

    def both(page: pymupdf.Page) -> tuple[PageText, PageLayout]:
        page_text = _extract_page(page)
        return page_text, _extract_layout(page, page_text.text)

    return _map_pages(data, both)


def _map_pages(data: bytes, per_page: Callable[[pymupdf.Page], T]) -> list[T]:
    # The whole open → pages → close sequence runs under the process-wide PyMuPDF
    # lock (app/pdf_lock.py), shared with the financial OCR pipeline.
    with pymupdf_session():
        doc = _open_pdf(data)
        try:
            return [per_page(page) for page in doc]
        except (RuntimeError, ValueError) as exc:
            logger.warning("PDF page extraction failed: %s", exc)
            raise CorruptedPDFError("PDF content could not be read.") from exc
        finally:
            doc.close()


def _open_pdf(data: bytes) -> pymupdf.Document:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (RuntimeError, ValueError) as exc:  # FileDataError is a RuntimeError
        logger.info("Rejected unreadable PDF: %s", exc)
        raise CorruptedPDFError("PDF is corrupted or unreadable.") from exc

    if doc.needs_pass:
        doc.close()
        raise EncryptedPDFError("PDF is password-protected.")
    if doc.page_count == 0:
        doc.close()
        raise CorruptedPDFError("PDF contains no readable pages.")
    return doc


def _extract_page(page: pymupdf.Page) -> PageText:
    text = page.get_text("text").strip()
    return PageText(
        page_number=page.number + 1,
        text=text,
        needs_ocr=_needs_ocr(page, text),
    )


def _extract_layout(page: pymupdf.Page, page_text: str) -> PageLayout:
    """Locate each visual line of the page inside page_text, in order.

    Lines are matched by forward search, so offsets never overlap. A line that
    cannot be found (e.g. differing whitespace) is skipped rather than guessed.
    """
    lines: list[LayoutLine] = []
    cursor = 0
    content = page.get_text("dict")
    for block_index, block in enumerate(content.get("blocks", [])):
        if block.get("type") != 0:  # 0 = text block
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            needle = "".join(span.get("text", "") for span in spans).strip()
            if not needle:
                continue
            found = page_text.find(needle, cursor)
            if found < 0:
                continue
            font_size = _dominant_font_size(spans)
            if font_size is None:
                continue
            lines.append(LayoutLine(found, found + len(needle), font_size, block_index))
            cursor = found + len(needle)
    return PageLayout(page_number=page.number + 1, lines=tuple(lines))


def _dominant_font_size(spans: list[dict]) -> float | None:
    weights: Counter[float] = Counter()
    for span in spans:
        chars = sum(1 for ch in span.get("text", "") if not ch.isspace())
        if chars:
            weights[round(float(span.get("size", 0.0)) * 2) / 2] += chars
    if not weights:
        return None
    return max(weights.items(), key=lambda item: (item[1], -item[0]))[0]


def page_needs_ocr(page: pymupdf.Page, text: str) -> bool:
    """Public name of the OCR heuristic, shared with app/findoc/ocr.py (same rule for both pipelines)."""
    return _needs_ocr(page, text)


def _needs_ocr(page: pymupdf.Page, text: str) -> bool:
    """Preliminary flag: no selectable text, or little text on an image-heavy page.

    A short heading page (few chars, no big images) is NOT flagged; a scanned
    page (image covering most of the page, no/stray text) is.
    """
    char_count = sum(1 for ch in text if not ch.isspace())
    if char_count == 0:
        return True
    if char_count >= OCR_MIN_TEXT_CHARS:
        return False
    return _image_coverage(page) >= OCR_IMAGE_COVERAGE_THRESHOLD


def _image_coverage(page: pymupdf.Page) -> float:
    """Fraction of the page area covered by images (overlaps may overcount)."""
    page_rect = page.rect
    page_area = page_rect.width * page_rect.height
    if page_area <= 0:
        return 0.0
    covered = 0.0
    for info in page.get_image_info():
        clipped = pymupdf.Rect(info["bbox"]) & page_rect
        if not clipped.is_empty:
            covered += clipped.width * clipped.height
    return min(covered / page_area, 1.0)
