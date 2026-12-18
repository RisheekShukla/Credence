"""Page words for the financial pipeline: native text where the page has it,
OCR where it does not. Bytes in, words with bounding boxes out.

OCR uses the Tesseract engine bundled in the PyMuPDF wheel
(`Page.get_textpage_ocr`): no external binary, only a tessdata folder with
`<language>.traineddata`. The OCR text page is in page coordinates, so native
and OCR words share one coordinate space and one row reconstruction.

Every call holds the process-wide PyMuPDF lock (app/pdf_lock.py) from open to
close, like the document pipeline. The decision whether a page needs OCR is the
document pipeline's own heuristic (`page_needs_ocr`), so both pipelines agree on
what a "scanned page" is. Whether OCR is available is decided BEFORE any page
is rendered: a document that needs OCR on a service without tessdata fails at
once with 503 ocr_unavailable instead of after some pages of work."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

import pymupdf

from app import config
from app.errors import CorruptedPDFError, OCRFailedError, OCRUnavailableError, PageTooLargeError, TooManyPagesError
from app.extraction import _open_pdf, page_needs_ocr
from app.pdf_lock import pymupdf_session

logger = logging.getLogger(__name__)

PageSource = Literal["native", "ocr"]


@dataclass(frozen=True)
class OCRConfig:
    tessdata: str
    language: str
    dpi: int


@dataclass(frozen=True)
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def y_centre(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass(frozen=True)
class PageWords:
    page_number: int
    source: PageSource
    words: tuple[Word, ...]
    native_chars: int
    """Non-whitespace characters of selectable text (0 on a pure scan)."""
    ocr_ms: float | None
    """OCR time for this page; None for a native page."""


def load_ocr_if_configured() -> OCRConfig | None:
    """The app's default loader. Unset → None (no OCR, the service starts). A
    configured folder without the language file is a configuration error and
    stops the startup, like an unknown LLM provider."""
    from app.db import load_dotenv  # local: keeps this module free of psycopg at import

    load_dotenv()
    folder = os.environ.get(config.OCR_TESSDATA_PATH_ENV, "").strip() or os.environ.get(config.OCR_TESSDATA_FALLBACK_ENV, "").strip()
    if not folder:
        return None
    language = config.OCR_LANGUAGE
    trained = Path(folder) / f"{language}.traineddata"
    if not trained.is_file():
        raise ValueError(f"{config.OCR_TESSDATA_PATH_ENV} points at {folder!r} but {trained.name} is not there")
    return OCRConfig(tessdata=str(Path(folder).resolve()), language=language, dpi=config.OCR_DPI)


@dataclass(frozen=True)
class Inspection:
    """What a document needs, decided in one lock hold without rendering anything."""

    page_count: int
    needs_ocr: tuple[bool, ...]
    widths: tuple[float, ...] = ()
    """Page widths in points (the table parser needs the right edge of the last column)."""

    @property
    def ocr_pages(self) -> int:
        return sum(self.needs_ocr)


def inspect(data: bytes, max_pages: int, max_ocr_pages: int | None = None, ocr: OCRConfig | None = None) -> Inspection:
    """Page count, per-page OCR need and the pixel limit, in one short lock hold;
    the bank-statement reader calls this once and then reads in page batches.
    Raises TooManyPagesError, PageTooLargeError, TooManyOCRPagesError, and
    OCRUnavailableError when OCR is needed and `ocr` is None."""
    from app.errors import TooManyOCRPagesError

    with pymupdf_session():
        doc = _open_pdf(data)
        try:
            if doc.page_count > max_pages:
                raise TooManyPagesError(f"PDF has {doc.page_count} pages; this endpoint accepts at most {max_pages}.")
            try:
                pages = list(doc)
                needs = [page_needs_ocr(page, page.get_text("text").strip()) for page in pages]
            except (RuntimeError, ValueError) as exc:
                logger.warning("PDF page inspection failed: %s", exc)
                raise CorruptedPDFError("PDF content could not be read.") from exc
            dpi = ocr.dpi if ocr else config.OCR_DPI
            for page, need in zip(pages, needs):
                if need and render_pixels(page, dpi) > config.OCR_MAX_PIXELS:
                    raise PageTooLargeError(f"Page {page.number + 1} would render to {render_pixels(page, dpi):,} pixels at {dpi} DPI; "
                                            f"the limit is {config.OCR_MAX_PIXELS:,}.")
            if max_ocr_pages is not None and sum(needs) > max_ocr_pages:
                raise TooManyOCRPagesError(f"{sum(needs)} page(s) need OCR; this endpoint accepts at most {max_ocr_pages} scanned pages per request.")
            if any(needs) and ocr is None:
                scanned = [str(i + 1) for i, n in enumerate(needs) if n]
                raise OCRUnavailableError(f"Page(s) {', '.join(scanned)} need OCR, which is not configured on this service.")
            return Inspection(doc.page_count, tuple(needs), tuple(float(p.rect.width) for p in pages))
        finally:
            doc.close()


def read_pages_range(data: bytes, ocr: OCRConfig | None, first: int, last: int) -> list[PageWords]:
    """Pages `first`..`last` (1-based, inclusive) in one lock hold, after `inspect`
    has already validated the document: no caps are re-checked here. Lets a long
    document be read in batches so the global lock is released between them."""
    with pymupdf_session():
        doc = _open_pdf(data)
        try:
            out: list[PageWords] = []
            for number in range(first, min(last, doc.page_count) + 1):
                page = doc[number - 1]
                try:
                    text = page.get_text("text").strip()
                    need = page_needs_ocr(page, text)
                except (RuntimeError, ValueError) as exc:
                    logger.warning("PDF page inspection failed: %s", exc)
                    raise CorruptedPDFError("PDF content could not be read.") from exc
                out.append(_read_page(page, text, need, ocr))
            return out
        finally:
            doc.close()


def _read_page(page: pymupdf.Page, text: str, need: bool, ocr: OCRConfig | None) -> PageWords:
    number = page.number + 1
    native_chars = sum(1 for ch in text if not ch.isspace())
    if need:
        if ocr is None:
            raise OCRUnavailableError(f"Page(s) {number} need OCR, which is not configured on this service.")
        started = perf_counter()
        try:
            textpage = page.get_textpage_ocr(language=ocr.language, dpi=ocr.dpi, full=True, tessdata=ocr.tessdata)
            raw = page.get_text("words", textpage=textpage)
        except (RuntimeError, ValueError) as exc:
            logger.warning("OCR failed on page %d: %s", number, exc)
            raise OCRFailedError(f"OCR failed on page {number}.") from exc
        return PageWords(number, "ocr", _words(raw), native_chars, (perf_counter() - started) * 1000)
    try:
        raw = page.get_text("words")
    except (RuntimeError, ValueError) as exc:
        logger.warning("PDF word extraction failed on page %d: %s", number, exc)
        raise CorruptedPDFError("PDF content could not be read.") from exc
    return PageWords(number, "native", _words(raw), native_chars, None)


def read_pages(data: bytes, ocr: OCRConfig | None, max_pages: int = config.FINDOC_MAX_PAGES) -> list[PageWords]:
    """Words of every page, native or OCR. Raises TooManyPagesError,
    OCRUnavailableError (before any OCR work), OCRFailedError (page named),
    PageTooLargeError (a page needing OCR over OCR_MAX_PIXELS, checked before
    availability and before any rendering), and the document pipeline's
    CorruptedPDFError / EncryptedPDFError."""
    with pymupdf_session():
        doc = _open_pdf(data)
        try:
            if doc.page_count > max_pages:
                raise TooManyPagesError(f"PDF has {doc.page_count} pages; this endpoint accepts at most {max_pages}.")
            try:
                pages = list(doc)
                texts = [page.get_text("text").strip() for page in pages]
                needs = [page_needs_ocr(page, text) for page, text in zip(pages, texts)]
            except (RuntimeError, ValueError) as exc:
                logger.warning("PDF page inspection failed: %s", exc)
                raise CorruptedPDFError("PDF content could not be read.") from exc
            dpi = ocr.dpi if ocr else config.OCR_DPI
            for page, need in zip(pages, needs):
                if need and render_pixels(page, dpi) > config.OCR_MAX_PIXELS:
                    raise PageTooLargeError(f"Page {page.number + 1} would render to {render_pixels(page, dpi):,} pixels at {dpi} DPI; "
                                            f"the limit is {config.OCR_MAX_PIXELS:,}.")
            if any(needs) and ocr is None:
                scanned = [str(i + 1) for i, n in enumerate(needs) if n]
                raise OCRUnavailableError(f"Page(s) {', '.join(scanned)} need OCR, which is not configured on this service.")
            out: list[PageWords] = []
            for page, text, need in zip(pages, texts, needs):
                number = page.number + 1
                native_chars = sum(1 for ch in text if not ch.isspace())
                if need:
                    assert ocr is not None
                    started = perf_counter()
                    try:
                        textpage = page.get_textpage_ocr(language=ocr.language, dpi=ocr.dpi, full=True, tessdata=ocr.tessdata)
                        raw = page.get_text("words", textpage=textpage)
                    except (RuntimeError, ValueError) as exc:
                        logger.warning("OCR failed on page %d: %s", number, exc)
                        raise OCRFailedError(f"OCR failed on page {number}.") from exc
                    out.append(PageWords(number, "ocr", _words(raw), native_chars, (perf_counter() - started) * 1000))
                else:
                    try:
                        raw = page.get_text("words")
                    except (RuntimeError, ValueError) as exc:
                        logger.warning("PDF word extraction failed on page %d: %s", number, exc)
                        raise CorruptedPDFError("PDF content could not be read.") from exc
                    out.append(PageWords(number, "native", _words(raw), native_chars, None))
            return out
        finally:
            doc.close()


def render_pixels(page: pymupdf.Page, dpi: int) -> int:
    """Pixels of the raster OCR would need: declared page size (points, 72 per inch) at `dpi`."""
    rect = page.rect
    return int(rect.width / 72 * dpi) * int(rect.height / 72 * dpi)


def _words(raw: list) -> tuple[Word, ...]:
    # PyMuPDF "words": (x0, y0, x1, y1, text, block_no, line_no, word_no)
    return tuple(Word(float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4])) for w in raw if str(w[4]).strip())
