"""Layout reconstruction (app/findoc/layout.py) and the page reader on native
PDFs (app/findoc/ocr.py), offline: row clustering scaled by word height,
column gaps, ordering, line references, the page cap, and the global PyMuPDF
lock shared with the document pipeline."""

import threading

import pytest

from app import extraction, pdf_lock
from app.errors import OCRUnavailableError, PageTooLargeError, TooManyPagesError
from app.findoc.layout import COLUMN_SEPARATOR, Line, line_ref, parse_line_ref, reconstruct, render_lines
from app.findoc.ocr import Word, read_pages
from tests.pdf_builders import blank_page, build_pdf, scanned_page, text_page


def w(text: str, x0: float, y0: float, width: float = 20.0, height: float = 10.0) -> Word:
    return Word(x0, y0, x0 + width, y0 + height, text)


def test_rows_are_clustered_by_centre_with_a_tolerance_scaled_to_word_height() -> None:
    # Two rows 12 pt apart with 10 pt words: tolerance 5, so the 2 pt jitter inside a row is absorbed.
    words = [w("Basic", 10, 100), w("Salary", 40, 102), w("50,000.00", 200, 101), w("HRA", 10, 112), w("25,000.00", 200, 113)]
    lines = reconstruct(1, words)
    assert [l.text for l in lines] == ["Basic Salary" + COLUMN_SEPARATOR + "50,000.00", "HRA" + COLUMN_SEPARATOR + "25,000.00"]
    assert [l.ref for l in lines] == ["p1:L1", "p1:L2"] and lines[0].y < lines[1].y
    # Bigger type: the same 12 pt offset is within tolerance of 40 pt words (one row).
    big = [w("Title", 10, 100, 60, 40), w("Here", 80, 112, 60, 40)]
    assert [l.text for l in reconstruct(1, big)] == ["Title Here"]


def test_words_are_ordered_left_to_right_and_only_wide_gaps_become_columns() -> None:
    words = [w("c", 100, 50), w("a", 10, 50), w("b", 32, 50)]  # gaps 2 and 48 with 10 pt words: threshold 20
    assert reconstruct(2, words)[0].text == "a b" + COLUMN_SEPARATOR + "c"
    assert reconstruct(2, []) == []


def test_line_refs_round_trip_and_rendering() -> None:
    assert line_ref(3, 12) == "p3:L12" and parse_line_ref(" p3:L12 ") == (3, 12)
    assert parse_line_ref("E1") is None and parse_line_ref(None) is None and parse_line_ref("p1:L") is None
    assert render_lines([Line(1, 1, "a | b", 10.0), Line(1, 2, "c", 20.0)]) == "p1:L1: a | b\np1:L2: c"


def test_native_pages_are_read_without_ocr_and_scanned_pages_need_it() -> None:
    pdf = build_pdf(text_page("Employee Name: Priya Raman\nGross Salary 85,000.00"), text_page("Notes"))
    pages = read_pages(pdf, None)
    assert [(p.page_number, p.source, p.ocr_ms) for p in pages] == [(1, "native", None), (2, "native", None)]
    assert pages[0].native_chars > 0 and [w.text for w in pages[1].words] == ["Notes"]
    # A blank page has no text at all, which the shared heuristic treats as "needs OCR" (same rule as /documents/extract).
    with pytest.raises(OCRUnavailableError, match=r"Page\(s\) 1 need OCR"):
        read_pages(build_pdf(blank_page()), None)
    text = render_lines(reconstruct(1, pages[0].words))
    assert "Employee Name: Priya Raman" in text and "Gross Salary 85,000.00" in text

    # A scanned page with no OCR configured fails before any work, naming the page.
    with pytest.raises(OCRUnavailableError, match=r"Page\(s\) 2 need OCR"):
        read_pages(build_pdf(text_page("native"), scanned_page()), None)
    with pytest.raises(TooManyPagesError, match="accepts at most 2"):
        read_pages(build_pdf(*[text_page("x")] * 3), None, max_pages=2)


def test_a_page_that_would_render_too_large_is_refused_before_availability_or_rendering() -> None:
    import pymupdf

    from app.config import OCR_DPI, OCR_MAX_PIXELS
    from app.findoc.ocr import OCRConfig, render_pixels

    doc = pymupdf.open()
    doc.new_page(width=14400, height=14400)  # 200 x 200 inches, blank: needs OCR by the shared rule
    huge = doc.tobytes()
    doc.close()
    with pymupdf.open(stream=huge, filetype="pdf") as d:
        assert render_pixels(d[0], OCR_DPI) == 60000 * 60000 > OCR_MAX_PIXELS
        a4 = pymupdf.open()
        assert render_pixels(a4.new_page(), OCR_DPI) < OCR_MAX_PIXELS  # 595 x 842 pt -> ~8.7 MP
        a4.close()
    with pytest.raises(PageTooLargeError, match="Page 1 would render to 3,600,000,000 pixels"):
        read_pages(huge, None)  # before the "OCR not configured" answer
    with pytest.raises(PageTooLargeError):
        read_pages(huge, OCRConfig("/nowhere", "eng", 300))  # and before any rendering with OCR "configured"
    # A native page of that size is fine: nothing is rasterized.
    doc = pymupdf.open()
    big = doc.new_page(width=14400, height=14400)
    big.insert_text((100, 100), "Gross Salary 85,000.00 and enough text to not look like a scan at all", fontsize=12)
    native_huge = doc.tobytes()
    doc.close()
    assert read_pages(native_huge, None)[0].source == "native"


def test_both_pipelines_hold_the_same_global_pymupdf_lock(monkeypatch) -> None:
    """A thread inside the document pipeline's page loop and a thread inside the
    financial reader both see the lock held; neither can enter while the other
    holds it."""
    pdf = build_pdf(text_page("hello"))
    seen: dict[str, bool] = {}

    original = extraction._extract_page

    def spy(page):
        seen["documents"] = pdf_lock.pymupdf_locked()
        return original(page)

    monkeypatch.setattr(extraction, "_extract_page", spy)
    extraction.extract_pages(pdf)
    assert seen["documents"] is True

    original_needs = extraction.page_needs_ocr

    def spy_needs(page, text):
        seen["financial"] = pdf_lock.pymupdf_locked()
        return original_needs(page, text)

    monkeypatch.setattr("app.findoc.ocr.page_needs_ocr", spy_needs)
    read_pages(pdf, None)
    assert seen["financial"] is True
    assert pdf_lock.pymupdf_locked() is False  # released after both

    # Exclusion: while one thread holds the lock, the other pipeline's read waits.
    entered = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def holder():
        with pdf_lock.pymupdf_session():
            entered.set()
            release.wait(5)

    def reader():
        read_pages(pdf, None)
        done.set()

    t1 = threading.Thread(target=holder)
    t1.start()
    assert entered.wait(5)
    t2 = threading.Thread(target=reader)
    t2.start()
    assert not done.wait(0.3)  # blocked behind the holder
    release.set()
    assert done.wait(5)
    t1.join(5)
    t2.join(5)
