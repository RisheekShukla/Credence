"""One process-wide lock around every PyMuPDF use.

PyMuPDF (MuPDF) keeps global state and is not safe to drive from several
threads at once; the project has carried "PyMuPDF concurrency: deferred, use
sequential uploads" since Phase 3. Two pipelines now open PDFs in worker
threads: the document pipeline (app/extraction.py, behind every /documents
route) and the financial pipeline (app/findoc/ocr.py, OCR included). A gate in
front of only one of them would still let the other run alongside, so both
take this single lock for as long as they hold a document open.

The lock is reentrant so a holder may call another locked helper; it is held
per document (open → every page → close), never per page, because an open
document must not be touched while another thread uses the library. OCR of a
five-page scan therefore blocks other PDF work for a few seconds: bounded by
FINDOC_MAX_PAGES, visible in the response timings, and preferable to
corrupting the shared MuPDF context.

Scripts and tests that build PDFs in the main thread do not need it; only
code that can run in a worker thread alongside another request does.

What the lock is and is not: it prevents two PyMuPDF operations from
overlapping inside this process. It does not make PyMuPDF a supported
multithreaded library: the library is still entered from several different
threads over time (one per request), which its documentation does not promise
to support. The supported arrangement, a dedicated process for PDF work, is
deferred; until then this lock is the mitigation, and the single-worker rule
in app/main.py keeps it per process.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager

_LOCK = threading.RLock()
_depth = 0  # nesting depth of the current holder; written only while _LOCK is held


@contextmanager
def pymupdf_session() -> Iterator[None]:
    """Hold the global PyMuPDF lock for the block. Blocking; call from a thread."""
    global _depth
    with _LOCK:
        _depth += 1
        try:
            yield
        finally:
            _depth -= 1


def pymupdf_locked() -> bool:
    """True while some thread (this one included) holds the lock. Diagnostics and tests only."""
    return _depth > 0
