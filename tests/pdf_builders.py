"""In-memory PDF fixtures built with PyMuPDF (no binary files in the repo)."""

from collections.abc import Callable

import pymupdf

PageSpec = Callable[[pymupdf.Document], None]


def text_page(text: str, fontsize: float = 11) -> PageSpec:
    def add(doc: pymupdf.Document) -> None:
        page = doc.new_page()
        page.insert_textbox(page.rect + (72, 72, -72, -72), text, fontsize=fontsize)

    return add


def sectioned_page(*blocks: tuple[str, float]) -> PageSpec:
    """Stack text blocks top to bottom, each with its own font size."""

    def add(doc: pymupdf.Document) -> None:
        page = doc.new_page()
        y = 72.0
        for text, fontsize in blocks:
            rect = pymupdf.Rect(72, y, page.rect.width - 72, page.rect.height - 72)
            unused = page.insert_textbox(rect, text, fontsize=fontsize)
            if unused < 0:
                raise ValueError("block does not fit on the page")
            y += rect.height - unused + fontsize

    return add


def blank_page() -> PageSpec:
    def add(doc: pymupdf.Document) -> None:
        doc.new_page()

    return add


def scanned_page() -> PageSpec:
    """A page that is just a full-page raster image, like a scan."""

    def add(doc: pymupdf.Document) -> None:
        page = doc.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 260), False)
        pix.clear_with(220)
        page.insert_image(page.rect, pixmap=pix)

    return add


def build_pdf(*pages: PageSpec, user_password: str | None = None) -> bytes:
    doc = pymupdf.open()
    try:
        for add_page in pages:
            add_page(doc)
        if user_password:
            return doc.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=user_password,
                owner_pw=user_password + "-owner",
            )
        return doc.tobytes()
    finally:
        doc.close()
