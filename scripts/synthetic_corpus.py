"""Build the synthetic lending-policy corpus as PDFs and ingest it.

    python scripts/synthetic_corpus.py build                  # data/synthetic/corpus/*.txt -> pdf/*.pdf
    python scripts/synthetic_corpus.py ingest [--base-url URL] # POST each PDF to /documents/ingest

The PDFs are byte-deterministic (fixed /ID, no timestamps), so rebuilding
produces identical files and re-running `ingest` is a no-op: the server's
SHA-256 duplicate check answers created=false instead of storing a copy.

Source format (plain text): `# ` title, `## ` section heading, blank-line
separated paragraphs, `| a | b |` table rows. Fictional content only.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import httpx
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "synthetic" / "corpus"
PDF_DIR = CORPUS_DIR / "pdf"

TITLE_SIZE, HEADING_SIZE, BODY_SIZE, TABLE_SIZE = 18.0, 14.0, 10.0, 9.0
MARGIN = 72.0
FIXED_ID = "[<00000000000000000000000000000000><00000000000000000000000000000000>]"


def parse_blocks(text: str) -> list[tuple[str, float]]:
    """Split a source file into (text, font size) blocks in document order."""
    blocks: list[tuple[str, float]] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            table = all(line.startswith("|") for line in paragraph)
            body = "\n".join(line.strip("| ").replace(" | ", "  |  ") for line in paragraph) if table else " ".join(paragraph)
            blocks.append((body, TABLE_SIZE if table else BODY_SIZE))
            paragraph.clear()

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line:
            flush()
        elif line.startswith("# "):
            flush()
            blocks.append((line[2:], TITLE_SIZE))
        elif line.startswith("## "):
            flush()
            blocks.append((line[3:], HEADING_SIZE))
        else:
            paragraph.append(line)
    flush()
    return blocks


def render_pdf(blocks: list[tuple[str, float]]) -> bytes:
    """Flow blocks onto pages; a heading always stays with the block after it."""
    doc = pymupdf.open()
    page = doc.new_page()
    y = MARGIN

    def height_of(text: str, size: float) -> float:
        probe = pymupdf.open()
        p = probe.new_page()
        rect = pymupdf.Rect(MARGIN, 0, p.rect.width - MARGIN, 10_000)
        unused = p.insert_textbox(rect, text, fontsize=size)
        probe.close()
        return rect.height - unused + size * 0.6

    i = 0
    while i < len(blocks):
        text, size = blocks[i]
        needed = height_of(text, size)
        if size == HEADING_SIZE and i + 1 < len(blocks):
            needed += height_of(*blocks[i + 1])  # keep heading with its first paragraph
        if y + needed > page.rect.height - MARGIN and y > MARGIN:
            page = doc.new_page()
            y = MARGIN
        rect = pymupdf.Rect(MARGIN, y, page.rect.width - MARGIN, page.rect.height - MARGIN)
        unused = page.insert_textbox(rect, text, fontsize=size)
        if unused < 0:
            raise ValueError(f"block does not fit on one page: {text[:40]!r}")
        y += rect.height - unused + size * 0.6
        i += 1

    doc.set_metadata({})  # no creation/modification dates
    doc.xref_set_key(-1, "ID", FIXED_ID)
    data = doc.tobytes(deflate=True, no_new_id=True)
    doc.close()
    return data


def build() -> list[Path]:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for source in sorted(CORPUS_DIR.glob("*.txt")):
        pdf = render_pdf(parse_blocks(source.read_text(encoding="utf-8")))
        target = PDF_DIR / (source.stem + ".pdf")
        unchanged = target.exists() and target.read_bytes() == pdf
        if not unchanged:
            target.write_bytes(pdf)
        pages = pymupdf.open(stream=pdf).page_count
        print(f"{target.relative_to(ROOT)}  {len(pdf):>6} bytes  {pages} pages  sha256={hashlib.sha256(pdf).hexdigest()[:12]}"
              f"{'  (unchanged)' if unchanged else ''}")
        written.append(target)
    return written


def ingest(base_url: str) -> int:
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print("no PDFs found; run `build` first", file=sys.stderr)
        return 1
    with httpx.Client(base_url=base_url, timeout=300) as client:
        for pdf in pdfs:
            response = client.post("/documents/ingest", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
            if response.status_code != 200:
                print(f"{pdf.name}: HTTP {response.status_code} {response.text}", file=sys.stderr)
                return 1
            body = response.json()
            state = "created" if body["created"] else "already stored"
            print(f"{pdf.name}: {state}  document_id={body['document_id']}  chunks={body['chunk_count']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="render data/synthetic/corpus/*.txt to pdf/")
    ing = sub.add_parser("ingest", help="POST the PDFs to a running service")
    ing.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args(argv)
    if args.command == "build":
        build()
        return 0
    return ingest(args.base_url)


if __name__ == "__main__":
    sys.exit(main())
