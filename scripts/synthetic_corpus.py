"""Build the synthetic lending-policy corpus as PDFs, ingest it, or reset it.

    python scripts/synthetic_corpus.py build                   # data/synthetic/corpus/*.txt -> pdf/*.pdf
    python scripts/synthetic_corpus.py ingest [--base-url URL] # POST each PDF to /documents/ingest
    python scripts/synthetic_corpus.py reset [--delete]        # remove the stored corpus documents (dry run by default)

The PDFs are byte-deterministic (fixed /ID, no timestamps), so rebuilding
produces identical files and re-running `ingest` is a no-op: the server's
SHA-256 duplicate check answers created=false instead of storing a copy.

That same check means a changed chunking algorithm never re-chunks a stored
PDF by itself. `reset` deletes the stored rows for exactly the eight corpus
PDFs, found by the SHA-256 of the local files (never by name or id), so the
next `ingest` stores them afresh. It connects with DATABASE_URL like the app
does, shows what it would delete, and deletes nothing without --delete. Other
documents in the database are never touched.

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
sys.path.insert(0, str(ROOT))

CORPUS_DIR = ROOT / "data" / "synthetic" / "corpus"
PDF_DIR = CORPUS_DIR / "pdf"
EXPECTED_DOCUMENTS = 8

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
            print(f"{pdf.name}: {state}  document_id={body['document_id']}  chunks={body['chunk_count']}  chunker v{body['chunker_version']}")
    return 0


def local_corpus_sha256s() -> dict[str, str]:
    """sha256 -> filename for the PDFs on disk; refuses anything but the expected eight."""
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if len(pdfs) != EXPECTED_DOCUMENTS:
        raise SystemExit(f"error: expected {EXPECTED_DOCUMENTS} corpus PDFs in {PDF_DIR}, found {len(pdfs)}; run `build` first")
    return {hashlib.sha256(p.read_bytes()).hexdigest(): p.name for p in pdfs}


def reset(delete: bool) -> int:
    """Delete the stored corpus documents, matched by the SHA-256 of the local
    PDFs. Dry run unless `delete`. Refuses to delete unless every matched row
    is one of the eight corpus hashes (guaranteed by the WHERE clause) and the
    match is complete (all eight present), so a partial or unexpected state is
    reported instead of acted on. One transaction; chunks cascade."""
    import psycopg
    from psycopg.rows import dict_row

    from app.db import database_url
    from app.repository import delete_documents_by_sha256s, find_documents_by_sha256s

    by_sha = local_corpus_sha256s()
    with psycopg.connect(database_url(), row_factory=dict_row) as conn:
        found = find_documents_by_sha256s(conn, list(by_sha))
        unexpected = [d for d in found if d.sha256 not in by_sha]
        if unexpected:  # cannot happen with the WHERE clause; checked anyway before any delete
            raise SystemExit(f"error: query returned documents outside the corpus hashes: {[str(d.id) for d in unexpected]}")
        print(f"stored corpus documents matched by sha256: {len(found)} of {EXPECTED_DOCUMENTS}")
        for d in found:
            print(f"  {by_sha[d.sha256]:<40} id={d.id}  chunks={d.chunk_count}  chunker v{d.chunker_version}  sha256={d.sha256[:12]}")
        if not found:
            print("nothing to delete")
            return 0
        if len(found) != EXPECTED_DOCUMENTS:
            print(f"error: refusing to delete a partial corpus ({len(found)} of {EXPECTED_DOCUMENTS}); "
                  "inspect the database, or ingest the missing documents first", file=sys.stderr)
            return 1
        if not delete:
            print("dry run: nothing deleted. Re-run with --delete to remove these rows (chunks cascade).")
            return 0
        # The SELECT above opened the transaction; the DELETE runs in it and the
        # connection commits on clean exit, so a raise here rolls everything back.
        deleted = delete_documents_by_sha256s(conn, list(by_sha))
        if sorted(d.sha256 for d in deleted) != sorted(d.sha256 for d in found):
            raise SystemExit(f"error: DELETE matched {len(deleted)} rows but the SELECT found {len(found)}; rolled back")
        conn.commit()
        print(f"deleted {len(deleted)} documents and their chunks in one transaction")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="render data/synthetic/corpus/*.txt to pdf/")
    ing = sub.add_parser("ingest", help="POST the PDFs to a running service")
    ing.add_argument("--base-url", default="http://127.0.0.1:8000")
    rst = sub.add_parser("reset", help="delete the stored corpus documents (matched by sha256; dry run by default)")
    rst.add_argument("--delete", action="store_true", help="actually delete; without it only report what would go")
    args = parser.parse_args(argv)
    if args.command == "build":
        build()
        return 0
    if args.command == "reset":
        return reset(args.delete)
    return ingest(args.base_url)


if __name__ == "__main__":
    sys.exit(main())
