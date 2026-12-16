"""Shared helpers for the bank-statement tests: the committed synthetic fixtures
read into reconstructed lines (native text, no OCR) and their specs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf

from app.findoc.layout import Line, reconstruct
from app.findoc.ocr import Word

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "data" / "synthetic" / "bank_statements" / "pdf"
SPECS = json.loads((ROOT / "data" / "synthetic" / "bank_statements" / "specs.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT / "scripts"))


def spec(pid: str) -> dict:
    return next(s for s in SPECS["statements"] + SPECS.get("other_documents", []) if s["id"] == pid)


def pdf_bytes(pid: str, variant: str = "native") -> bytes:
    return (FIXTURES / f"{pid}_{variant}.pdf").read_bytes()


def read_fixture(pid: str) -> tuple[list[list[Line]], list[float]]:
    doc = pymupdf.open(stream=pdf_bytes(pid), filetype="pdf")
    pages, widths = [], []
    for page in doc:
        words = tuple(Word(w[0], w[1], w[2], w[3], w[4]) for w in page.get_text("words"))
        pages.append(reconstruct(page.number + 1, words))
        widths.append(float(page.rect.width))
    doc.close()
    return pages, widths


def lines_by_text(pages: list[list[Line]]) -> dict[str, str]:
    """ref → text for every line, to cite lines by content in scripted model answers."""
    return {line.ref: line.text for lines in pages for line in lines}


def ref_containing(pages: list[list[Line]], *parts: str) -> str:
    return next(line.ref for lines in pages for line in lines if all(p in line.text for p in parts))
