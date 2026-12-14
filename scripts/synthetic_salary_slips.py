"""Build the synthetic salary-slip fixtures (fictional employers and people only).

    python scripts/synthetic_salary_slips.py build        # specs.json -> pdf/<id>_native.pdf + pdf/<id>_scanned.pdf
    python scripts/synthetic_salary_slips.py check        # verify the PDFs on disk match the specs (byte-exact)

Every slip in data/synthetic/salary_slips/specs.json is rendered twice: a
native PDF (selectable text) and a scanned PDF (the same page rendered to a
200 DPI image and embedded as an image-only page, so OCR is genuinely
exercised). The specs are the ground truth for scripts/evaluate_salary_slips.py.
Rendering is byte-deterministic (fixed /ID, no timestamps), like the policy
corpus, so a rebuild changes nothing unless a spec changed.

Layouts: "table" = a two-column earnings | deductions table, "stacked" =
earnings block then deductions block. Number formats: "indian" (1,23,456.00)
or "western" (123,456.00). `omit` lists fields left off the slip; `print`
overrides a printed total (an inconsistent slip); `other_documents` are
non-salary documents (an invoice) the extractor must classify as other.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SLIPS_DIR = ROOT / "data" / "synthetic" / "salary_slips"
SPECS_FILE = SLIPS_DIR / "specs.json"
PDF_DIR = SLIPS_DIR / "pdf"
FIXED_ID = "<5a6c6172795f736c69705f6669787475726573>"
SCAN_DPI = 200
MARGIN = 54.0


def load_specs() -> dict:
    return json.loads(SPECS_FILE.read_text(encoding="utf-8"))


def specs_hash() -> str:
    return hashlib.sha256(SPECS_FILE.read_bytes()).hexdigest()


def fmt(amount: str, style: str) -> str:
    """'85000.00' → '85,000.00' (western) or Indian grouping '1,23,456.00'."""
    value = Decimal(amount)
    sign = "-" if value < 0 else ""
    integer, _, frac = f"{abs(value):.2f}".partition(".")
    if style == "western":
        grouped = f"{int(integer):,}"
    else:
        head, tail = integer[:-3], integer[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        grouped = ",".join(parts + [tail]) if parts else tail
    return f"{sign}{grouped}.{frac}"


def printed_total(spec: dict, key: str) -> str | None:
    """The total as printed: an override from `print`, else the true value."""
    if key in spec.get("omit", []):
        return None
    override = spec.get("print", {}).get(key)
    return override if override is not None else spec[key]


# --- rendering ---------------------------------------------------------------------------------------


def _text(page: pymupdf.Page, x: float, y: float, text: str, size: float = 10.0, bold: bool = False) -> None:
    page.insert_text((x, y), text, fontsize=size, fontname="hebo" if bold else "helv")


def _right(page: pymupdf.Page, x_right: float, y: float, text: str, size: float = 10.0, bold: bool = False) -> None:
    width = pymupdf.get_text_length(text, fontname="hebo" if bold else "helv", fontsize=size)
    _text(page, x_right - width, y, text, size, bold)


def render_slip(spec: dict) -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page()
    width = page.rect.width
    style, cur = spec["number_format"], spec["currency"]["printed"]
    omit = set(spec.get("omit", []))
    y = MARGIN + 10

    _text(page, MARGIN, y, spec["employer"], 15, True)
    y += 20
    _text(page, MARGIN, y, f"Salary Slip for {spec['period']['printed']}", 12, True)
    y += 26
    rows = [("Employee Name", spec["employee"])]
    if "employee_id" not in omit:
        rows.append(("Employee ID", spec["employee_id"]))
    rows += [("Designation", spec["designation"]), ("Pay Period", spec["period"]["printed"]), ("Currency", cur)]
    for label, value in rows:
        _text(page, MARGIN, y, f"{label}:", 10, True)
        _text(page, MARGIN + 110, y, value)
        y += 15
    y += 10

    earnings = [(label, fmt(amount, style)) for label, amount in spec["earnings"]]
    deductions = [(label, fmt(amount, style)) for label, amount in spec["deductions"]]
    gross, total, net = (printed_total(spec, k) for k in ("gross", "total_deductions", "net"))

    if spec["layout"] == "table":
        mid = width / 2
        _text(page, MARGIN, y, "EARNINGS", 10, True)
        _text(page, mid + 10, y, "DEDUCTIONS", 10, True)
        y += 16
        for i in range(max(len(earnings), len(deductions))):
            if i < len(earnings):
                _text(page, MARGIN, y, earnings[i][0])
                _right(page, mid - 20, y, earnings[i][1])
            if i < len(deductions):
                _text(page, mid + 10, y, deductions[i][0])
                _right(page, width - MARGIN, y, deductions[i][1])
            y += 15
        y += 6
        if gross is not None:
            _text(page, MARGIN, y, "Gross Salary", 10, True)
            _right(page, mid - 20, y, fmt(gross, style), 10, True)
        if total is not None:
            _text(page, mid + 10, y, "Total Deductions", 10, True)
            _right(page, width - MARGIN, y, fmt(total, style), 10, True)
        y += 24
    else:
        for title, items, total_label, total_value in (("EARNINGS", earnings, "Gross Salary", gross), ("DEDUCTIONS", deductions, "Total Deductions", total)):
            _text(page, MARGIN, y, title, 10, True)
            y += 16
            for label, amount in items:
                _text(page, MARGIN + 10, y, label)
                _right(page, MARGIN + 300, y, amount)
                y += 15
            if total_value is not None:
                _text(page, MARGIN, y, total_label, 10, True)
                _right(page, MARGIN + 300, y, fmt(total_value, style), 10, True)
            y += 24

    if net is not None:
        _text(page, MARGIN, y, "NET SALARY", 12, True)
        _right(page, (width / 2 - 20) if spec["layout"] == "table" else MARGIN + 300, y, f"{cur} {fmt(net, style)}", 12, True)
        y += 22
    for line in spec.get("footer", []):
        _text(page, MARGIN, y, line, 8)
        y += 12
    if spec.get("second_page"):
        page2 = doc.new_page()
        yy = MARGIN + 10
        _text(page2, MARGIN, yy, "Notes", 12, True)
        yy += 18
        for line in spec["second_page"]:
            _text(page2, MARGIN, yy, line, 9)
            yy += 13
    return doc


def render_other(spec: dict) -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page()
    y = MARGIN + 10
    for text, size, bold in spec["lines"]:
        _text(page, MARGIN, y, text, size, bold)
        y += size * 1.6
    return doc


def finalize(doc: pymupdf.Document) -> bytes:
    doc.set_metadata({})
    doc.xref_set_key(-1, "ID", FIXED_ID)
    data = doc.tobytes(deflate=True, no_new_id=True)
    doc.close()
    return data


def scanned(native_pdf: bytes) -> bytes:
    """Every page rendered to an image and embedded on a blank page: no selectable text."""
    src = pymupdf.open(stream=native_pdf, filetype="pdf")
    out = pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=SCAN_DPI, colorspace=pymupdf.csGRAY)
        target = out.new_page(width=page.rect.width, height=page.rect.height)
        target.insert_image(target.rect, pixmap=pix)
    src.close()
    return finalize(out)


def build_all() -> dict[str, bytes]:
    specs = load_specs()
    files: dict[str, bytes] = {}
    for spec in specs["slips"]:
        native = finalize(render_slip(spec))
        files[f"{spec['id']}_native.pdf"] = native
        files[f"{spec['id']}_scanned.pdf"] = scanned(native)
    for spec in specs.get("other_documents", []):
        native = finalize(render_other(spec))
        files[f"{spec['id']}_native.pdf"] = native
        files[f"{spec['id']}_scanned.pdf"] = scanned(native)
    return files


def build() -> int:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in build_all().items():
        (PDF_DIR / name).write_bytes(data)
        print(f"wrote {name} ({len(data)} bytes)")
    return 0


def check() -> int:
    bad = 0
    for name, data in build_all().items():
        path = PDF_DIR / name
        if not path.is_file() or path.read_bytes() != data:
            print(f"MISMATCH {name}")
            bad += 1
    print("all PDFs match the specs" if not bad else f"{bad} file(s) differ: run build")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "check"])
    args = parser.parse_args(argv)
    return build() if args.command == "build" else check()


if __name__ == "__main__":
    raise SystemExit(main())
