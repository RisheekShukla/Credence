"""Build the synthetic bank-statement fixtures (fictional bank, people and merchants only).

    python scripts/synthetic_bank_statements.py build        # specs.json -> pdf/<id>_native.pdf (+ _scanned.pdf for short statements)
    python scripts/synthetic_bank_statements.py check        # verify the PDFs on disk match the specs (byte-exact)

Every statement in data/synthetic/bank_statements/specs.json lists its inputs
(opening balance, dated transactions with a signed amount); the running and
closing balances are COMPUTED here, so the same function (`expected`) is the
ground truth for scripts/evaluate_bank_statements.py. Faults are planted
explicitly: `print_balance` overrides a printed running balance (inconsistent
statement), `corrupt` replaces one printed cell (an unreadable amount),
`drop_date` blanks a row's date cell (a lost row), `omit_opening` leaves the
opening balance off, `extra_lines` adds continuation lines. `generate` builds
a long statement deterministically from a seed (scale test). Scanned variants
(200 DPI raster, no text) are built for statements up to `SCAN_MAX_PAGES`.
Rendering is byte-deterministic (fixed /ID, no timestamps).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STATEMENTS_DIR = ROOT / "data" / "synthetic" / "bank_statements"
SPECS_FILE = STATEMENTS_DIR / "specs.json"
PDF_DIR = STATEMENTS_DIR / "pdf"
FIXED_ID = "<62616e6b5f73746174656d656e745f66697874757265733e>"
SCAN_DPI = 200
SCAN_MAX_PAGES = 3
MARGIN = 40.0
ROW_HEIGHT = 14.0
FONT = 9.0

DATE_FORMATS = {"dmy_text": "%d %b %Y", "dmy_numeric": "%d/%m/%Y", "ymd": "%Y-%m-%d", "dmy_two_digit_year": "%d/%m/%y", "mdy_numeric": "%m/%d/%Y"}

# description → category (fictional merchants and people); the classification truth for the evaluation
POOL: list[tuple[str, str, str]] = [
    ("NEFT CR/MERIDIAN TEXTILES PVT LTD/SALARY", "credit", "salary"),
    ("UPI/DR/4123388/Rajesh Kirana Store", "debit", "purchase"),
    ("ATM WDL/MUM-ANDHERI-04/CASH", "debit", "cash_withdrawal"),
    ("EMI/HOME LOAN/A-4471", "debit", "loan_emi"),
    ("RENT/UPI/Suresh Nair", "debit", "rent"),
    ("IMPS/CR/Ananya Iyer/gift", "credit", "transfer_in"),
    ("ELECTRICITY BILL/CITY POWER UTILITY", "debit", "utilities"),
    ("INTEREST CREDIT/SAVINGS", "credit", "interest"),
    ("SMS ALERT CHARGES", "debit", "bank_charge"),
    ("CARD PMT/VISA XX4411", "debit", "card_payment"),
    ("UPI/DR/QuickBite Foods 8812", "debit", "purchase"),
    ("MUTUAL FUND SIP/NORTHSTAR AMC", "debit", "investment"),
    ("INSURANCE PREMIUM/SURAKSHA LIFE", "debit", "insurance"),
    ("UPI/CR/Refund/QuickBite Foods", "credit", "refund"),
    ("IMPS/DR/Vikram Shah/loan repay", "debit", "transfer_out"),
    ("CASH DEPOSIT/BRANCH ANDHERI", "credit", "cash_deposit"),
    ("GST PAYMENT/CBIC", "debit", "tax"),
    ("MOBILE RECHARGE/AIRWAVE TELECOM", "debit", "utilities"),
]
AMOUNTS = {"salary": (85000, 85000), "purchase": (120, 4800), "cash_withdrawal": (2000, 10000), "loan_emi": (18450, 18450), "rent": (22000, 22000),
           "transfer_in": (500, 15000), "utilities": (300, 2600), "interest": (210, 980), "bank_charge": (15, 59), "card_payment": (3000, 22000),
           "investment": (5000, 5000), "insurance": (2400, 2400), "refund": (120, 1200), "transfer_out": (1000, 20000), "cash_deposit": (5000, 25000), "tax": (1800, 9000)}


def load_specs() -> dict:
    return json.loads(SPECS_FILE.read_text(encoding="utf-8"))


def specs_hash() -> str:
    return hashlib.sha256(SPECS_FILE.read_bytes()).hexdigest()


def fmt(amount: Decimal | str, style: str = "indian") -> str:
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


# --- ground truth ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    index: int
    """1-based position in the statement."""
    date: date
    description: str
    lines: tuple[str, ...]
    """Description lines as printed (first on the dated row)."""
    amount: Decimal
    """Signed: negative = debit."""
    balance: Decimal
    """True running balance."""
    printed_balance: Decimal
    """What the statement prints (differs for a planted inconsistency)."""
    category: str
    corrupt: dict | None
    date_dropped: bool

    @property
    def debit(self) -> Decimal | None:
        return -self.amount if self.amount < 0 else None

    @property
    def credit(self) -> Decimal | None:
        return self.amount if self.amount > 0 else None


def _rows_from_spec(spec: dict) -> list[dict]:
    if "generate" in spec:
        g = spec["generate"]
        rng = random.Random(g["seed"])
        start = date.fromisoformat(g["start"])
        rows = []
        current = start
        for i in range(g["transactions"]):
            desc, direction, category = rng.choice(POOL)
            lo, hi = AMOUNTS[category]
            amount = Decimal(rng.randint(lo, hi)) + (Decimal(rng.randint(0, 99)) / 100 if lo != hi else Decimal(0))
            rows.append({"date": current.isoformat(), "description": f"{desc}/{100000 + i}", "amount": str(amount if direction == "credit" else -amount), "category": category})
            if rng.random() < 0.6:
                current += timedelta(days=rng.randint(0, 2))
        return rows
    return spec["transactions"]


def expected(spec: dict) -> list[Row]:
    """The statement's transactions with true balances and the printed overrides applied."""
    balance = Decimal(spec["opening_balance"])
    overrides = {int(k): Decimal(v) for k, v in spec.get("print_balance", {}).items()}
    corrupt = {int(k): v for k, v in spec.get("corrupt", {}).items()}
    extra = {int(k): v for k, v in spec.get("extra_lines", {}).items()}
    dropped = set(spec.get("drop_date", []))
    rows = []
    for i, raw in enumerate(_rows_from_spec(spec), start=1):
        amount = Decimal(raw["amount"])
        balance += amount
        lines = (raw["description"], *extra.get(i, []))
        rows.append(Row(i, date.fromisoformat(raw["date"]), " ".join(lines), lines, amount, balance, overrides.get(i, balance),
                        raw.get("category", "other"), corrupt.get(i), i in dropped))
    return rows


def closing_balance(spec: dict) -> Decimal:
    return expected(spec)[-1].balance


# --- rendering ---------------------------------------------------------------------------------------


def _text(page: pymupdf.Page, x: float, y: float, text: str, size: float = FONT, bold: bool = False) -> None:
    page.insert_text((x, y), text, fontsize=size, fontname="hebo" if bold else "helv")


def _right(page: pymupdf.Page, x_right: float, y: float, text: str, size: float = FONT, bold: bool = False) -> None:
    width = pymupdf.get_text_length(text, fontname="hebo" if bold else "helv", fontsize=size)
    _text(page, x_right - width, y, text, size, bold)


def _columns(layout: str, width: float) -> dict[str, float]:
    right = width - MARGIN
    if layout == "split":
        return {"date": MARGIN, "description": MARGIN + 78, "debit": right - 170, "credit": right - 85, "balance": right}
    return {"date": MARGIN, "description": MARGIN + 78, "amount": right - 100, "balance": right}


def _header_row(page: pymupdf.Page, y: float, layout: str, cols: dict[str, float], labels: dict[str, str]) -> None:
    _text(page, cols["date"], y, labels.get("date", "Date"), FONT, True)
    _text(page, cols["description"], y, labels.get("description", "Description"), FONT, True)
    for role in ("debit", "credit", "amount", "balance"):
        if role in cols:
            _right(page, cols[role], y, labels.get(role, role.capitalize()), FONT, True)


def paginate(rows: list[Row], rows_per_page: int) -> list[list[Row]]:
    """Rows per page by printed line count (a multi-line description counts its lines)."""
    pages: list[list[Row]] = [[]]
    used = 0
    for row in rows:
        needed = len(row.lines)
        if pages[-1] and used + needed > rows_per_page:
            pages.append([])
            used = 0
        pages[-1].append(row)
        used += needed
    return pages


def render_statement(spec: dict) -> pymupdf.Document:
    rows = expected(spec)
    layout = spec["layout"]
    date_fmt = DATE_FORMATS[spec["date_format"]]
    style = spec.get("number_format", "indian")
    cur = spec["currency"]
    labels = spec.get("header_labels", {})
    pages = paginate(rows, spec.get("rows_per_page", 28))
    doc = pymupdf.open()
    for number, page_rows in enumerate(pages, start=1):
        page = doc.new_page()
        width, height = page.rect.width, page.rect.height
        cols = _columns(layout, width)
        y = MARGIN + 10
        if number == 1:
            _text(page, MARGIN, y, spec["bank"], 14, True)
            y += 18
            _text(page, MARGIN, y, "Account Statement", 11, True)
            y += 18
            for label, value in (("Account Holder", spec["account_holder"]), ("Account Number", spec["account_number"]), ("Statement Period", spec["period_printed"]), ("Currency", cur)):
                _text(page, MARGIN, y, f"{label}: {value}")
                y += 13
            y += 6
            if not spec.get("omit_opening"):
                _text(page, MARGIN, y, f"Opening balance: {cur} {fmt(spec['opening_balance'], style)}", FONT, True)
                y += 16
            _header_row(page, y, layout, cols, labels)
            y += ROW_HEIGHT
        else:
            _text(page, MARGIN, y, f"{spec['bank']} · Account statement (continued)", 10, True)
            y += 18
            brought = pages[number - 2][-1].printed_balance
            _text(page, MARGIN, y, f"Balance brought forward: {cur} {fmt(brought, style)}", FONT, True)
            y += 18
            if spec.get("header_every_page", True):
                _header_row(page, y, layout, cols, labels)
                y += ROW_HEIGHT
        for row in page_rows:
            if not row.date_dropped:
                _text(page, cols["date"], y, row.date.strftime(date_fmt))
            _text(page, cols["description"], y, row.lines[0])
            cells = {"balance": fmt(row.printed_balance, style)}
            if layout == "split":
                cells["debit"] = fmt(row.debit, style) if row.debit is not None else "-"
                cells["credit"] = fmt(row.credit, style) if row.credit is not None else "-"
            else:
                cells["amount"] = fmt(row.amount, style) if row.amount < 0 else "+" + fmt(row.amount, style)
            if row.corrupt:
                cells[row.corrupt["field"]] = row.corrupt["printed"]
            for role, text in cells.items():
                _right(page, cols[role], y, text)
            y += ROW_HEIGHT
            for extra in row.lines[1:]:
                _text(page, cols["description"], y, extra)
                y += ROW_HEIGHT
        y += 6
        if number < len(pages):
            _text(page, MARGIN, y, f"Balance carried forward: {cur} {fmt(page_rows[-1].printed_balance, style)}", FONT, True)
        else:
            closing = page_rows[-1].printed_balance if page_rows else Decimal(spec["opening_balance"])
            _text(page, MARGIN, y, f"Closing balance: {cur} {fmt(closing, style)}", FONT, True)
            y += 14
            debits = sum((r.debit for r in rows if r.debit is not None), Decimal(0))
            credits = sum((r.credit for r in rows if r.credit is not None), Decimal(0))
            _text(page, MARGIN, y, f"Total debits: {cur} {fmt(debits, style)}    Total credits: {cur} {fmt(credits, style)}")
            y += 18
            for line in spec.get("footer", ["This is a computer-generated statement and does not require a signature."]):
                _text(page, MARGIN, y, line, 8)
                y += 11
        _text(page, width / 2 - 20, height - 30, f"Page {number} of {len(pages)}", 8)
    return doc


def render_other(spec: dict) -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page()
    y = MARGIN + 14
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
    for spec in specs["statements"]:
        native = finalize(render_statement(spec))
        files[f"{spec['id']}_native.pdf"] = native
        pages = pymupdf.open(stream=native, filetype="pdf").page_count
        if pages <= SCAN_MAX_PAGES:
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
