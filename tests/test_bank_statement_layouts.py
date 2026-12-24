"""Regression: a statement layout the parser used to reject entirely (2026-12-24).

The layout (reproduced from a synthetic statement uploaded to the Workbench, with fictional names):
compound headers (`Narration / Description`, `Ref / Chq No.`) and a separate reference column; two-line
narrations centred vertically on their dated row (one line above, one below, nothing beside the date);
a summary box (labels row over amounts row) instead of balance footer lines; a disclaimer paragraph
under the table; `Label: value` header fields sharing a line.

Before the fix the header row was rejected (`_header_cells`: the bare "/" was a stray word), so the page
had no column map and all 12 rows stayed unparsed. Every check below goes through the real extraction
endpoint (no LLM), plus one negative case per new rule's safety condition. The PDF is built in memory,
so no binary fixture is committed."""

from decimal import Decimal

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.findoc.layout import Line
from app.findoc.ocr import Word
from app.findoc.table import find_header
from tests.test_agent import LOOPBACK_CLIENT, make_app

FONT, SIZE = "helv", 7.5
PITCH, CELL = 20.8, 5.5  # row pitch; offset of a centred cell's lines from its dated row
X_DATE, X_DESC, X_REF = 40.8, 101.9, 322.9
R_DEBIT, R_CREDIT, R_BALANCE = 442.4, 498.4, 554.5

# date, narration lines (1 or 2), reference, debit, credit, balance
ROWS = [
    ("01 Nov 2026", ["NEFT-CR-NORTHWIND CLOUD SYSTEMS PVT LTD-SALARY", "OCT 2026"], "NEFT2611018821", None, "1,00,500.00", "2,42,850.00"),
    ("03 Nov 2026", ["UPI-DR-ROHAN DESAI-RENT NOV 2026"], "UPI6307891122", "28,000.00", None, "2,14,850.00"),
    ("06 Nov 2026", ["ACH-DR-EXAMPLE BROKING-MONTHLY SIP"], "ACH99210445", "15,000.00", None, "1,99,850.00"),
    ("10 Nov 2026", ["UPI-DR-SAMPLE GROCER-GROCERIES"], "UPI6310224910", "2,450.00", None, "1,97,400.00"),
    ("14 Nov 2026", ["UPI-DR-CITY POWER-ELECTRICITY BILL"], "UPI6314008231", "1,850.00", None, "1,95,550.00"),
    ("18 Nov 2026", ["POS-FUEL STATION RING ROAD"], "POS442198", "3,200.00", None, "1,92,350.00"),
    ("25 Nov 2026", ["UPI-DR-EXAMPLE BROADBAND-FIBER BILL"], "UPI6325119044", "1,180.00", None, "1,91,170.00"),
    ("01 Dec 2026", ["NEFT-CR-NORTHWIND CLOUD SYSTEMS PVT LTD-SALARY", "NOV 2026"], "NEFT2612019412", None, "1,00,500.00", "2,91,670.00"),
    ("03 Dec 2026", ["UPI-DR-ROHAN DESAI-RENT DEC 2026"], "UPI6337412208", "28,000.00", None, "2,63,670.00"),
    ("06 Dec 2026", ["ACH-DR-EXAMPLE BROKING-MONTHLY SIP"], "ACH99518220", "15,000.00", None, "2,48,670.00"),
    ("11 Dec 2026", ["UPI-DR-SAMPLE MART-HOUSEHOLD"], "UPI6341908112", "4,120.00", None, "2,44,550.00"),
    ("14 Dec 2026", ["CARD-DR-EXAMPLE CARD BILL PAY"], "BIL88210419", "5,150.00", None, "2,39,400.00"),
]
SUMMARY = [("OPENING BALANCE", "1,42,350.00", 100.0), ("TOTAL CREDITS", "2,01,000.00", 232.0),
           ("TOTAL DEBITS", "1,03,950.00", 363.0), ("CLOSING BALANCE", "2,39,400.00", 495.0)]


def build_pdf(*, above_offset: float = CELL, below_offset: float = CELL, summary_amounts: int = 4, row_after_disclaimer: bool = False) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595.3, height=841.9)

    def text(x: float, y: float, s: str, size: float = SIZE) -> None:
        page.insert_text((x, y), s, fontsize=size, fontname=FONT)

    def right(x1: float, y: float, s: str, size: float = SIZE) -> None:
        text(x1 - pymupdf.get_text_length(s, fontname=FONT, fontsize=size), y, s, size)

    def centred(cx: float, y: float, s: str, size: float = SIZE) -> None:
        text(cx - pymupdf.get_text_length(s, fontname=FONT, fontsize=size) / 2, y, s, size)

    text(38.5, 50, "SYNTHETIC TEST DOCUMENT - FICTIONAL BANK OF TESTING")
    text(423.0, 88, "Period: 01 Nov 2026 to 15 Dec 2026", 8.2)
    text(34.8, 97, "Example Branch, Testville", 8.2)
    text(300.0, 97, "IFSC: FICT0001234", 8.2)
    text(470.0, 97, "Currency: INR", 8.2)
    text(42.3, 137, "Account Holder: Kavya Rao", 8.2)
    text(300.0, 137, "Account Number: XXXX XXXX 9137", 8.2)
    for i, (label, amount, cx) in enumerate(SUMMARY):
        centred(cx, 194, label)
        if i < summary_amounts:
            centred(cx, 208, amount, 10)

    header_y = 244.0
    text(X_DATE, header_y, "Date")
    text(X_DESC, header_y, "Narration / Description")
    text(X_REF, header_y, "Ref / Chq No.")
    right(R_DEBIT, header_y, "Debit")
    right(R_CREDIT, header_y, "Credit")
    right(R_BALANCE, header_y, "Balance")

    y = header_y + 27.0
    for date, narration, ref, debit, credit, balance in ROWS:
        text(X_DATE, y, date)
        if len(narration) == 1:
            text(X_DESC, y, narration[0])
        else:  # centred two-line cell: nothing beside the date
            text(X_DESC, y - above_offset, narration[0])
            text(X_DESC, y + below_offset, narration[1])
        text(X_REF, y, ref)
        if debit:
            right(R_DEBIT, y, debit)
        if credit:
            right(R_CREDIT, y, credit)
        right(R_BALANCE, y, balance)
        y += PITCH
    y += 14.0
    text(34.0, y, "This is a system-generated synthetic account statement created solely for testing document extraction and salary-credit matching workflows. No real")
    text(34.0, y + 10.5, "banking data is represented.")
    if row_after_disclaimer:
        text(X_DATE, y + 40, "15 Dec 2026")
        text(X_DESC, y + 40, "UPI-DR-LATE ROW")
        text(X_REF, y + 40, "UPI0000000001")
        right(R_DEBIT, y + 40, "100.00")
        right(R_BALANCE, y + 40, "2,39,300.00")
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture(scope="module")
def client():
    with TestClient(make_app(None), client=LOOPBACK_CLIENT) as c:
        yield c


def extract(client: TestClient, pdf: bytes) -> dict:
    r = client.post("/financial/bank-statement/extract", files={"file": ("layout.pdf", pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    return r.json()


def money(s: str) -> Decimal:
    return Decimal(s.replace(",", ""))


def test_compound_headers_ref_column_centred_cells_and_summary_box_parse_completely(client) -> None:
    d = extract(client, build_pdf())

    [page] = d["pages"]
    assert page["column_map"] == "detected" and page["map_reason"] is None
    assert [c["role"] for c in page["columns"]] == ["date", "description", "reference", "debit", "credit", "balance"]
    assert [c["header"] for c in page["columns"]][1:3] == ["Narration / Description", "Ref / Chq No."]

    txns = d["transactions"]
    assert len(txns) == 12 and all(t["status"] == "ok" and t["source"] == "deterministic" for t in txns)
    for t, (date, narration, ref, debit, credit, balance) in zip(txns, ROWS):
        assert t["description"] == " ".join(narration), t      # nothing lost to the Ref column, nothing borrowed
        assert t["reference"] == ref, t
        assert (t["debit"], t["credit"], t["balance"]) == (debit and str(money(debit)), credit and str(money(credit)), str(money(balance)))
    salary = [t for t in txns if t["credit"]]
    for t in salary:  # contract: lines[0] is the dated row, then the line above it, then the line below it
        dated, above, below = (int(ref.split(":L")[1]) for ref in t["lines"])
        assert (above, below) == (dated - 1, dated + 1), t["lines"]
    assert txns[6]["description"] == "UPI-DR-EXAMPLE BROADBAND-FIBER BILL" and len(txns[6]["lines"]) == 1  # the row above a centred cell keeps its own text

    assert {b["kind"]: b["value"] for b in d["balances"]} == {
        "opening": "142350.00", "total_credits": "201000.00", "total_debits": "103950.00", "closing": "239400.00"}
    assert d["coverage"]["completeness"] == "complete" and d["coverage"]["unparsed_rows"] == []
    rec = d["reconciliation"]
    assert rec["running"]["checked"] == 12 and rec["running"]["passed"] == 12 and not rec["running"]["failed"] and not rec["running"]["not_checked"]
    g = rec["global_check"]
    assert (g["result"], g["opening"], g["computed_closing"], g["reported_closing"], g["difference"]) == ("pass", "142350.00", "239400.00", "239400.00", "0.00")
    assert rec["consistent"] is True and d["status"] == "extracted"

    # printed totals in the summary box equal the sums of the parsed transactions (checked here: the reconciler does not compare them)
    printed = {b["kind"]: Decimal(b["value"]) for b in d["balances"]}
    assert sum(Decimal(t["credit"]) for t in txns if t["credit"]) == printed["total_credits"]
    assert sum(Decimal(t["debit"]) for t in txns if t["debit"]) == printed["total_debits"]
    assert printed["opening"] + printed["total_credits"] - printed["total_debits"] == printed["closing"]

    assert d["currency"] == "INR"
    assert {k: v["value"] for k, v in d["fields"].items()} == {
        "statement_period": "01 Nov 2026 to 15 Dec 2026", "currency": "INR", "account_holder": "Kavya Rao", "account_number": "XXXX XXXX 9137"}


def header(*texts: str) -> Line:
    words, x = [], 40.0
    for t in texts:
        words.append(Word(x, 237.0, x + 6.0 * len(t), 246.0, t))
        x += 6.0 * len(t) + 4.0
    return Line(1, 1, " ".join(texts), 241.5, tuple(words))


@pytest.mark.parametrize("texts", [
    ("Date", "Narration", "/", "Description", "Ref", "/", "Chq", "No.", "Debit", "Credit", "Balance"),
    ("Date", "Particulars", "Withdrawal/Debit", "Deposit/Credit", "Balance"),
    ("Txn", "Date", "/", "Value", "Date", "Details", "Debit", "Credit", "Balance"),
])
def test_header_alternatives_naming_one_column_are_accepted(texts) -> None:
    assert find_header(header(*texts), 595.0) is not None


@pytest.mark.parametrize("texts", [
    ("Date", "Description", "Debit", "/", "Credit", "Balance"),        # two columns printed as one: not mappable
    ("Date", "Description", "/", "Debit", "Credit", "Balance"),        # a '/' to another role
    ("Date", "Description", "Debit", "Credit", "Balance", "/"),        # dangling '/'
    ("Date", "Description", "Withdrawal/Deposit", "Balance"),          # one word, two roles
    ("Date", "Description", "Debit", "Credit", "Balance", "Notes"),    # a stray word still rejects the row
])
def test_header_alternatives_must_name_the_same_column(texts) -> None:
    assert find_header(header(*texts), 595.0) is None


@pytest.mark.parametrize("above, below", [
    (9.0, CELL),    # asymmetric: 3.5 pt difference > 0.25 x the 11.3 pt line height, both gaps within one line height
    (12.0, 12.0),   # symmetric but farther than one line height from the dated row
], ids=["asymmetric", "too_far"])
def test_a_line_above_that_is_not_a_centred_cell_is_not_claimed(client, above, below) -> None:
    """Not a centred cell, so the line above is not glued to the salary row: it stays visible as an unparsed
    row and coverage is partial (the line below is still the row's ordinary continuation)."""
    d = extract(client, build_pdf(above_offset=above, below_offset=below))
    first = d["transactions"][0]
    assert first["description"] == "OCT 2026" and len(first["lines"]) == 2
    assert d["coverage"]["completeness"] == "partial"
    assert any(u["text"].startswith("NEFT-CR-NORTHWIND") for u in d["coverage"]["unparsed_rows"])
    assert d["reconciliation"]["global_check"]["result"] == "not_checked"


def test_a_dated_row_after_the_disclaimer_stays_visible(client) -> None:
    """Prose ends the table, but a dated row with amounts after it is reported, never silently skipped."""
    d = extract(client, build_pdf(row_after_disclaimer=True))
    assert len(d["transactions"]) == 12
    [late] = d["coverage"]["unparsed_rows"]
    assert late["text"].startswith("15 Dec 2026") and late["suspected_skipped_row"] is True and "after the table ended" in late["reason"]
    assert d["coverage"]["completeness"] == "partial" and d["reconciliation"]["global_check"]["result"] == "not_checked"


def test_a_summary_box_with_a_missing_amount_is_not_paired(client) -> None:
    """Three amounts under four labels: no pairing is guessed; the opening balance stays unreadable."""
    d = extract(client, build_pdf(summary_amounts=3))
    kinds = {b["kind"]: b["value"] for b in d["balances"]}
    assert kinds.get("opening") is None and "closing" not in kinds and "total_credits" not in kinds
    g = d["reconciliation"]["global_check"]
    assert g["result"] == "not_checked" and g["reason"] == "no readable opening balance"
