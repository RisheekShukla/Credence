"""Deterministic bank-statement parsing: reconstructed lines in, transactions,
balances, header fields and a coverage report out. Pure (no I/O, no provider).

Pass 1 collects every date-shaped line start of the document and establishes
the statement's single date format (app/findoc/dates.py). Pass 2 walks each
page: the header row gives the column map (or the previous page's map is
inherited after validation), rows that start with a date become transactions
whose amounts are read from the columns their word boxes fall in, rows below
a transaction that stay inside the description column continue its narration,
balance footers (opening, brought/carried forward, closing) are recorded, and
everything else inside the table is an UNPARSED ROW with a reason. A row
inside the table that holds money but could not be parsed is a suspected
skipped transaction. Nothing is guessed: an unreadable cell makes the
transaction `ambiguous`, excluded from arithmetic, never zero.

Coverage (what was parsed) is reported apart from reconciliation (whether the
parsed figures agree): `complete` means every row inside the detected tables
became a transaction; it does not prove the statement lists every transaction
of the account, which no parser can know.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Literal

from app.findoc.dates import DateFormat, DateToken, StatementPeriod, establish_format, match_date, parse_date, parse_period
from app.findoc.layout import Line
from app.findoc.normalize import money_values, normalize_text, parse_currency
from app.findoc.table import ColumnMap, analyse_row, find_header, footer_kind, is_continuation, is_prose, summary_box, validate_inherited

TransactionStatus = Literal["ok", "ambiguous"]
Source = Literal["deterministic", "fallback"]
MapStatus = Literal["detected", "inherited", "none"]

HEADER_FIELDS: dict[str, str] = {
    "account holder": "account_holder", "account holder name": "account_holder", "account name": "account_holder", "customer name": "account_holder", "name": "account_holder",
    "account number": "account_number", "account no": "account_number", "account no.": "account_number", "a/c no": "account_number", "a/c no.": "account_number", "a/c": "account_number",
    "statement period": "statement_period", "period": "statement_period", "statement for": "statement_period", "statement for the period": "statement_period",
    "currency": "currency",
}
_LABEL_VALUE = re.compile(r"^\s*([A-Za-z/. ]+?)\s*:\s*(.+?)\s*$")
_OPENING_ROW = ("opening balance", "balance brought forward", "balance b/f", "brought forward")
_PAGE_MARKER = re.compile(r"^\s*(page\s+\d+(\s+of\s+\d+)?|continued(\s+on\s+next\s+page)?\s*\.{0,3}|\.{3}\s*continued)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class HeaderField:
    value: str
    ref: str


@dataclass(frozen=True)
class BalanceRecord:
    kind: str
    """opening | brought_forward | carried_forward | closing | total_debits | total_credits"""
    page: int
    ref: str
    value: Decimal | None
    """None when the line names the balance but prints no single parseable amount."""


@dataclass
class Transaction:
    page: int
    lines: list[str]
    """Line references, first = the dated row."""
    date_raw: str | None
    date: date | None
    description: str
    reference: str | None
    debit: Decimal | None
    credit: Decimal | None
    amount: Decimal | None
    """Signed layout only: the printed signed amount (negative = debit)."""
    balance: Decimal | None
    status: TransactionStatus
    issue: str | None
    source: Source = "deterministic"
    extended_by_fallback: bool = False
    """Narration lines were attached by the verified fallback; values and the dated row are the parser's."""
    index: int = 0
    """1-based position in document order, assigned by `parse`."""

    @property
    def direction(self) -> Literal["debit", "credit"] | None:
        if self.debit is not None and self.credit is None:
            return "debit"
        if self.credit is not None and self.debit is None:
            return "credit"
        return None

    @property
    def usable(self) -> bool:
        """Takes part in arithmetic: parsed, one direction, a balance."""
        return self.status == "ok" and self.direction is not None and self.balance is not None


@dataclass(frozen=True)
class UnparsedRow:
    page: int
    ref: str
    text: str
    reason: str
    suspected_skipped_row: bool
    """The row holds money inside the table but did not parse: it may be a transaction that was lost."""


@dataclass
class PageParse:
    page: int
    map_status: MapStatus
    column_map: ColumnMap | None
    map_reason: str | None
    """Why there is no usable map (no header, inherited map failed validation ...)."""
    table_rows: int
    """Rows between the header (or page top for an inherited map) and the closing footer."""
    transactions: list[Transaction]
    continuation_rows: int
    unparsed: list[UnparsedRow]
    balances: list[BalanceRecord]
    fields: dict[str, HeaderField]
    date_rows: int
    """Rows that start with a date, parsed or not."""


@dataclass
class Coverage:
    pages_read: int
    pages_with_table: int
    pages_without_column_map: list[int]
    table_rows: int
    transactions_ok: int
    transactions_ambiguous: int
    continuation_rows: int
    unparsed_rows: list[UnparsedRow]
    suspected_skipped_rows: int
    completeness: Literal["complete", "partial"]
    reasons: list[str] = field(default_factory=list)
    note: str = ("complete = every row inside the detected transaction tables was parsed into a transaction; "
                 "it does not prove that the statement lists every transaction of the account.")


@dataclass
class Statement:
    layout: Literal["split", "signed"] | None
    date_format: DateFormat
    period: StatementPeriod | None
    fields: dict[str, HeaderField]
    currency: str | None
    pages: list[PageParse]
    transactions: list[Transaction]
    """Document order, `index` 1-based."""
    balances: list[BalanceRecord]
    coverage: Coverage
    date_tokens_seen: int

    @property
    def is_statement(self) -> bool:
        """At least one page has a column map or a dated transaction row."""
        return any(p.column_map is not None for p in self.pages) or any(p.date_rows for p in self.pages)

    def balance(self, kind: str, page: int | None = None) -> BalanceRecord | None:
        for b in self.balances:
            if b.kind == kind and (page is None or b.page == page):
                return b
        return None


# --- pass 1: dates and header fields ------------------------------------------------------------------


def _header_fields(line: Line) -> list[tuple[str, HeaderField]]:
    """`Label: value` pairs of a line. Every column segment is read (`Account Holder: A | Account Number: B`,
    `... | IFSC: X | Currency: INR`); the whole line is the fallback when no segment holds a known label."""
    hits: list[tuple[str, HeaderField]] = []
    for text in line.text.split(" | "):
        m = _LABEL_VALUE.match(text)
        if m and (name := HEADER_FIELDS.get(normalize_text(m.group(1)))):
            hits.append((name, HeaderField(m.group(2).strip(), line.ref)))
    if not hits:
        m = _LABEL_VALUE.match(line.text)
        if m and (name := HEADER_FIELDS.get(normalize_text(m.group(1)))):
            hits.append((name, HeaderField(m.group(2).strip(), line.ref)))
    return hits


def collect_dates(pages: list[list[Line]]) -> list[DateToken]:
    return [t for lines in pages for line in lines if (t := match_date(line.text)) is not None]


# --- pass 2: one page -----------------------------------------------------------------------------------


def _line_money(text: str) -> Decimal | None:
    """The single amount a footer line prints (`Closing balance: INR 1,23,456.00`); None unless exactly one."""
    values = {abs(v) for v in money_values(text)}
    if len(values) != 1:
        return None
    value = values.pop()
    negative = any(tok.startswith(("-", "(")) for tok in text.split() if any(ch.isdigit() for ch in tok))
    return -value if negative else value


_TOTALS_SPLIT = re.compile(r"total\s+(credits|deposits|debits|withdrawals)", re.IGNORECASE)


def _footer(line: Line, kind: str) -> BalanceRecord:
    text = line.text
    if kind in ("total_debits", "total_credits"):
        # `Total debits: INR x    Total credits: INR y` on one line: keep the segment that names this kind
        segments = [seg for seg in _TOTALS_SPLIT.split(text) if seg.strip()]
        for i in range(0, len(segments) - 1, 2):
            if footer_kind(f"total {segments[i]}:") == kind:
                text = segments[i + 1]
                break
    return BalanceRecord(kind, line.page, line.ref, _line_money(text.split(":", 1)[1] if ":" in text else text))


def _strip_date(text: str, token: DateToken | None) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if token is not None:
        stripped = re.sub(r"\s+", " ", token.text).strip()
        if text.startswith(stripped):
            text = text[len(stripped):].strip()
    return text


def _transaction(line: Line, cmap: ColumnMap, token: DateToken, fmt: DateFormat, period: StatementPeriod | None) -> Transaction:
    row = analyse_row(line, cmap)
    description = _strip_date(" ".join(row.description_words), token)
    reference = " ".join(row.reference_words) or None
    issues: list[str] = []
    if row.unreadable:
        issues.append("unreadable cell(s): " + ", ".join(row.unreadable))
    if any(v is None for values in row.cells.values() for v in values):
        issues.append("unparsed amount")
    balances = row.values("balance")
    balance = balances[0] if len(balances) == 1 else None
    if len(balances) != 1:
        issues.append(f"{len(balances)} value(s) under balance")
    debit = credit = amount = None
    if cmap.layout == "split":
        debits, credits = row.values("debit"), row.values("credit")
        if len(debits) > 1 or len(credits) > 1:
            issues.append("more than one value in a debit/credit cell")
        elif debits and credits:
            issues.append("both debit and credit printed")
        elif not debits and not credits:
            issues.append("no debit or credit")
        else:
            debit, credit = (debits[0] if debits else None), (credits[0] if credits else None)
            if (debit is not None and debit < 0) or (credit is not None and credit < 0):
                issues.append("negative value in a split layout")
                debit = credit = None
    else:
        amounts = row.values("amount")
        if len(amounts) != 1:
            issues.append(f"{len(amounts)} value(s) under amount")
        else:
            amount = amounts[0]
            if row.marker == "debit" or (row.marker is None and amount < 0):
                debit = abs(amount)
            elif row.marker == "credit" or amount > 0:
                credit = amount
            else:
                issues.append("zero amount")
    parsed = parse_date(token, fmt, period)
    status: TransactionStatus = "ok" if not issues else "ambiguous"
    return Transaction(line.page, [line.ref], token.text.strip(), parsed, description, reference, debit, credit, amount, balance, status, "; ".join(issues) or None)


CENTRED_CELL_SYMMETRY = 0.25
"""Allowed difference between the gaps above and below a centred cell's dated row, in line heights."""


def _narration_only(line: Line, cmap: ColumnMap) -> bool:
    if match_date(line.text) or footer_kind(line.text) or _PAGE_MARKER.match(line.text) or not is_continuation(line, cmap):
        return False
    row = analyse_row(line, cmap)
    return bool(row.description_words) and not row.reference_words


def _centred_cell_above(lines: list[Line], i: int, cmap: ColumnMap, txn: Transaction) -> Line | None:
    """The first narration line of a vertically centred two-line cell, printed ABOVE its dated row.

    Tables that centre cells vertically print a two-line narration as one line above and one line
    below the row's date and amounts, leaving the narration cell of the dated line itself empty.
    The line above is returned only when all of this holds: the dated row has no narration of its own;
    the lines directly above and below are narration only (no date, amount, reference or footer);
    both sit within one line height of the dated row; and the two gaps are equal within
    CENTRED_CELL_SYMMETRY line heights. Otherwise None, and the line keeps its usual reading."""
    if txn.description or i == 0 or i + 1 >= len(lines) or not lines[i].words:
        return None
    above, row, below = lines[i - 1], lines[i], lines[i + 1]
    if not (above.words and below.words and _narration_only(above, cmap) and _narration_only(below, cmap)):
        return None
    height = max(w.height for w in row.words)
    gap_above, gap_below = row.y - above.y, below.y - row.y
    if not (0 < gap_above < height and 0 < gap_below < height):
        return None
    return above if abs(gap_above - gap_below) <= CENTRED_CELL_SYMMETRY * height else None


def parse_page(lines: list[Line], page_width: float, inherited: ColumnMap | None, fmt: DateFormat, period: StatementPeriod | None) -> PageParse:
    page = lines[0].page if lines else 0
    fields: dict[str, HeaderField] = {}
    balances: list[BalanceRecord] = []
    transactions: list[Transaction] = []
    unparsed: list[UnparsedRow] = []
    cmap: ColumnMap | None = None
    map_status: MapStatus = "none"
    map_reason: str | None = None
    date_rows = sum(1 for line in lines if match_date(line.text))

    header_at = next((i for i, line in enumerate(lines) if (cm := find_header(line, page_width)) is not None), None)
    if header_at is not None:
        cmap, map_status, start = find_header(lines[header_at], page_width), "detected", header_at + 1
    elif inherited is not None and date_rows:
        reason = validate_inherited(inherited, [line for line in lines if match_date(line.text)])
        if reason is None:
            cmap, map_status, start = inherited, "inherited", 0
        else:
            map_reason, start = f"inherited column map rejected: {reason}", 0
    else:
        map_reason, start = ("no header row" if date_rows else None), 0

    summary_values: set[int] = set()  # indexes of summary-box amount lines, already consumed
    for i, line in enumerate(lines[:start]):
        for name, field in _header_fields(line):
            fields.setdefault(name, field)
        if i in summary_values:
            continue
        box = summary_box(line, lines[i + 1]) if i + 1 < len(lines) else None
        if box is not None:
            balances.extend(BalanceRecord(kind, page, lines[i + 1].ref, value) for kind, value, _ in box)
            summary_values.add(i + 1)
            continue
        kind = footer_kind(line.text)
        if kind in ("opening", "brought_forward"):
            balances.append(_footer(line, kind))

    in_table = cmap is not None
    seen_row = map_status == "detected"  # with an inherited map the table starts at the first dated row
    table_rows = continuation = 0
    current: Transaction | None = None
    last_continuation: tuple[Transaction, str, str] | None = None  # (transaction, line ref, description before it)
    ended_by_prose: str | None = None
    for i in range(start, len(lines)):
        line = lines[i]
        if i in summary_values:
            continue
        kind = footer_kind(line.text)
        token = match_date(line.text)
        if _PAGE_MARKER.match(line.text):
            in_table = False  # "Page 2 of 5" / "continued": the table on this page has ended
            current = None
            continue
        if kind is not None and token is None:
            box = summary_box(line, lines[i + 1]) if i + 1 < len(lines) else None
            if box is not None:
                balances.extend(BalanceRecord(k, page, lines[i + 1].ref, value) for k, value, _ in box)
                summary_values.add(i + 1)
                if any(k in ("carried_forward", "closing", "total_debits", "total_credits") for k, _, _ in box):
                    in_table = False
                    current = None
                continue
            balances.append(_footer(line, kind))
            if kind in ("total_debits", "total_credits") and len(_TOTALS_SPLIT.findall(line.text)) > 1:
                other = "total_credits" if kind == "total_debits" else "total_debits"
                balances.append(_footer(line, other))  # both totals printed on one line
            if kind in ("carried_forward", "closing", "total_debits", "total_credits"):
                in_table = False
                current = None
            continue
        if cmap is None:
            if token is not None:
                unparsed.append(UnparsedRow(page, line.ref, line.text, map_reason or "no column map", True))
            continue
        if not in_table or (not seen_row and token is None):
            if ended_by_prose and token is not None and analyse_row(line, cmap).has_money:
                # never let a paragraph hide transactions: a dated row with amounts after it stays visible
                unparsed.append(UnparsedRow(page, line.ref, line.text, f"dated row with amounts after the table ended at {ended_by_prose}", True))
                continue
            for name, field in _header_fields(line):
                fields.setdefault(name, field)
            continue
        if token is None and not is_continuation(line, cmap) and is_prose(line, cmap):
            in_table, current, ended_by_prose = False, None, line.ref  # a paragraph below the table, not a row
            continue
        seen_row = True
        table_rows += 1
        if token is not None:
            rest = normalize_text(line.text[len(token.text):])
            if rest.startswith(_OPENING_ROW):
                values = analyse_row(line, cmap).values("balance")
                balances.append(BalanceRecord("opening", page, line.ref, values[0] if len(values) == 1 else None))
                current = None
                continue
            current = _transaction(line, cmap, token, fmt, period)
            transactions.append(current)
            above = _centred_cell_above(lines, i, cmap, current)
            if above is not None:
                # the narration cell is vertically centred on this dated row: the line above is its first line
                if last_continuation is not None and last_continuation[1] == above.ref:
                    owner, _, before = last_continuation
                    owner.lines.remove(above.ref)
                    owner.description = before
                    continuation -= 1
                else:
                    unparsed[:] = [u for u in unparsed if u.ref != above.ref]
                current.lines.append(above.ref)
                current.description = above.text.strip()
                continuation += 1
            last_continuation = None
        elif current is not None and is_continuation(line, cmap):
            last_continuation = (current, line.ref, current.description)
            current.lines.append(line.ref)
            current.description = (current.description + " " + line.text).strip()
            continuation += 1
        else:
            money = analyse_row(line, cmap).has_money
            reason = "row holds amounts but does not start with a date" if money else ("text outside the description column" if current else "text before the first transaction")
            unparsed.append(UnparsedRow(page, line.ref, line.text, reason, money))
            current = None
            last_continuation = None
    return PageParse(page, map_status, cmap, map_reason, table_rows, transactions, continuation, unparsed, balances, fields, date_rows)


# --- whole document --------------------------------------------------------------------------------


def parse(pages: list[list[Line]], page_widths: list[float]) -> Statement:
    """All read pages of a statement. Pages that were not read are simply absent;
    the caller marks the result partial."""
    tokens = collect_dates(pages)
    fmt = establish_format(tokens)
    fields: dict[str, HeaderField] = {}
    for lines in pages[:1]:
        for line in lines:
            for name, field in _header_fields(line):
                fields.setdefault(name, field)
    period = parse_period(fields["statement_period"].value) if "statement_period" in fields else None
    if period is None:
        for line in (pages[0] if pages else []):
            if "period" in normalize_text(line.text) and (p := parse_period(line.text)):
                period = p
                break

    parsed: list[PageParse] = []
    inherited: ColumnMap | None = None
    for lines, width in zip(pages, page_widths):
        if not lines:
            parsed.append(PageParse(0, "none", None, "no text", 0, [], 0, [], [], {}, 0))
            continue
        result = parse_page(lines, width, inherited, fmt, period)
        for name, value in result.fields.items():
            fields.setdefault(name, value)
        if result.column_map is not None:
            inherited = result.column_map
        parsed.append(result)

    transactions = [t for p in parsed for t in p.transactions]
    for i, t in enumerate(transactions, start=1):
        t.index = i
    balances = [b for p in parsed for b in p.balances]
    layouts = {p.column_map.layout for p in parsed if p.column_map}
    layout = next(iter(layouts)) if len(layouts) == 1 else None
    currency = parse_currency(fields["currency"].value) if "currency" in fields else None
    if currency is None:
        for b in balances:
            line_text = next((l.text for lines in pages for l in lines if l.ref == b.ref), "")
            for word in line_text.replace(":", " ").split():
                if (code := parse_currency(word)) and not any(ch.isdigit() for ch in word):
                    currency = code
                    break
            if currency:
                break
    return Statement(layout, fmt, period, fields, currency, parsed, transactions, balances, coverage(parsed), len(tokens))


def refresh(statement: Statement, fully_read: bool = True, reasons: list[str] | None = None) -> None:
    """Recompute document order, indexes and coverage after the fallback changed pages."""
    transactions = [t for p in statement.pages for t in sorted(p.transactions, key=lambda t: int(t.lines[0].split(":L")[1]))]
    for i, t in enumerate(transactions, start=1):
        t.index = i
    statement.transactions = transactions
    statement.coverage = coverage(statement.pages, fully_read, reasons)


def coverage(pages: list[PageParse], fully_read: bool = True, reasons: list[str] | None = None) -> Coverage:
    unparsed = [u for p in pages for u in p.unparsed]
    without_map = [p.page for p in pages if p.column_map is None and p.date_rows]
    ok = sum(1 for p in pages for t in p.transactions if t.status == "ok")
    ambiguous = sum(1 for p in pages for t in p.transactions if t.status != "ok")
    why = list(reasons or [])
    if without_map:
        why.append(f"page(s) without a column map: {', '.join(map(str, without_map))}")
    if unparsed:
        why.append(f"{len(unparsed)} unparsed row(s) inside the tables")
    if ambiguous:
        why.append(f"{ambiguous} ambiguous transaction(s)")
    if not fully_read:
        why.append("not every page was read")
    return Coverage(len(pages), sum(1 for p in pages if p.column_map is not None), without_map, sum(p.table_rows for p in pages), ok, ambiguous,
                    sum(p.continuation_rows for p in pages), unparsed, sum(1 for u in unparsed if u.suspected_skipped_row),
                    "complete" if not why else "partial", why)


def owned_refs(transactions: list[Transaction]) -> dict[str, Transaction]:
    return {ref: t for t in transactions for ref in t.lines}
