"""Transaction-table geometry for bank statements. Pure.

A statement page has a header row (`Date | Description | Debit | Credit |
Balance`, or `Date | Particulars | Amount | Balance` for a single signed-amount
column). The header words carry bounding boxes, so every column gets an
x-interval: its centre is the centre of its header word(s), the boundary to
the neighbour is the midpoint between the two centres, and the first and last
columns extend to the page edges. A value is assigned to the column whose
interval contains the centre of its word box. That is spatial evidence, not a
guess from the text: a number is a debit because it is printed under the
word "Debit", and the fallback verifier later demands the same.

Text and numbers are told apart before geometry: a right-aligned amount hangs
left of its header word, so money-shaped words are assigned by the midpoint
intervals, while a non-money word is description text as long as it ends
before the first money header begins (left-aligned narration often runs past
the midpoint) and an UNREADABLE CELL when it reaches under a money header
(`1O,250.00` with a letter O). Neither is ever guessed into a value.

A page without a header row may inherit the previous page's map (statements
print the header on the first page only), but an inherited map is used only
after it has been validated against that page's own rows: every money token
right of the description column must land in a money column and each
transaction row must put exactly one money value under Balance. A page that
fails validation has no column map, and its rows stay unparsed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from app.findoc.layout import Line
from app.findoc.normalize import normalize_text, parse_amount
from app.findoc.ocr import Word

Role = Literal["date", "description", "reference", "debit", "credit", "amount", "balance"]
Layout = Literal["split", "signed"]

HEADER_VOCABULARY: dict[str, Role] = {
    "date": "date", "txn date": "date", "transaction date": "date", "value date": "date", "posting date": "date",
    "description": "description", "particulars": "description", "narration": "description", "details": "description",
    "transaction details": "description", "remarks": "description", "transaction": "description",
    "ref": "reference", "ref no": "reference", "ref no.": "reference", "reference": "reference", "cheque no": "reference", "chq no": "reference",
    "debit": "debit", "debits": "debit", "withdrawal": "debit", "withdrawals": "debit", "dr": "debit", "debit amount": "debit", "paid out": "debit",
    "credit": "credit", "credits": "credit", "deposit": "credit", "deposits": "credit", "cr": "credit", "credit amount": "credit", "paid in": "credit",
    "amount": "amount", "amount (inr)": "amount", "transaction amount": "amount",
    "balance": "balance", "closing balance": "balance", "running balance": "balance", "balance (inr)": "balance",
}
MONEY_ROLES: tuple[Role, ...] = ("debit", "credit", "amount", "balance")

FOOTER_VOCABULARY: dict[str, str] = {
    "opening balance": "opening", "opening": "opening", "balance brought forward": "brought_forward", "balance b/f": "brought_forward", "b/f": "brought_forward",
    "brought forward": "brought_forward", "balance carried forward": "carried_forward", "balance c/f": "carried_forward", "c/f": "carried_forward",
    "carried forward": "carried_forward", "closing balance": "closing", "closing": "closing",
    "total debits": "total_debits", "total withdrawals": "total_debits", "total credits": "total_credits", "total deposits": "total_credits",
}
_FOOTER_KEY = re.compile(r"^\s*([A-Za-z/ ]+?)\s*[:\-]")
_MONEY_WORD = re.compile(r"^[-+(]?(?:₹|rs\.?|inr|\$|€|£)?\s*\d[\d,]*(?:\.\d{1,2})?\)?(?:/-)?$", re.IGNORECASE)


@dataclass(frozen=True)
class Column:
    role: Role
    x0: float
    x1: float
    header: str
    header_x0: float = 0.0
    """Left edge of the header word(s): where the column's printed values may begin to appear."""

    def contains(self, word: Word) -> bool:
        centre = (word.x0 + word.x1) / 2
        return self.x0 <= centre < self.x1


@dataclass(frozen=True)
class ColumnMap:
    layout: Layout
    columns: tuple[Column, ...]
    """Left to right."""
    header_ref: str
    """Line reference of the header row the map was read from."""

    def column(self, role: Role) -> Column | None:
        return next((c for c in self.columns if c.role == role), None)

    def role_of(self, word: Word) -> Role | None:
        return next((c.role for c in self.columns if c.contains(word)), None)

    @property
    def description_end(self) -> float:
        """Right edge of the description column (midpoint to the next header): a money-shaped word right of it is a cell value."""
        col = self.column("description")
        return col.x1 if col else 0.0

    @property
    def reference_start(self) -> float | None:
        """Left edge of the Ref header when the Ref column directly follows the description column:
        a non-money word ending before it is narration that ran past the midpoint, not a reference."""
        roles = [c.role for c in self.columns]
        if "reference" not in roles or roles.index("reference") == 0 or roles[roles.index("reference") - 1] != "description":
            return None
        return self.columns[roles.index("reference")].header_x0

    @property
    def money_start(self) -> float:
        """Left edge of the first money header: a non-money word reaching past it sits under a money column."""
        return min(c.header_x0 for c in self.columns if c.role in MONEY_ROLES)


def is_money_word(text: str) -> bool:
    return bool(_MONEY_WORD.match(text)) and any(ch.isdigit() for ch in text)


HEADER_ALTERNATIVE = "/"
"""Joins alternative names of ONE column (`Narration / Description`, `Ref / Chq No.`, `Withdrawal/Debit`)."""


def _role(text: str) -> Role | None:
    """Vocabulary role of a header text; a trailing dot is ignored (`Chq No.` = `chq no`)."""
    key = normalize_text(text)
    return HEADER_VOCABULARY.get(key) or HEADER_VOCABULARY.get(key.rstrip("."))


def _name_at(words: tuple[Word, ...], i: int) -> tuple[Role, int] | None:
    """One column name starting at words[i]: two words, one word, or one word holding alternatives
    joined by '/' that all name the same role. Returns (role, words consumed)."""
    for n in (2, 1):
        if i + n <= len(words) and (role := _role(" ".join(w.text for w in words[i:i + n]))):
            return role, n
    parts = [p for p in words[i].text.split(HEADER_ALTERNATIVE) if p]
    if len(parts) > 1:
        roles = {_role(p) for p in parts}
        if len(roles) == 1 and None not in roles:
            return roles.pop(), 1
    return None


def _header_cells(words: tuple[Word, ...]) -> list[tuple[Role, float, str, float]]:
    """Greedy left-to-right match of header cells to roles: (role, centre, text, x0).

    A cell is a one- or two-word column name, optionally followed by alternatives joined by a
    separate '/' word (`Narration / Description`, `Ref / Chq No.`). Every alternative must name the
    SAME role; a '/' between different roles, a dangling '/', or any other stray word rejects the row."""
    cells: list[tuple[Role, float, str, float]] = []
    i = 0
    while i < len(words):
        first = _name_at(words, i)
        if first is None:
            return []  # a stray word in the header row: not a header
        role, end = first[0], i + first[1]
        while end < len(words) and words[end].text == HEADER_ALTERNATIVE:
            alternative = _name_at(words, end + 1) if end + 1 < len(words) else None
            if alternative is None or alternative[0] != role:
                return []  # `Debit / Credit` is two columns printed as one: not a header we can map
            end += 1 + alternative[1]
        text = " ".join(w.text for w in words[i:end])
        cells.append((role, (words[i].x0 + words[end - 1].x1) / 2, text, words[i].x0))
        i = end
    return cells


def find_header(line: Line, page_width: float) -> ColumnMap | None:
    """A ColumnMap when the line is a transaction-table header: date, balance,
    and either debit + credit (split) or amount (signed) with no stray words."""
    if not line.words:
        return None
    cells = _header_cells(line.words)
    roles = [c[0] for c in cells]
    if len(set(roles)) != len(roles) or "date" not in roles or "balance" not in roles:
        return None
    split = "debit" in roles and "credit" in roles and "amount" not in roles
    signed = "amount" in roles and "debit" not in roles and "credit" not in roles
    if not (split or signed):
        return None
    if "description" not in roles:
        return None
    cells.sort(key=lambda c: c[1])
    columns: list[Column] = []
    for i, (role, centre, text, x0) in enumerate(cells):
        left = 0.0 if i == 0 else (cells[i - 1][1] + centre) / 2
        right = page_width if i == len(cells) - 1 else (centre + cells[i + 1][1]) / 2
        columns.append(Column(role, left, right, text, x0))
    return ColumnMap("split" if split else "signed", tuple(columns), line.ref)


EMPTY_CELL = ("-", "—", "–")
SIGN_WORDS: dict[str, str] = {"dr": "debit", "dr.": "debit", "cr": "credit", "cr.": "credit"}


@dataclass
class RowCells:
    """One table row read against a column map."""

    description_words: list[str]
    reference_words: list[str]
    cells: dict[Role, list[Decimal | None]]
    """Money-shaped words per money column (None = shaped like money but unparsable)."""
    unreadable: list[str]
    """Non-money words under a money column, as `'text' under role`."""
    marker: str | None
    """A Dr/Cr word in the amount column of a signed layout."""

    @property
    def has_money(self) -> bool:
        return any(self.cells.values())

    def values(self, role: Role) -> list[Decimal]:
        return [v for v in self.cells.get(role, []) if v is not None]


def analyse_row(line: Line, cmap: ColumnMap) -> RowCells:
    row = RowCells([], [], {}, [], None)
    for word in line.words:
        centre = (word.x0 + word.x1) / 2
        role = cmap.role_of(word)
        if centre >= cmap.description_end and role in MONEY_ROLES and is_money_word(word.text):
            row.cells.setdefault(role, []).append(parse_amount(word.text))  # type: ignore[arg-type]
        elif role == "reference":
            start = cmap.reference_start
            if start is not None and word.x1 <= start:
                row.description_words.append(word.text)  # narration past the midpoint that ends before the Ref header
            else:
                row.reference_words.append(word.text)
        elif centre < cmap.description_end:
            row.description_words.append(word.text)
        elif word.text.strip() in EMPTY_CELL:
            continue
        elif normalize_text(word.text) in SIGN_WORDS and role == "amount":
            row.marker = SIGN_WORDS[normalize_text(word.text)]
        elif word.x1 <= cmap.money_start:
            row.description_words.append(word.text)  # narration that runs past the midpoint but ends before the money headers
        else:
            row.unreadable.append(f"{word.text!r} under {role}")
    return row


def cell_values(line: Line, cmap: ColumnMap) -> dict[Role, list[Decimal | None]]:
    return analyse_row(line, cmap).cells


def is_continuation(line: Line, cmap: ColumnMap) -> bool:
    """Narration only: no money-shaped word in the money region and nothing under a money header."""
    if not line.words:
        return False
    row = analyse_row(line, cmap)
    return not row.cells and not row.unreadable and row.marker is None and bool(row.description_words or row.reference_words)


def validate_inherited(cmap: ColumnMap, rows: list[Line]) -> str | None:
    """None when an inherited map fits the page's transaction rows (every money
    token right of the description column lands in a money column, exactly one
    balance per row, at least one row); otherwise the reason it does not."""
    if not rows:
        return "no transaction rows to validate against"
    for row in rows:
        for word in row.words:
            if (word.x0 + word.x1) / 2 < cmap.description_end or not is_money_word(word.text):
                continue
            if cmap.role_of(word) not in MONEY_ROLES:
                return f"money token {word.text!r} on {row.ref} outside every money column"
        values = analyse_row(row, cmap).values("balance")
        if len(values) != 1:
            return f"{row.ref} has {len(values)} value(s) under Balance"
    return None


def summary_box(labels: Line, values: Line) -> list[tuple[str, Decimal, str]] | None:
    """A summary box: a line of balance labels (`OPENING BALANCE | TOTAL CREDITS | ... | CLOSING BALANCE`)
    directly above a line with one amount under each label. Returns (kind, value, printed text) per label,
    left to right, or None unless every check holds: at least two distinct balance labels and nothing
    else on the label line; the next line close below it, holding exactly one money word per label and
    nothing else; each amount's nearest label (by horizontal centre) is the label in the same position."""
    segments = labels.text.split(" | ")
    kinds = [FOOTER_VOCABULARY.get(normalize_text(s)) for s in segments]
    if len(kinds) < 2 or None in kinds or len(set(kinds)) != len(kinds):
        return None
    counts = [len(s.split()) for s in segments]
    if sum(counts) != len(labels.words) or not values.words:
        return None
    height = max(w.y1 - w.y0 for w in labels.words)
    if not 0 < values.y - labels.y < 3 * height:
        return None
    centres, i = [], 0
    for n in counts:
        group = labels.words[i:i + n]
        centres.append((group[0].x0 + group[-1].x1) / 2)
        i += n
    amounts = sorted(values.words, key=lambda w: w.x0)
    if len(amounts) != len(kinds) or not all(is_money_word(w.text) for w in amounts):
        return None
    out: list[tuple[str, Decimal, str]] = []
    for position, word in enumerate(amounts):
        centre = (word.x0 + word.x1) / 2
        if min(range(len(centres)), key=lambda j: abs(centres[j] - centre)) != position:
            return None
        value = parse_amount(word.text)
        if value is None:
            return None
        out.append((kinds[position], value, word.text))  # type: ignore[arg-type]
    return out


def is_prose(line: Line, cmap: ColumnMap) -> bool:
    """A money-free text line whose words reach under two or more money columns: a paragraph printed
    below the table (a disclaimer), never a table row (rows put amounts, not sentences, under those headers)."""
    if not line.words or any(is_money_word(w.text) for w in line.words):
        return False
    under = {r for w in line.words if (r := cmap.role_of(w)) in MONEY_ROLES and (w.x0 + w.x1) / 2 >= cmap.description_end}
    return len(under) >= 2


def footer_kind(text: str) -> str | None:
    """`Balance carried forward: INR 1,23,456.00` → "carried_forward"; None for a non-footer line."""
    m = _FOOTER_KEY.match(text)
    if not m:
        key = normalize_text(text.split("|")[0])
        return FOOTER_VOCABULARY.get(key)
    return FOOTER_VOCABULARY.get(normalize_text(m.group(1)))
