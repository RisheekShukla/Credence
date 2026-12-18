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
    def money_start(self) -> float:
        """Left edge of the first money header: a non-money word reaching past it sits under a money column."""
        return min(c.header_x0 for c in self.columns if c.role in MONEY_ROLES)


def is_money_word(text: str) -> bool:
    return bool(_MONEY_WORD.match(text)) and any(ch.isdigit() for ch in text)


def _header_cells(words: tuple[Word, ...]) -> list[tuple[Role, float, str, float]]:
    """Greedy left-to-right match of one- or two-word header cells to roles: (role, centre, text, x0)."""
    cells: list[tuple[Role, float, str, float]] = []
    i = 0
    while i < len(words):
        matched = False
        for n in (2, 1):
            if i + n > len(words):
                continue
            text = " ".join(w.text for w in words[i:i + n])
            role = HEADER_VOCABULARY.get(normalize_text(text))
            if role:
                centre = (words[i].x0 + words[i + n - 1].x1) / 2
                cells.append((role, centre, text, words[i].x0))
                i += n
                matched = True
                break
        if not matched:
            return []  # a stray word in the header row: not a header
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


def footer_kind(text: str) -> str | None:
    """`Balance carried forward: INR 1,23,456.00` → "carried_forward"; None for a non-footer line."""
    m = _FOOTER_KEY.match(text)
    if not m:
        key = normalize_text(text.split("|")[0])
        return FOOTER_VOCABULARY.get(key)
    return FOOTER_VOCABULARY.get(normalize_text(m.group(1)))
