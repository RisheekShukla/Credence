"""Three-level Decimal reconciliation of a parsed bank statement. Pure, reports
and never corrects.

* running: for each pair of consecutive transactions, previous balance + credit
  − debit = this balance. The first transaction is checked against the opening
  balance (or the first page's balance brought forward). A step is `not_checked`
  when either side is not usable (ambiguous transaction) or when an unparsed
  row lies between the two transactions: a missing row is a missing amount,
  never zero, so the chain is broken there and resumes after it.
* page transitions: balance carried forward of page p = balance brought
  forward of page p+1, and the last usable transaction on a page = its carried
  forward.
* global: opening + Σ credits − Σ debits = closing. Checked only when coverage
  is complete (every row parsed, every page mapped and read) and both
  balances are printed; otherwise `not_checked` with the reason, because a
  statement with a missing row cannot be summed.

`consistent` is true when every check that ran passed and the global check
ran; it is consistency of the printed figures, not proof of completeness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from app.findoc.bank_statement import Statement, Transaction
from app.findoc.normalize import format_amount

CheckResult = Literal["pass", "fail", "not_checked"]

NOTE = ("pass = the printed balances and amounts are arithmetically consistent; it does not prove that the statement is complete. "
        "Ambiguous transactions and unparsed rows break the running chain and block the global check; they are never counted as zero.")


@dataclass(frozen=True)
class Step:
    transaction: int
    """1-based transaction index (0 = none, for page-level checks)."""
    ref: str
    result: CheckResult
    expected: str | None
    reported: str | None
    difference: str | None
    reason: str | None


@dataclass
class LevelSummary:
    checked: int = 0
    passed: int = 0
    failed: list[Step] = field(default_factory=list)
    not_checked: list[Step] = field(default_factory=list)


@dataclass
class GlobalCheck:
    result: CheckResult
    opening: str | None
    total_credits: str | None
    total_debits: str | None
    computed_closing: str | None
    reported_closing: str | None
    difference: str | None
    reason: str | None
    transactions_summed: int


@dataclass
class BankReconciliation:
    running: LevelSummary
    page_transitions: LevelSummary
    global_check: GlobalCheck
    consistent: bool
    note: str = NOTE


def _compare(index: int, ref: str, expected: Decimal, reported: Decimal) -> Step:
    diff = expected - reported
    return Step(index, ref, "pass" if diff == 0 else "fail", format_amount(expected), format_amount(reported), format_amount(diff), None)


def _record(level: LevelSummary, step: Step) -> None:
    if step.result == "not_checked":
        level.not_checked.append(step)
        return
    level.checked += 1
    if step.result == "pass":
        level.passed += 1
    else:
        level.failed.append(step)


def _delta(t: Transaction) -> Decimal:
    return (t.credit or Decimal(0)) - (t.debit or Decimal(0))


def _page_rows(statement: Statement) -> dict[int, list[tuple[int, str]]]:
    """For each page: (line number, kind) of unparsed rows, to see whether one lies between two transactions."""
    rows: dict[int, list[tuple[int, str]]] = {}
    for u in statement.coverage.unparsed_rows:
        rows.setdefault(u.page, []).append((int(u.ref.split(":L")[1]), u.reason))
    return rows


def _unparsed_between(statement: Statement, a: Transaction, b: Transaction, rows: dict[int, list[tuple[int, str]]]) -> bool:
    """An unparsed row between a (earlier) and b (later) in document order."""
    a_line, b_line = int(a.lines[-1].split(":L")[1]), int(b.lines[0].split(":L")[1])
    for page in range(a.page, b.page + 1):
        for number, _ in rows.get(page, []):
            after_a = page > a.page or number > a_line
            before_b = page < b.page or number < b_line
            if after_a and before_b:
                return True
    return False


def _unparsed_before_first(opening_page: int, opening_ref: str, first: Transaction, rows: dict[int, list[tuple[int, str]]]) -> bool:
    """An unparsed row between the opening-balance line and the first transaction."""
    open_line, first_line = int(opening_ref.split(":L")[1]), int(first.lines[0].split(":L")[1])
    for page in range(opening_page, first.page + 1):
        for number, _ in rows.get(page, []):
            if (page > opening_page or number > open_line) and (page < first.page or number < first_line):
                return True
    return False


def reconcile(statement: Statement, fully_read: bool = True) -> BankReconciliation:
    running, transitions = LevelSummary(), LevelSummary()
    rows = _page_rows(statement)
    txns = statement.transactions
    opening = statement.balance("opening") or (statement.balance("brought_forward", txns[0].page) if txns else None)

    previous: Transaction | None = None
    for t in txns:
        if previous is None:
            if opening is None or opening.value is None:
                _record(running, Step(t.index, t.lines[0], "not_checked", None, format_amount(t.balance), None, "no opening balance printed before the first transaction"))
            elif not t.usable:
                _record(running, Step(t.index, t.lines[0], "not_checked", None, format_amount(t.balance), None, f"transaction ambiguous: {t.issue}"))
            elif _unparsed_before_first(opening.page, opening.ref, t, rows):
                _record(running, Step(t.index, t.lines[0], "not_checked", None, format_amount(t.balance), None, "unparsed row between the opening balance and the first transaction"))
            else:
                _record(running, _compare(t.index, t.lines[0], opening.value + _delta(t), t.balance))  # type: ignore[arg-type]
        elif not previous.usable:
            _record(running, Step(t.index, t.lines[0], "not_checked", None, format_amount(t.balance), None, f"previous transaction ambiguous: {previous.issue}"))
        elif not t.usable:
            _record(running, Step(t.index, t.lines[0], "not_checked", None, format_amount(t.balance), None, f"transaction ambiguous: {t.issue}"))
        elif _unparsed_between(statement, previous, t, rows):
            _record(running, Step(t.index, t.lines[0], "not_checked", None, format_amount(t.balance), None, "unparsed row between this and the previous transaction"))
        else:
            _record(running, _compare(t.index, t.lines[0], previous.balance + _delta(t), t.balance))  # type: ignore[operator]
        previous = t

    # page transitions
    pages = [p for p in statement.pages if p.page]
    for i, page in enumerate(pages):
        carried = statement.balance("carried_forward", page.page)
        if carried is None:
            continue
        last = next((t for t in reversed(page.transactions)), None)
        if carried.value is None:
            _record(transitions, Step(0, carried.ref, "not_checked", None, None, None, "carried-forward amount unreadable"))
        elif last is None:
            _record(transitions, Step(0, carried.ref, "not_checked", None, format_amount(carried.value), None, "no transaction on the page"))
        elif not last.usable:
            _record(transitions, Step(last.index, carried.ref, "not_checked", None, format_amount(carried.value), None, f"last transaction ambiguous: {last.issue}"))
        else:
            _record(transitions, _compare(last.index, carried.ref, last.balance, carried.value))  # type: ignore[arg-type]
        if i + 1 < len(pages):
            brought = statement.balance("brought_forward", pages[i + 1].page)
            if brought is None:
                _record(transitions, Step(0, carried.ref, "not_checked", None, format_amount(carried.value), None, f"page {pages[i + 1].page} prints no balance brought forward"))
            elif brought.value is None or carried.value is None:
                _record(transitions, Step(0, brought.ref, "not_checked", None, None, None, "brought/carried-forward amount unreadable"))
            else:
                _record(transitions, _compare(0, brought.ref, carried.value, brought.value))

    closing = statement.balance("closing")
    usable = [t for t in txns if t.usable]
    credits = sum((t.credit for t in usable if t.credit is not None), Decimal(0))
    debits = sum((t.debit for t in usable if t.debit is not None), Decimal(0))
    reason = None
    if not fully_read:
        reason = "not every page was read"
    elif statement.coverage.completeness != "complete":
        reason = "coverage incomplete: " + "; ".join(statement.coverage.reasons)
    elif opening is None or opening.value is None:
        reason = "no readable opening balance"
    elif closing is None or closing.value is None:
        reason = "no readable closing balance"
    if reason:
        g = GlobalCheck("not_checked", format_amount(opening.value if opening else None), format_amount(credits), format_amount(debits), None,
                        format_amount(closing.value if closing else None), None, reason, len(usable))
    else:
        computed = opening.value + credits - debits  # type: ignore[union-attr]
        diff = computed - closing.value  # type: ignore[union-attr]
        g = GlobalCheck("pass" if diff == 0 else "fail", format_amount(opening.value), format_amount(credits), format_amount(debits),  # type: ignore[union-attr]
                        format_amount(computed), format_amount(closing.value), format_amount(diff), None, len(usable))  # type: ignore[union-attr]
    consistent = not running.failed and not transitions.failed and g.result == "pass"
    return BankReconciliation(running, transitions, g, consistent)
