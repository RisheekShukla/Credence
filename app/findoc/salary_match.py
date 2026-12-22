"""Deterministic salary-slip ↔ bank-credit matching (Phase 16). Pure: no I/O, no provider call.

Question answered: does a credit on this bank statement look like the salary on
this slip? The answer is evidence for a human reviewer, never a lending decision.

TRANSACTION MATCHING, NOT IDENTITY VERIFICATION. The outcome is about a
transaction: whether one credit corresponds to the slip's pay. It never says the
statement belongs to the person on the slip, or that either document is genuine.
The employee name and account holder are compared as tokens and reported in
`identity` with `verified: false`; that comparison never changes the outcome.

INPUTS ARE CALLER-SUBMITTED. Both arguments are extraction RESULTS (the JSON
returned by /financial/salary-slip/extract and /financial/bank-statement/extract)
sent back by the caller. This module did not read the documents, so it cannot
tell a faithful submission from an edited one. It re-checks what can be
re-checked inside the submission (a value against the line text submitted with
it, a credit against the neighbouring balances), which catches mistakes and
single-field edits, not a consistently fabricated submission. Every result says
so (`provenance`), and no outcome is called "verified".

Flow:

  preconditions (slip net + pay period present, claimed verified, internally
  consistent; statement extracted with readable dates; currencies compatible)
  → window = [last day of pay month − days_before, + days_after]
  → window coverage (statement period, unread pages, unreadable or undated rows
    whose position in the statement places them inside the window)
  → candidates = usable credits in the window whose amount EXACTLY equals net
    (or gross) AND whose narration carries employer or salary-word evidence;
    an exact amount without either is listed apart and never matched
  → rank (net over gross, employer present, salary word, period label not
    another month); a tie at the top is `ambiguous`, never broken by guessing
  → outcome + reasons + reviewer flags.

Outcomes:
  matched                  one best candidate: net amount, employer named, nothing against it,
                           and the whole window was readable
  matched_with_discrepancy one best candidate with a reason against it (gross not net,
                           employer not named, another month named, balance continuity
                           failed), and the whole window was readable
  provisional_match        one best candidate, but part of the window was not readable: an
                           unread row could be a better or an equal candidate. The candidate
                           and its discrepancies are kept; `window_coverage` says what is missing
  ambiguous                two or more candidates share the best rank (whatever the coverage)
  not_found                no candidate and the window is fully covered
  inconclusive             no candidate, but the window is not fully covered or an exact
                           amount was credited without employer/salary evidence
  not_checkable            a precondition failed (reasons say which)
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Literal

from app.findoc.bank_schemas import BankStatementExtractionResponse, TransactionModel
from app.findoc.normalize import money_values, parse_amount, parse_period
from app.findoc.schemas import FieldModel, SalarySlipExtractionResponse

Outcome = Literal["matched", "matched_with_discrepancy", "provisional_match", "ambiguous", "not_found", "inconclusive", "not_checkable"]
Check = Literal["pass", "fail", "not_checked"]

SALARY_WORDS = frozenset({"salary", "sal", "payroll", "wages", "wage", "stipend"})
"""Whole tokens only: 'pay' is deliberately absent (UPI narrations say PAY for any payment)."""

EMPLOYER_STOPWORDS = frozenset({"private", "pvt", "limited", "ltd", "inc", "llc", "llp", "plc", "co", "company", "corp",
                                "corporation", "the", "and", "of", "pte", "gmbh"})
"""Legal-form words dropped before comparing an employer name with a narration."""

MONTHS = {name: i for i in range(1, 13) for name in (calendar.month_abbr[i].lower(), calendar.month_name[i].lower())}

PROVENANCE_NOTE = ("Both extraction results were submitted by the caller. This service did not read the documents; it "
                   "checked the submission's shape and internal consistency only, so a consistently edited submission "
                   "cannot be detected. Treat every outcome as consistency between the submitted extractions, not proof "
                   "that the salary was paid.")
DECISION_NOTE = ("Transaction matching only: evidence for a human reviewer about one credit. It does not verify the applicant's "
                 "identity or the documents' authenticity, and it does not approve, reject or score a loan application.")
IDENTITY_NOTE = ("Not verified. The employee name on the slip and the account holder on the statement are compared as "
                 "lower-case word tokens of two caller-submitted strings. Identity verification needs evidence this "
                 "endpoint does not have (KYC records, account ownership); the comparison never changes the outcome.")


# --- small helpers -----------------------------------------------------------------------------------


def tokens(text: str | None) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def employer_tokens(name: str | None) -> frozenset[str]:
    return frozenset(t for t in tokens(name) if t not in EMPLOYER_STOPWORDS and len(t) >= 2)


def _decimal(raw: str | None) -> Decimal | None:
    if raw is None:
        return None
    try:
        return Decimal(raw)
    except InvalidOperation:
        return None


def _line_number(ref: str) -> tuple[int, int]:
    """'p2:L14' → (2, 14); unparseable refs sort last."""
    m = re.fullmatch(r"p(\d+):L(\d+)", ref)
    return (int(m.group(1)), int(m.group(2))) if m else (10**6, 10**6)


@dataclass(frozen=True)
class Window:
    anchor: date
    start: date
    end: date
    days_before: int
    days_after: int

    def contains(self, day: date) -> bool:
        return self.start <= day <= self.end


def pay_window(period: str, days_before: int, days_after: int) -> Window:
    """'2026-03' → anchor 2026-03-31, window [anchor − before, anchor + after]."""
    year, month = (int(p) for p in period.split("-"))
    anchor = date(year, month, calendar.monthrange(year, month)[1])
    return Window(anchor, anchor - timedelta(days=days_before), anchor + timedelta(days=days_after), days_before, days_after)


# --- result structures -------------------------------------------------------------------------------


@dataclass
class SubmissionCheck:
    name: str
    result: Check
    detail: str


@dataclass
class Candidate:
    index: int
    date: date
    description: str
    credit: Decimal
    balance: Decimal | None
    lines: list[str]
    amount_kind: Literal["net", "gross"]
    employer_evidence: Literal["present", "partial", "absent", "unknown"]
    salary_keyword: bool
    period_label: Literal["same_month", "other_month", "mixed", "absent"]
    balance_continuity: Check
    balance_continuity_detail: str | None
    discrepancies: list[str] = field(default_factory=list)

    @property
    def rank(self) -> tuple[int, int, int, int]:
        """Higher is better; compared as a tuple, first element most important."""
        return (1 if self.amount_kind == "net" else 0, 1 if self.employer_evidence == "present" else 0,
                1 if self.salary_keyword else 0, 0 if self.period_label in ("other_month", "mixed") else 1)


@dataclass
class AmountOnlyCredit:
    index: int
    date: date
    description: str
    credit: Decimal
    amount_kind: Literal["net", "gross"]


@dataclass
class UnreadableRow:
    ref: str
    kind: Literal["ambiguous_transaction", "undated_transaction", "unparsed_row"]
    detail: str


@dataclass
class WindowCoverage:
    status: Literal["complete", "incomplete"]
    reasons: list[str]
    statement_start: date | None
    statement_end: date | None
    period_source: Literal["printed", "observed", "none"]
    unreadable_in_window: list[UnreadableRow]


@dataclass
class SlipFacts:
    employee_name: str | None
    employer_name: str | None
    pay_period: str | None
    net: Decimal | None
    gross: Decimal | None
    currency: str | None


@dataclass
class StatementFacts:
    account_holder: str | None
    period: tuple[date, date] | None
    currency: str | None
    status: str
    completeness: str | None


@dataclass
class IdentityCheck:
    verified: Literal[False]
    name_comparison: Literal["same", "partial", "different", "unknown"]
    employee_name: str | None
    account_holder: str | None


@dataclass
class MatchResult:
    outcome: Outcome
    reasons: list[str]
    window: Window | None
    coverage: WindowCoverage | None
    slip: SlipFacts
    statement: StatementFacts
    identity: IdentityCheck
    match: Candidate | None
    candidates: list[Candidate]
    amount_only: list[AmountOnlyCredit]
    submission_checks: list[SubmissionCheck]
    reviewer_flags: list[str]


# --- preconditions on the slip -----------------------------------------------------------------------


def _claimed(f: FieldModel | None) -> bool:
    return f is not None and not f.missing and f.verified is True and f.normalized is not None


def _recheck_amount(name: str, f: FieldModel, checks: list[SubmissionCheck]) -> Decimal | None:
    """The submitted normalized amount must equal the submitted printed value, and appear as a complete
    monetary value on the submitted source line. Returns the amount only when both hold."""
    normalized, printed = _decimal(f.normalized), parse_amount(f.value)
    if normalized is None or printed is None or normalized != printed:
        checks.append(SubmissionCheck(f"{name}_normalized", "fail", f"normalized {f.normalized!r} does not equal printed {f.value!r}"))
        return None
    if f.source is None or normalized not in money_values(f.source.text):
        checks.append(SubmissionCheck(f"{name}_on_line", "fail", "the amount is not a complete monetary value on the submitted source line"))
        return None
    checks.append(SubmissionCheck(f"{name}_on_line", "pass", f"{normalized} on {f.source.ref}"))
    return normalized


def _slip_facts(slip: SalarySlipExtractionResponse, reasons: list[str], checks: list[SubmissionCheck], flags: list[str]) -> SlipFacts:
    f = slip.fields

    def text(name: str) -> str | None:
        fm = f.get(name)
        return fm.normalized if _claimed(fm) else None

    if slip.status not in ("extracted", "extracted_with_issues") or slip.document_type != "salary_slip":
        reasons.append("slip_not_extracted")
        return SlipFacts(None, None, None, None, None, None)

    net = None
    net_f = f.get("net_salary")
    if net_f is None or net_f.missing:
        reasons.append("net_salary_missing")
    elif not _claimed(net_f):
        reasons.append("net_salary_unverified")
    else:
        net = _recheck_amount("net_salary", net_f, checks)
        if net is None:
            reasons.append("net_salary_inconsistent_in_submission")

    gross = None
    gross_f = f.get("gross_salary")
    if _claimed(gross_f):
        gross = _recheck_amount("gross_salary", gross_f, checks)
        if gross is None:
            flags.append("gross_salary_inconsistent_in_submission: gross not used")
    else:
        flags.append("gross_salary_not_available: a credit equal to gross cannot be recognised")

    period = None
    period_f = f.get("pay_period")
    if not _claimed(period_f):
        reasons.append("pay_period_missing_or_unverified")
    elif parse_period(period_f.value) != period_f.normalized or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", period_f.normalized or ""):
        checks.append(SubmissionCheck("pay_period_normalized", "fail", f"normalized {period_f.normalized!r} does not follow from printed {period_f.value!r}"))
        reasons.append("pay_period_inconsistent_in_submission")
    else:
        checks.append(SubmissionCheck("pay_period_normalized", "pass", f"{period_f.value!r} → {period_f.normalized}"))
        period = period_f.normalized

    if slip.reconciliation is not None and not slip.reconciliation.reconciled:
        flags.append("slip_totals_do_not_reconcile")
    return SlipFacts(text("employee_name"), text("employer_name"), period, net, gross, text("currency"))


# --- statement --------------------------------------------------------------------------------------


def _iso(raw: str | None) -> date | None:
    try:
        return date.fromisoformat(raw) if raw else None
    except ValueError:
        return None


def _usable(t: TransactionModel) -> bool:
    return t.status == "ok" and t.direction is not None and t.balance is not None and _iso(t.date) is not None


def _statement_facts(bank: BankStatementExtractionResponse) -> StatementFacts:
    holder = bank.fields.get("account_holder")
    period = (_iso(bank.period.start), _iso(bank.period.end)) if bank.period else None
    period = period if period and None not in period else None
    return StatementFacts(holder.value if holder else None, period, bank.currency, bank.status,
                          bank.coverage.completeness if bank.coverage else None)


def _name_match(employee: str | None, holder: str | None) -> Literal["same", "partial", "different", "unknown"]:
    a, b = set(tokens(employee)), set(tokens(holder))
    if not a or not b:
        return "unknown"
    if a == b:
        return "same"
    return "partial" if a & b else "different"


def _window_coverage(bank: BankStatementExtractionResponse, window: Window) -> WindowCoverage | None:
    """None when the window lies entirely outside the statement (not checkable)."""
    reasons: list[str] = []
    dated = sorted(d for t in bank.transactions if (d := _iso(t.date)) is not None)
    if bank.period and _iso(bank.period.start) and _iso(bank.period.end):
        start, end, source = _iso(bank.period.start), _iso(bank.period.end), "printed"
    elif dated:
        start, end, source = dated[0], dated[-1], "observed"
        reasons.append("statement_period_not_printed: bounds taken from the first and last dated transaction")
    else:
        return WindowCoverage("incomplete", ["statement_has_no_dated_transactions"], None, None, "none", [])
    if end < window.start or start > window.end:
        return None
    if start > window.start:
        reasons.append(f"window_starts_before_statement: {window.start} to {start - timedelta(days=1)} not covered")
    if end < window.end:
        reasons.append(f"window_ends_after_statement: {end + timedelta(days=1)} to {window.end} not covered")
    if bank.status == "partial":
        reasons.append("statement_extraction_partial: " + "; ".join(f"{u.stage}: {u.detail}" for u in bank.unfinished))
    if bank.coverage is None:
        reasons.append("statement_coverage_missing")
    else:
        if bank.coverage.pages_read < bank.document.pages:
            reasons.append(f"pages_not_read: {bank.document.pages - bank.coverage.pages_read}")
        if bank.coverage.pages_without_column_map:
            reasons.append("pages_without_column_map: " + ", ".join(str(p) for p in bank.coverage.pages_without_column_map))

    # Rows that may hide a credit: placed in document order between the nearest readable dates around them.
    order: list[tuple[tuple[int, int], date | None, UnreadableRow | None]] = []
    for t in bank.transactions:
        d = _iso(t.date)
        if t.status == "ok" and d is not None:
            order.append((_line_number(t.lines[0]), d, None))
        elif t.status != "ok":
            order.append((_line_number(t.lines[0]), d, UnreadableRow(t.lines[0], "ambiguous_transaction", t.issue or "ambiguous")))
        else:
            order.append((_line_number(t.lines[0]), None, UnreadableRow(t.lines[0], "undated_transaction", "date not readable")))
    for row in bank.coverage.unparsed_rows if bank.coverage else []:
        order.append((_line_number(row.ref), None, UnreadableRow(row.ref, "unparsed_row", row.reason)))
    order.sort(key=lambda item: item[0])

    unreadable: list[UnreadableRow] = []
    for i, (_, own_date, problem) in enumerate(order):
        if problem is None:
            continue
        if own_date is not None:
            inside = window.contains(own_date)
        else:
            before = next((d for _, d, p in reversed(order[:i]) if p is None and d is not None), None)
            after = next((d for _, d, p in order[i + 1:] if p is None and d is not None), None)
            inside = (before is None or before <= window.end) and (after is None or after >= window.start)
        if inside:
            unreadable.append(problem)
    if unreadable:
        reasons.append(f"unreadable_rows_in_window: {len(unreadable)}")
    return WindowCoverage("complete" if not reasons else "incomplete", reasons, start, end, source, unreadable)


def _balance_continuity(bank: BankStatementExtractionResponse, t: TransactionModel, credit: Decimal) -> tuple[Check, str | None]:
    """Previous balance + credit must equal the submitted balance. Recomputed from the submission."""
    balance = _decimal(t.balance)
    if balance is None:
        return "not_checked", "no balance on the row"
    position = next(i for i, x in enumerate(bank.transactions) if x.index == t.index)
    if position == 0:
        opening = next((b for b in bank.balances if b.kind == "opening" and b.value is not None), None)
        previous, label = (_decimal(opening.value), "opening balance") if opening else (None, None)
    else:
        prev = bank.transactions[position - 1]
        previous, label = (_decimal(prev.balance), f"transaction {prev.index}") if _usable(prev) else (None, None)
    if previous is None:
        return "not_checked", "no readable balance immediately before this credit"
    if previous + credit == balance:
        return "pass", f"{label} {previous} + {credit} = {balance}"
    return "fail", f"{label} {previous} + {credit} = {previous + credit}, row prints {balance}"


def _evidence(t: TransactionModel, employer: frozenset[str], pay_month: int) -> tuple[str, bool, str]:
    words = set(tokens(t.description))
    if not employer:
        emp = "unknown"
    elif employer <= words:
        emp = "present"
    else:
        emp = "partial" if employer & words else "absent"
    months = {MONTHS[w] for w in words if w in MONTHS}
    label = "absent" if not months else "same_month" if months == {pay_month} else "mixed" if pay_month in months else "other_month"
    return emp, bool(words & SALARY_WORDS), label


# --- the match ---------------------------------------------------------------------------------------


def match(slip: SalarySlipExtractionResponse, bank: BankStatementExtractionResponse, days_before: int, days_after: int) -> MatchResult:
    reasons: list[str] = []
    checks: list[SubmissionCheck] = []
    flags: list[str] = []
    facts = _slip_facts(slip, reasons, checks, flags)
    stmt = _statement_facts(bank)
    name = _name_match(facts.employee_name, stmt.account_holder)
    identity = IdentityCheck(False, name, facts.employee_name, stmt.account_holder)
    if name != "same":
        flags.append(f"account_holder_vs_employee: {name} (identity not verified either way)")

    def result(outcome: Outcome, **kw) -> MatchResult:
        base = dict(window=None, coverage=None, match=None, candidates=[], amount_only=[])
        base.update(kw)
        return MatchResult(outcome, reasons, slip=facts, statement=stmt, identity=identity, submission_checks=checks, reviewer_flags=flags, **base)

    if bank.status in ("not_a_bank_statement", "no_text"):
        reasons.append("statement_not_extracted")
    elif not any(_iso(t.date) for t in bank.transactions) and bank.transactions:
        reasons.append("statement_dates_undetermined")
    if facts.currency and stmt.currency and facts.currency != stmt.currency:
        reasons.append(f"currency_mismatch: slip {facts.currency}, statement {stmt.currency}")
    elif not (facts.currency and stmt.currency):
        flags.append("currency_not_confirmed_on_both_documents")
    if reasons:
        return result("not_checkable")

    window = pay_window(facts.pay_period, days_before, days_after)
    coverage = _window_coverage(bank, window)
    if coverage is None:
        reasons.append("window_outside_statement")
        return result("not_checkable", window=window)

    employer = employer_tokens(facts.employer_name)
    if not employer:
        flags.append("employer_name_not_available: only salary words can support a candidate")
    pay_month = int(facts.pay_period.split("-")[1])
    candidates: list[Candidate] = []
    amount_only: list[AmountOnlyCredit] = []
    for t in bank.transactions:
        day = _iso(t.date)
        credit = _decimal(t.credit)
        if not _usable(t) or t.direction != "credit" or credit is None or not window.contains(day):
            continue
        kind = "net" if credit == facts.net else "gross" if facts.gross is not None and credit == facts.gross else None
        if kind is None:
            continue
        emp, salary_word, label = _evidence(t, employer, pay_month)
        if emp != "present" and not salary_word:
            amount_only.append(AmountOnlyCredit(t.index, day, t.description, credit, kind))
            continue
        continuity, detail = _balance_continuity(bank, t, credit)
        c = Candidate(t.index, day, t.description, credit, _decimal(t.balance), list(t.lines), kind, emp, salary_word, label, continuity, detail)
        if kind == "gross":
            c.discrepancies.append("amount_equals_gross_not_net")
        if emp in ("absent", "partial"):
            # Partial employer matching is deferred: a narration with only some of the employer's
            # tokens is treated exactly like one with none. `employer_evidence: partial` is diagnostic.
            c.discrepancies.append("employer_not_named_in_narration")
        if label in ("other_month", "mixed"):
            c.discrepancies.append(f"narration_names_{'another' if label == 'other_month' else 'more than one'}_month")
        if continuity == "fail":
            c.discrepancies.append("balance_continuity_failed")
        candidates.append(c)
    candidates.sort(key=lambda c: (tuple(-r for r in c.rank), c.date, c.index))
    if amount_only:
        flags.append(f"exact_amount_without_employer_or_salary_evidence: {len(amount_only)} credit(s), not matched")
    if coverage.status == "incomplete":
        flags.append("window_coverage_incomplete: a candidate could lie in the part of the window that was not read")

    if not candidates:
        if amount_only:
            reasons.append("amount_match_without_employer_or_salary_evidence")
            return result("inconclusive", window=window, coverage=coverage, amount_only=amount_only)
        if coverage.status == "incomplete":
            reasons.append("no_candidate_in_covered_part_of_window")
            return result("inconclusive", window=window, coverage=coverage)
        reasons.append("no_credit_in_window_matches_net_or_gross_with_supporting_evidence")
        return result("not_found", window=window, coverage=coverage)

    best = [c for c in candidates if c.rank == candidates[0].rank]
    if len(best) > 1:
        reasons.append(f"{len(best)}_candidates_share_the_best_rank")
        return result("ambiguous", window=window, coverage=coverage, candidates=candidates, amount_only=amount_only)
    chosen = best[0]
    if len(candidates) > 1:
        flags.append(f"other_candidates_in_window: {len(candidates) - 1}, ranked lower")
    if coverage.status == "incomplete":
        reasons.append("window_coverage_incomplete")
        reasons.extend(chosen.discrepancies)
        return result("provisional_match", window=window, coverage=coverage, match=chosen, candidates=candidates, amount_only=amount_only)
    if chosen.discrepancies:
        reasons.extend(chosen.discrepancies)
        return result("matched_with_discrepancy", window=window, coverage=coverage, match=chosen, candidates=candidates, amount_only=amount_only)
    reasons.append("net_amount_employer_named" + ("_salary_word" if chosen.salary_keyword else ""))
    return result("matched", window=window, coverage=coverage, match=chosen, candidates=candidates, amount_only=amount_only)
