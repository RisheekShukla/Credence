"""Deterministic salary arithmetic. Pure, Decimal only, reports and never corrects.

Three checks: Σ earnings = gross, Σ deductions = total deductions,
gross − total deductions = net. A check runs only on values that were parsed
AND verified on their source line; otherwise it is `not_checked` with the
reason. An empty line-item list is never treated as a sum of zero: the check
is `not_checked` ("no ... line items"). A `pass` means the printed figures are
arithmetically consistent with the line items that were extracted; it does
not prove that every line item on the slip was captured, which only the
evaluation against ground truth can tell.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from app.findoc.normalize import format_amount

CheckResult = Literal["pass", "fail", "not_checked"]

RECONCILIATION_NOTE = (
    "pass = the printed figures are arithmetically consistent with the extracted line items; it does not prove that every line item was captured. "
    "Values that were not verified on their source line are excluded, never corrected."
)


@dataclass(frozen=True)
class Operand:
    """An amount as it enters reconciliation: parsed value (None if missing or
    unparsed) and whether it was verified on its source line."""

    value: Decimal | None
    verified: bool
    label: str

    @property
    def usable(self) -> bool:
        return self.value is not None and self.verified


@dataclass(frozen=True)
class Check:
    name: str
    result: CheckResult
    computed: str | None
    reported: str | None
    difference: str | None
    """computed − reported, as printed; None unless both sides exist."""
    reason: str | None


@dataclass(frozen=True)
class Reconciliation:
    checks: tuple[Check, ...]
    reconciled: bool
    """True only when every check passed."""
    note: str = RECONCILIATION_NOTE


def _blocked(operands: list[Operand], what: str) -> str | None:
    if not operands:
        return f"no {what} line items"
    bad = [o.label for o in operands if not o.usable]
    if bad:
        return f"{what} line item(s) not usable: {', '.join(bad)}"
    return None


def _total_blocked(total: Operand) -> str | None:
    if total.value is None:
        return f"{total.label} missing or unparsed"
    if not total.verified:
        return f"{total.label} not verified on its source line"
    return None


def _compare(name: str, computed: Decimal, reported: Decimal) -> Check:
    diff = computed - reported
    return Check(name, "pass" if diff == 0 else "fail", format_amount(computed), format_amount(reported), format_amount(diff), None)


def reconcile(earnings: list[Operand], deductions: list[Operand], gross: Operand, total_deductions: Operand, net: Operand) -> Reconciliation:
    checks: list[Check] = []

    reason = _blocked(earnings, "earnings") or _total_blocked(gross)
    if reason:
        checks.append(Check("earnings_sum_equals_gross", "not_checked", None, format_amount(gross.value), None, reason))
    else:
        checks.append(_compare("earnings_sum_equals_gross", sum((o.value for o in earnings), Decimal(0)), gross.value))  # type: ignore[arg-type]

    reason = _blocked(deductions, "deductions") or _total_blocked(total_deductions)
    if reason:
        checks.append(Check("deductions_sum_equals_total", "not_checked", None, format_amount(total_deductions.value), None, reason))
    else:
        checks.append(_compare("deductions_sum_equals_total", sum((o.value for o in deductions), Decimal(0)), total_deductions.value))  # type: ignore[arg-type]

    reason = _total_blocked(gross) or _total_blocked(total_deductions) or _total_blocked(net)
    if reason:
        checks.append(Check("gross_minus_deductions_equals_net", "not_checked", None, format_amount(net.value), None, reason))
    else:
        checks.append(_compare("gross_minus_deductions_equals_net", gross.value - total_deductions.value, net.value))  # type: ignore[operator]

    return Reconciliation(tuple(checks), all(c.result == "pass" for c in checks))
