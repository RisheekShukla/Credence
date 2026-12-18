"""Deterministic aggregates over the parsed transactions. Pure, Decimal only.

Only `ok` transactions with a direction and a balance (`usable`) are summed;
ambiguous transactions and unparsed rows are counted as EXCLUDED, never as
zero, and every total says how many transactions it rests on. Monthly figures
cover dated transactions only (an undetermined date format leaves everything
in `undated`). Category totals exist only when classification ran and cover
`classified` transactions only. These are descriptive figures for a reviewer,
computed by code, not by the model, and never a decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from app.findoc.bank_statement import Transaction
from app.findoc.classify import Classification
from app.findoc.normalize import format_amount


@dataclass
class Totals:
    transactions: int = 0
    credits: int = 0
    debits: int = 0
    total_credits: str = "0.00"
    total_debits: str = "0.00"
    net: str = "0.00"


@dataclass
class Extreme:
    index: int
    amount: str
    description: str


@dataclass
class Aggregates:
    basis: Totals
    excluded_ambiguous: int
    excluded_unparsed_rows: int
    by_month: dict[str, Totals]
    undated: int
    by_category: dict[str, Totals] | None
    unclassified: int | None
    largest_credit: Extreme | None
    largest_debit: Extreme | None
    note: str = ("Totals cover parsed transactions with one direction and a balance; ambiguous transactions and unparsed rows are excluded, "
                 "never counted as zero. See coverage before reading these as the account's activity.")


def _totals(txns: list[Transaction]) -> Totals:
    credits = [t.credit for t in txns if t.credit is not None]
    debits = [t.debit for t in txns if t.debit is not None]
    tc, td = sum(credits, Decimal(0)), sum(debits, Decimal(0))
    return Totals(len(txns), len(credits), len(debits), format_amount(tc) or "0.00", format_amount(td) or "0.00", format_amount(tc - td) or "0.00")


def aggregate(transactions: list[Transaction], unparsed_rows: int, classifications: dict[int, Classification] | None) -> Aggregates:
    usable = [t for t in transactions if t.usable]
    by_month: dict[str, list[Transaction]] = {}
    undated = 0
    for t in usable:
        if t.date is None:
            undated += 1
        else:
            by_month.setdefault(t.date.strftime("%Y-%m"), []).append(t)
    by_category: dict[str, Totals] | None = None
    unclassified: int | None = None
    if classifications is not None:
        groups: dict[str, list[Transaction]] = {}
        unclassified = 0
        for t in usable:
            c = classifications.get(t.index)
            if c is not None and c.status == "classified" and c.category:
                groups.setdefault(c.category, []).append(t)
            else:
                unclassified += 1
        by_category = {k: _totals(v) for k, v in sorted(groups.items())}
    credits = [t for t in usable if t.credit is not None]
    debits = [t for t in usable if t.debit is not None]
    largest_credit = max(credits, key=lambda t: (t.credit, -t.index)) if credits else None
    largest_debit = max(debits, key=lambda t: (t.debit, -t.index)) if debits else None
    return Aggregates(
        _totals(usable), sum(1 for t in transactions if not t.usable), unparsed_rows,
        {k: _totals(v) for k, v in sorted(by_month.items())}, undated, by_category, unclassified,
        Extreme(largest_credit.index, format_amount(largest_credit.credit) or "", largest_credit.description) if largest_credit else None,
        Extreme(largest_debit.index, format_amount(largest_debit.debit) or "", largest_debit.description) if largest_debit else None,
    )
