"""Transaction dates for bank statements. Pure.

A statement prints every date in ONE format. The format is established once,
from the whole document, and only from unambiguous evidence:

* a month name (`05 Mar 2026`, `5-March-2026`, `Mar 05, 2026`) or an ISO date
  (`2026-03-05`) is unambiguous on its own;
* a purely numeric date (`05/03/2026`) is day-first or month-first; the
  statement decides it only if at least one of its dates has a first field > 12
  (day-first) or a second field > 12 (month-first). If no date settles it, or
  the evidence conflicts, the format stays `undetermined` and every date is
  returned as null with its printed text kept. Nothing is guessed.
* a two-digit year (`05/03/26`) is expanded only when the statement period
  (printed on the statement, both years known) contains the expanded year;
  otherwise the date is null.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

from app.findoc.normalize import MONTHS

DateFormat = Literal["dmy_text", "mdy_text", "ymd", "dmy_numeric", "mdy_numeric", "undetermined"]

_SEP = r"[\s\-/.,]+"
_DMY_TEXT = re.compile(rf"^(\d{{1,2}}){_SEP}([A-Za-z]{{3,9}})\.?{_SEP}((?:19|20)?\d{{2}})(?![\d])")
_MDY_TEXT = re.compile(rf"^([A-Za-z]{{3,9}})\.?{_SEP}(\d{{1,2}}){_SEP}((?:19|20)?\d{{2}})(?![\d])")
_YMD = re.compile(r"^((?:19|20)\d{2})[\-/.](\d{1,2})[\-/.](\d{1,2})(?![\d])")
_NUMERIC = re.compile(r"^(\d{1,2})[\-/.](\d{1,2})[\-/.]((?:19|20)?\d{2})(?![\d])")


@dataclass(frozen=True)
class DateToken:
    """A date-looking token at the start of a line, before the format is known."""

    text: str
    kind: Literal["text", "ymd", "numeric"]
    a: int
    """First numeric field (day or month for numeric; day for dmy_text; month for mdy_text)."""
    b: int
    """Second numeric field."""
    year: int
    """As printed: 4 digits, or 2 digits (< 100) when the statement prints two-digit years."""
    text_format: DateFormat | None = None
    """For kind == "text": dmy_text or mdy_text, fixed by the token itself."""


def match_date(text: str) -> DateToken | None:
    """The date at the start of a line, if the line starts with something date-shaped."""
    m = _YMD.match(text)
    if m:
        return DateToken(m.group(0), "ymd", int(m.group(2)), int(m.group(3)), int(m.group(1)))
    m = _DMY_TEXT.match(text)
    if m and m.group(2).casefold() in MONTHS:
        return DateToken(m.group(0), "text", int(m.group(1)), MONTHS[m.group(2).casefold()], int(m.group(3)), "dmy_text")
    m = _MDY_TEXT.match(text)
    if m and m.group(1).casefold() in MONTHS:
        return DateToken(m.group(0), "text", MONTHS[m.group(1).casefold()], int(m.group(2)), int(m.group(3)), "mdy_text")
    m = _NUMERIC.match(text)
    if m:
        return DateToken(m.group(0), "numeric", int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return None


def establish_format(tokens: list[DateToken]) -> DateFormat:
    """One format for the statement, from unambiguous evidence only."""
    kinds = {t.kind for t in tokens}
    if not tokens or len(kinds) != 1:
        return "undetermined"
    kind = next(iter(kinds))
    if kind == "ymd":
        return "ymd"
    if kind == "text":
        formats = {t.text_format for t in tokens}
        return next(iter(formats)) if len(formats) == 1 else "undetermined"  # type: ignore[return-value]
    day_first = any(t.a > 12 for t in tokens)
    month_first = any(t.b > 12 for t in tokens)
    if day_first and not month_first:
        return "dmy_numeric"
    if month_first and not day_first:
        return "mdy_numeric"
    return "undetermined"


@dataclass(frozen=True)
class StatementPeriod:
    start: date
    end: date


def _year(token: DateToken, period: StatementPeriod | None) -> int | None:
    if token.year >= 100:
        return token.year
    if period is None:
        return None
    candidates = [y for y in range(period.start.year, period.end.year + 1) if y % 100 == token.year]
    return candidates[0] if len(candidates) == 1 else None


def parse_date(token: DateToken, fmt: DateFormat, period: StatementPeriod | None = None) -> date | None:
    """The calendar date of a token under the established format; None when the
    format is undetermined, the token does not fit it, the two-digit year cannot
    be placed in the statement period, or the day does not exist."""
    if fmt == "undetermined":
        return None
    year = _year(token, period)
    if year is None:
        return None
    if fmt == "ymd":
        month, day = (token.a, token.b) if token.kind == "ymd" else (None, None)
    elif fmt in ("dmy_text", "mdy_text"):
        if token.kind != "text" or token.text_format != fmt:
            return None
        day, month = (token.a, token.b) if fmt == "dmy_text" else (token.b, token.a)
    elif fmt == "dmy_numeric":
        day, month = (token.a, token.b) if token.kind == "numeric" else (None, None)
    else:  # mdy_numeric
        month, day = (token.a, token.b) if token.kind == "numeric" else (None, None)
    if month is None or day is None:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


_PERIOD = re.compile(r"(\d{1,2}[\s\-/.]+[A-Za-z]{3,9}[\s\-/.,]+(?:19|20)\d{2}|(?:19|20)\d{2}-\d{1,2}-\d{1,2}|\d{1,2}[\-/.]\d{1,2}[\-/.](?:19|20)\d{2})")


def parse_period(text: str) -> StatementPeriod | None:
    """`Statement period: 01 Mar 2026 to 31 Mar 2026` → the two dates, when both
    are present and unambiguous on their own (month name, ISO, or numeric with
    a day > 12 that settles the order within the pair). Otherwise None."""
    found = _PERIOD.findall(text)
    if len(found) < 2:
        return None
    tokens = [match_date(f) for f in found[:2]]
    if any(t is None for t in tokens):
        return None
    fmt = establish_format([t for t in tokens if t is not None])
    dates = [parse_date(t, fmt) for t in tokens if t is not None]
    if any(d is None for d in dates) or dates[0] > dates[1]:  # type: ignore[operator]
        return None
    return StatementPeriod(dates[0], dates[1])  # type: ignore[arg-type]
