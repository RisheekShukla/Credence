"""Deterministic normalization of printed values. Pure.

An amount string is accepted only when the WHOLE token is a number in a
recognised printed form (western `85,000.00`, Indian `1,23,456.00`, plain
`85000`, a currency mark before, `/-` after, parentheses for negatives).
Anything else returns None: the raw string is kept and reported as unparsed,
never guessed. Verification against a document line compares complete
monetary values (every numeric token of the line parsed the same way), never
digit substrings, so `85,000.00` is not "found" inside `1,85,000.00` and `8,500`
is not confused with `85,000`.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

CURRENCY_MARKS: dict[str, str] = {
    "₹": "INR", "rs": "INR", "rs.": "INR", "inr": "INR", "rupees": "INR", "rupee": "INR",
    "$": "USD", "usd": "USD", "us$": "USD", "dollars": "USD",
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "£": "GBP", "gbp": "GBP", "pounds": "GBP",
}

_AMOUNT = re.compile(r"^\(?\s*([-+])?\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*\)?$")
_NUMERIC_TOKEN = re.compile(r"(?<![\w.])\d+(?:,\d+)*(?:\.\d+)?(?![\w])")
_CURRENCY_PREFIX = re.compile(r"^(₹|rs\.?|inr|us\$|usd|\$|€|eur|£|gbp)\s*", re.IGNORECASE)
_TRAILING = re.compile(r"\s*(/-|/=)\s*$")
_WS = re.compile(r"\s+")

MONTHS = {name: i for i, name in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"], start=1)}
MONTHS.update({name[:3]: i for name, i in list(MONTHS.items())})
MONTHS["sept"] = 9

_MONTH_NAME_YEAR = re.compile(r"\b([A-Za-z]{3,9})\.?,?[\s\-/]+((?:19|20)\d{2})\b")
_NUMERIC_MONTH_YEAR = re.compile(r"\b(0?[1-9]|1[0-2])[\-/]((?:19|20)\d{2})\b")
_YEAR_MONTH = re.compile(r"\b((?:19|20)\d{2})[\-/](0?[1-9]|1[0-2])\b")


def normalize_text(value: str | None) -> str:
    return _WS.sub(" ", (value or "")).strip().casefold()


def parse_amount(raw: str | None) -> Decimal | None:
    """`Rs. 85,000.00` → 85000.00; `1,23,456` → 123456.00; `(1,000)` → -1000.00;
    `12,500/-` → 12500.00. More than two decimals, words, or anything that is not
    one complete number → None."""
    if raw is None:
        return None
    text = _TRAILING.sub("", raw.strip())
    text = _CURRENCY_PREFIX.sub("", text).strip()
    m = _AMOUNT.match(text)
    if not m:
        return None
    sign, digits = m.group(1), m.group(2)
    negative = sign == "-" or (text.startswith("(") and text.endswith(")"))
    if "," in digits and not _grouping_ok(digits.split(".")[0]):
        return None
    if "." in digits and len(digits.split(".")[1]) > 2:
        return None
    try:
        value = Decimal(digits.replace(",", "")).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None
    return -value if negative else value


def _grouping_ok(integer: str) -> bool:
    """Western (3,3,3) or Indian (3 then 2s) grouping; anything else is not a printed amount."""
    groups = integer.split(",")
    if any(not g for g in groups) or len(groups[0]) > 3:
        return False
    rest = groups[1:]
    return all(len(g) == 3 for g in rest) or (len(rest[-1]) == 3 and all(len(g) == 2 for g in rest[:-1]))


def money_values(line: str) -> set[Decimal]:
    """Every complete numeric token of a line, parsed as an amount."""
    found: set[Decimal] = set()
    for m in _NUMERIC_TOKEN.finditer(line):
        value = parse_amount(m.group(0))
        if value is not None:
            found.add(value)
            found.add(-value)  # a bracketed or dashed negative prints the digits without the sign
    return found


def format_amount(value: Decimal | None) -> str | None:
    return None if value is None else f"{value:.2f}"


def parse_currency(raw: str | None) -> str | None:
    if not raw:
        return None
    key = normalize_text(raw)
    if key in CURRENCY_MARKS:
        return CURRENCY_MARKS[key]
    if re.fullmatch(r"[a-z]{3}", key):
        return key.upper()
    return None


def parse_period(raw: str | None) -> str | None:
    """`March 2026`, `Mar-2026`, `03/2026`, `2026-03` → `2026-03`. Searches inside
    the string so `Pay period: March 2026 (01/03/2026 to 31/03/2026)` works.
    Two-digit years and day-first dates are not guessed."""
    if not raw:
        return None
    for m in _MONTH_NAME_YEAR.finditer(raw):
        month = MONTHS.get(m.group(1).casefold())
        if month:
            return f"{m.group(2)}-{month:02d}"
    m = _YEAR_MONTH.search(raw)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"
    m = _NUMERIC_MONTH_YEAR.search(raw)
    if m:
        return f"{m.group(2)}-{int(m.group(1)):02d}"
    return None
