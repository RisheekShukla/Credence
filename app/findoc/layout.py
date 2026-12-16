"""Layout-aware text reconstruction. Pure: words with boxes in, numbered lines out.

Words are clustered into rows by their vertical centre with a tolerance that
scales with the page's median word height (a fixed 4 pt works for one font
size and breaks for another), rows are ordered top to bottom, words inside a
row left to right, and a horizontal gap wider than COLUMN_GAP_FACTOR × the
median word height is rendered as a column separator (" | ") so that a label
and its amount stay visibly paired for the extraction model. Every line gets
a reference `p<page>:L<n>` that the model cites and the verifier resolves.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from app.findoc.ocr import Word

ROW_TOLERANCE_FACTOR = 0.5
"""Half the median word height: two words whose centres differ by less are on one row."""
ROW_TOLERANCE_MIN = 1.0
COLUMN_GAP_FACTOR = 2.0
COLUMN_SEPARATOR = " | "

_LINE_REF = re.compile(r"^p(\d+):L(\d+)$")


@dataclass(frozen=True)
class Line:
    page: int
    number: int
    """1-based within the page."""
    text: str
    y: float
    words: tuple[Word, ...] = ()
    """The row's words left to right (boxes kept for column assignment); empty for synthetic lines."""

    @property
    def ref(self) -> str:
        return line_ref(self.page, self.number)


def line_ref(page: int, number: int) -> str:
    return f"p{page}:L{number}"


def parse_line_ref(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    m = _LINE_REF.match(value.strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def reconstruct(page: int, words: Sequence[Word]) -> list[Line]:
    """Rows top to bottom, words left to right, column gaps marked."""
    if not words:
        return []
    median_height = median(w.height for w in words) or 1.0
    tolerance = max(ROW_TOLERANCE_MIN, median_height * ROW_TOLERANCE_FACTOR)
    gap_threshold = median_height * COLUMN_GAP_FACTOR

    rows: list[list[Word]] = []
    centres: list[float] = []
    for word in sorted(words, key=lambda w: (w.y_centre, w.x0)):
        if rows and abs(centres[-1] - word.y_centre) <= tolerance:
            rows[-1].append(word)
            centres[-1] = (centres[-1] * (len(rows[-1]) - 1) + word.y_centre) / len(rows[-1])
        else:
            rows.append([word])
            centres.append(word.y_centre)

    lines: list[Line] = []
    for number, (row, centre) in enumerate(zip(rows, centres), start=1):
        ordered = sorted(row, key=lambda w: w.x0)
        parts: list[str] = []
        for i, word in enumerate(ordered):
            if i > 0:
                parts.append(COLUMN_SEPARATOR if word.x0 - ordered[i - 1].x1 > gap_threshold else " ")
            parts.append(word.text)
        lines.append(Line(page, number, "".join(parts).strip(), centre, tuple(ordered)))
    return lines


def render_lines(lines: Sequence[Line]) -> str:
    return "\n".join(f"{line.ref}: {line.text}" for line in lines)
