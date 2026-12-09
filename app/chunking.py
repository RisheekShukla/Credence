"""Structure-aware chunking over extracted pages. Pure, deterministic, no I/O.

Invariants (enforced at runtime by `verify_chunks`):
  1. len(chunk.text) <= config.max_chars, overlap and separators included.
  2. chunk.text is exactly the concatenation of its segments, in order.
  3. Every SourceSegment satisfies
       pages[page_number].text[start:end] == chunk.text[chunk_start:chunk_end]
     for both "body" and "overlap" roles.
  4. SeparatorSegments are the only inserted text, and are " " or "\\n".
  5. Every non-whitespace character of every page appears in exactly one
     "body" segment (no text lost, none duplicated outside of overlap).
  6. Overlap is a leading prefix that exactly repeats the previous chunk's
     tail, never crosses a heading-started section, and is <= overlap_chars.
  7. Chunk IDs are c0001, c0002, ... in page/offset order.

Two sizing modes share everything above. `ChunkingConfig` measures chunks in
characters. `TokenChunkingConfig` measures them in the embedding model's own
tokens (a `ChunkTokenizer` must be supplied); then invariant 1 becomes
  1'. chunk.token_count == tokenizer.count(chunk.text) <= config.max_tokens,
where the count is exactly what the model will receive, special tokens
included. Token mode plans cuts from per-line token offsets but trusts only a
full recount of the assembled chunk; a chunk that recounts too long is
shortened, never truncated by the model.

Headings are a best-effort font-size heuristic (see `heuristic_headings`);
they are never inferred from text patterns and never guaranteed.

Sections. Every detected heading starts a section, and chunks never span two
sections. A section that holds nothing but headings (a document title
immediately followed by its first sub-heading, say) is not chunked on its own:
it is merged into the next section when that section is nested under it, so
the title text opens the first chunk of the first sub-section instead of being
a 15-20-token chunk of its own (`_merge_heading_only_sections`, chunker
version 2). A heading-only section followed by a sibling or a higher-level
heading, or ending the document, stays standalone: nothing unrelated is ever
merged. config.CHUNKER_VERSION names the algorithm for stored documents.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from app.config import (
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_MAX_TOKENS,
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_TARGET_TOKENS,
    HEADING_FONT_RATIO,
    HEADING_MAX_CHARS,
    MAX_CHUNK_MAX_CHARS,
    MIN_CHUNK_MAX_CHARS,
    MIN_CHUNK_TARGET_TOKENS,
)
from app.errors import InvalidChunkingConfigError
from app.extraction import LayoutLine, PageLayout, PageText
from app.tokenization import TokenizedText

SegmentRole = Literal["body", "overlap"]
SkipReason = Literal["no_extractable_text"]
SEPARATOR_TEXTS: frozenset[str] = frozenset({" ", "\n"})
_SENTENCE_END = frozenset(".!?")


# --- Public data model -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS

    def __post_init__(self) -> None:
        if not MIN_CHUNK_MAX_CHARS <= self.max_chars <= MAX_CHUNK_MAX_CHARS:
            raise InvalidChunkingConfigError(
                f"max_chars must be between {MIN_CHUNK_MAX_CHARS} and "
                f"{MAX_CHUNK_MAX_CHARS}, got {self.max_chars}."
            )
        if not 0 <= self.overlap_chars <= self.max_chars // 2:
            raise InvalidChunkingConfigError(
                f"overlap_chars must be between 0 and max_chars // 2 "
                f"({self.max_chars // 2}), got {self.overlap_chars}."
            )


@dataclass(frozen=True, slots=True)
class TokenChunkingConfig:
    """Sizes in model input tokens ([CLS]/[SEP] included), as `tokenizer.count`
    reports them. `max_tokens` is checked against the tokenizer's own hard
    limit in `chunk_pages`, because the config alone does not know the model."""

    target_tokens: int = DEFAULT_CHUNK_TARGET_TOKENS
    max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS

    def __post_init__(self) -> None:
        if self.target_tokens < MIN_CHUNK_TARGET_TOKENS:
            raise InvalidChunkingConfigError(
                f"target_tokens must be at least {MIN_CHUNK_TARGET_TOKENS}, got {self.target_tokens}."
            )
        if self.max_tokens < self.target_tokens:
            raise InvalidChunkingConfigError(
                f"max_tokens ({self.max_tokens}) must be >= target_tokens ({self.target_tokens})."
            )
        if not 0 <= self.overlap_tokens <= self.target_tokens // 2:
            raise InvalidChunkingConfigError(
                f"overlap_tokens must be between 0 and target_tokens // 2 "
                f"({self.target_tokens // 2}), got {self.overlap_tokens}."
            )


class ChunkTokenizer(Protocol):
    """What token mode needs from a tokenizer. `app.tokenization.ModelTokenizer`
    satisfies it; tests use a tiny in-memory one. Must be safe to share across
    threads (ModelTokenizer locks internally)."""

    max_tokens: int
    """Hard limit per model input, special tokens included."""
    special_tokens_per_input: int

    def encode(self, text: str) -> TokenizedText: ...

    def count(self, text: str) -> int: ...


@dataclass(frozen=True, slots=True)
class SourceSegment:
    """Text copied verbatim from a page."""

    page_number: int
    start: int  # offsets into PageText.text
    end: int
    chunk_start: int  # offsets into Chunk.text
    chunk_end: int
    role: SegmentRole


@dataclass(frozen=True, slots=True)
class SeparatorSegment:
    """Text inserted during assembly; not present at this position in the source."""

    text: str
    chunk_start: int
    chunk_end: int


Segment = SourceSegment | SeparatorSegment


@dataclass(frozen=True, slots=True)
class HeadingRef:
    """A line classified as a heading by the font-size heuristic."""

    text: str  # exact source slice
    level: int  # 1 = largest detected heading size
    page_number: int
    start: int
    end: int
    method: Literal["font_size"] = "font_size"


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    index: int  # 1-based
    text: str
    page_start: int
    page_end: int
    segments: tuple[Segment, ...]
    heuristic_headings: tuple[HeadingRef, ...]  # outermost first; may be empty
    token_count: int | None = None
    """Exact `tokenizer.count(text)` in token mode; None in character mode."""


@dataclass(frozen=True, slots=True)
class SkippedPage:
    page_number: int
    reason: SkipReason
    needs_ocr: bool


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    chunks: tuple[Chunk, ...]
    skipped_pages: tuple[SkippedPage, ...]
    ocr_flagged_pages: tuple[int, ...]  # chunked, but flagged needs_ocr


class ChunkingInvariantError(RuntimeError):
    """Internal bug: a produced chunk violates a documented invariant."""


# --- Entry point -------------------------------------------------------------------


def chunk_pages(
    pages: Sequence[PageText],
    config: ChunkingConfig | TokenChunkingConfig | None = None,
    layouts: Mapping[int, PageLayout] | None = None,
    tokenizer: ChunkTokenizer | None = None,
) -> ChunkingResult:
    """Chunk pages (in order). `layouts` (keyed by page_number) is optional;
    without it, no headings are detected and every line is plain text.

    The type of `config` selects the mode: `ChunkingConfig` (default) sizes
    chunks in characters and ignores `tokenizer`; `TokenChunkingConfig` sizes
    them in tokens and requires one."""
    config = config or ChunkingConfig()
    layouts = layouts or {}
    if isinstance(config, TokenChunkingConfig):
        if tokenizer is None:
            raise TypeError("TokenChunkingConfig requires a tokenizer.")
        if config.max_tokens > tokenizer.max_tokens:
            raise InvalidChunkingConfigError(
                f"max_tokens ({config.max_tokens}) exceeds the model limit "
                f"({tokenizer.max_tokens})."
            )
        if config.target_tokens - tokenizer.special_tokens_per_input < 2:
            raise InvalidChunkingConfigError(
                "target_tokens leaves no room for content after special tokens."
            )
    _check_page_order(pages)
    texts = {page.page_number: page.text for page in pages}

    units: list[_Unit] = []
    skipped: list[SkippedPage] = []
    ocr_flagged: list[int] = []
    for page in pages:
        page_units = _page_units(page, layouts.get(page.page_number), len(units))
        if not page_units:
            skipped.append(
                SkippedPage(page.page_number, "no_extractable_text", page.needs_ocr)
            )
            continue
        if page.needs_ocr:
            ocr_flagged.append(page.page_number)
        units.extend(page_units)

    units, headings = _detect_headings(units, texts)

    chunks: list[Chunk] = []
    for path, section_units in _merge_heading_only_sections(_sections(units, headings), headings):
        if isinstance(config, TokenChunkingConfig):
            assert tokenizer is not None
            chunks.extend(
                _chunk_section_tokens(
                    path, section_units, texts, config, tokenizer, len(chunks) + 1
                )
            )
        else:
            chunks.extend(
                _chunk_section(path, section_units, texts, config, len(chunks) + 1)
            )

    verify_chunks(chunks, pages, config, tokenizer)
    return ChunkingResult(tuple(chunks), tuple(skipped), tuple(ocr_flagged))


def _check_page_order(pages: Sequence[PageText]) -> None:
    numbers = [page.page_number for page in pages]
    if any(b <= a for a, b in zip(numbers, numbers[1:])):
        raise ValueError("pages must be in strictly increasing page_number order.")


# --- Units: trimmed, non-empty lines covering all page text -----------------------


@dataclass(frozen=True, slots=True)
class _Unit:
    uid: int
    page_number: int
    start: int
    end: int
    font_size: float | None  # None = no layout information
    block_index: int | None


def _page_units(page: PageText, layout: PageLayout | None, first_uid: int) -> list[_Unit]:
    """Split the page into units. Located layout lines carry font sizes; every
    other region is split into plain lines, so no text is ever dropped."""
    text = page.text
    spans: list[tuple[int, int, float | None, int | None]] = []
    pos = 0
    for line in _valid_layout_lines(page, layout):
        spans.extend(_plain_lines(text, pos, line.start))
        trimmed = _trim(text, line.start, line.end)
        if trimmed:
            spans.append((*trimmed, line.font_size, line.block_index))
        pos = line.end
    spans.extend(_plain_lines(text, pos, len(text)))
    return [
        _Unit(first_uid + i, page.page_number, start, end, size, block)
        for i, (start, end, size, block) in enumerate(spans)
    ]


def _valid_layout_lines(page: PageText, layout: PageLayout | None) -> list[LayoutLine]:
    if layout is None:
        return []
    if layout.page_number != page.page_number:
        raise ValueError("layout page_number does not match its page.")
    valid: list[LayoutLine] = []
    prev_end = 0
    for line in sorted(layout.lines, key=lambda ln: (ln.start, ln.end)):
        # Out-of-range or overlapping hints are ignored; their text stays plain.
        if prev_end <= line.start < line.end <= len(page.text):
            valid.append(line)
            prev_end = line.end
    return valid


def _plain_lines(
    text: str, start: int, end: int
) -> list[tuple[int, int, float | None, int | None]]:
    result: list[tuple[int, int, float | None, int | None]] = []
    line_start = start
    while line_start < end:
        newline = text.find("\n", line_start, end)
        line_end = end if newline == -1 else newline
        trimmed = _trim(text, line_start, line_end)
        if trimmed:
            result.append((*trimmed, None, None))
        line_start = line_end + 1
    return result


def _trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


# --- Best-effort heading detection -------------------------------------------------


def _detect_headings(
    units: list[_Unit], texts: Mapping[int, str]
) -> tuple[list[_Unit], dict[int, HeadingRef]]:
    body_size = _body_font_size(units, texts)
    if body_size is None:
        return units, {}
    threshold = body_size * HEADING_FONT_RATIO

    def is_candidate(unit: _Unit) -> bool:
        if unit.font_size is None or unit.font_size < threshold:
            return False
        if unit.end - unit.start > HEADING_MAX_CHARS:
            return False
        return any(ch.isalnum() for ch in texts[unit.page_number][unit.start : unit.end])

    # Merge consecutive candidate lines of one wrapped heading (same block, size).
    merged: list[_Unit] = []
    flags: list[bool] = []
    for unit in units:
        candidate = is_candidate(unit)
        if candidate and merged and flags[-1]:
            prev = merged[-1]
            if (
                prev.page_number == unit.page_number
                and prev.block_index == unit.block_index
                and prev.font_size == unit.font_size
                and unit.end - prev.start <= HEADING_MAX_CHARS
            ):
                merged[-1] = replace(prev, end=unit.end)
                continue
        merged.append(unit)
        flags.append(candidate)

    sizes = sorted({u.font_size for u, f in zip(merged, flags) if f}, reverse=True)
    level_of = {size: level for level, size in enumerate(sizes, start=1)}
    headings = {
        u.uid: HeadingRef(
            text=texts[u.page_number][u.start : u.end],
            level=level_of[u.font_size],
            page_number=u.page_number,
            start=u.start,
            end=u.end,
        )
        for u, flag in zip(merged, flags)
        if flag and u.font_size is not None
    }
    return merged, headings


def _body_font_size(units: list[_Unit], texts: Mapping[int, str]) -> float | None:
    weights: Counter[float] = Counter()
    for unit in units:
        if unit.font_size is not None:
            segment = texts[unit.page_number][unit.start : unit.end]
            weights[unit.font_size] += sum(1 for ch in segment if not ch.isspace())
    if not weights:
        return None
    return max(weights.items(), key=lambda item: (item[1], -item[0]))[0]


def _sections(
    units: list[_Unit], headings: Mapping[int, HeadingRef]
) -> list[tuple[tuple[HeadingRef, ...], list[_Unit]]]:
    sections: list[tuple[tuple[HeadingRef, ...], list[_Unit]]] = []
    stack: list[HeadingRef] = []
    path: tuple[HeadingRef, ...] = ()
    current: list[_Unit] = []
    for unit in units:
        heading = headings.get(unit.uid)
        if heading is not None:
            if current:
                sections.append((path, current))
            while stack and stack[-1].level >= heading.level:
                stack.pop()
            stack.append(heading)
            path, current = tuple(stack), []
        current.append(unit)
    if current:
        sections.append((path, current))
    return sections


_Section = tuple[tuple[HeadingRef, ...], list[_Unit]]


def _merge_heading_only_sections(
    sections: Sequence[_Section], headings: Mapping[int, HeadingRef]
) -> list[_Section]:
    """Fold a section made only of heading lines into the section that follows
    it, provided that section is nested under it (its heading path extends the
    heading-only section's path). Chains fold in turn: Part > Chapter > 1.1 all
    land in 1.1's first chunk. A heading-only section followed by a sibling or
    an outer heading, or by nothing, is kept as it is.

    The merged units keep their own offsets, so every invariant about source
    coverage and traceability holds unchanged; only the section boundaries
    move, and only inward, never across unrelated sections."""
    merged: list[_Section] = []
    pending: _Section | None = None  # heading-only section waiting for a nested successor
    for path, units in sections:
        if pending is not None:
            pending_path, pending_units = pending
            if len(path) > len(pending_path) and path[: len(pending_path)] == pending_path:
                units = pending_units + units
            else:
                merged.append(pending)
            pending = None
        if all(unit.uid in headings for unit in units):
            pending = (path, units)
        else:
            merged.append((path, units))
    if pending is not None:
        merged.append(pending)
    return merged


# --- Chunk assembly ----------------------------------------------------------------


class _ChunkBuilder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.segments: list[Segment] = []
        self.uids: list[int | None] = []  # source unit per segment (None = separator)
        self.length = 0
        self.body_len = 0

    def separator_before(self, uid: int) -> str:
        """" " when continuing the same unit after a split, "\\n" between units."""
        if not self.segments:
            return ""
        last_uid = next(u for u in reversed(self.uids) if u is not None)
        return " " if uid == last_uid else "\n"

    def add_separator(self, text: str) -> None:
        self.segments.append(
            SeparatorSegment(text, self.length, self.length + len(text))
        )
        self.parts.append(text)
        self.uids.append(None)
        self.length += len(text)

    def add_source(
        self, page_number: int, start: int, end: int, source: str, role: SegmentRole, uid: int
    ) -> None:
        size = end - start
        self.segments.append(
            SourceSegment(page_number, start, end, self.length, self.length + size, role)
        )
        self.parts.append(source[start:end])
        self.uids.append(uid)
        self.length += size
        if role == "body":
            self.body_len += size

    def text(self) -> str:
        return "".join(self.parts)


def _chunk_section(
    path: tuple[HeadingRef, ...],
    units: list[_Unit],
    texts: Mapping[int, str],
    config: ChunkingConfig,
    first_index: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    builder = _ChunkBuilder()
    quarter = config.max_chars // 4
    fresh_room = config.max_chars - config.overlap_chars - 1

    def emit() -> None:
        nonlocal builder
        chunks.append(_finish(builder, path, first_index + len(chunks)))
        builder = _with_overlap(builder, config.overlap_chars, texts)

    for unit in units:
        text = texts[unit.page_number]
        pos = unit.start
        while pos < unit.end:
            before = (pos, len(chunks))
            sep = builder.separator_before(unit.uid)
            room = config.max_chars - builder.length - len(sep)
            remaining = unit.end - pos

            if remaining <= room:  # the rest of the unit fits
                if sep:
                    builder.add_separator(sep)
                builder.add_source(unit.page_number, pos, unit.end, text, "body", unit.uid)
                pos = unit.end
            elif builder.body_len > 0 and (
                room < quarter or (remaining <= fresh_room and builder.body_len >= quarter)
            ):  # start a new chunk rather than splitting needlessly
                emit()
            else:  # split the unit at the best boundary within `room`
                if room < 1:
                    raise ChunkingInvariantError("no room for source text in chunk.")
                cut = _find_cut(text, pos, pos + room)
                if sep:
                    builder.add_separator(sep)
                builder.add_source(
                    unit.page_number, pos, _rstrip(text, pos, cut), text, "body", unit.uid
                )
                pos = _skip_whitespace(text, cut, unit.end)
                emit()

            if (pos, len(chunks)) == before:
                raise ChunkingInvariantError("chunking iteration made no progress.")

    if builder.body_len > 0:
        chunks.append(_finish(builder, path, first_index + len(chunks)))
    return chunks


def _with_overlap(
    prev: _ChunkBuilder, overlap_chars: int, texts: Mapping[int, str]
) -> _ChunkBuilder:
    """New builder pre-filled with the tail of `prev`'s body text, re-traced to
    its original page offsets. Starts on a word boundary; never exceeds
    overlap_chars; never includes `prev`'s own overlap prefix."""
    nxt = _ChunkBuilder()
    if overlap_chars == 0:
        return nxt
    text = prev.text()
    body_start = next(
        seg.chunk_start
        for seg in prev.segments
        if isinstance(seg, SourceSegment) and seg.role == "body"
    )
    start = max(body_start, len(text) - overlap_chars)
    if start > body_start and not text[start - 1].isspace():
        while start < len(text) and not text[start].isspace():
            start += 1
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text):
        return nxt

    for seg, uid in zip(prev.segments, prev.uids):
        if seg.chunk_end <= start:
            continue
        if isinstance(seg, SeparatorSegment):
            nxt.add_separator(seg.text)
        else:
            assert uid is not None
            offset = max(start, seg.chunk_start) - seg.chunk_start
            nxt.add_source(
                seg.page_number,
                seg.start + offset,
                seg.end,
                texts[seg.page_number],
                "overlap",
                uid,
            )
    return nxt


def _finish(
    builder: _ChunkBuilder,
    path: tuple[HeadingRef, ...],
    index: int,
    token_count: int | None = None,
) -> Chunk:
    pages = [s.page_number for s in builder.segments if isinstance(s, SourceSegment)]
    return Chunk(
        chunk_id=f"c{index:04d}",
        index=index,
        text=builder.text(),
        page_start=min(pages),
        page_end=max(pages),
        segments=tuple(builder.segments),
        heuristic_headings=path,
        token_count=token_count,
    )


def _find_cut(text: str, lo: int, hi: int) -> int:
    """Return c in (lo, hi]: prefer a sentence end in the back half, then a
    word boundary, then a hard cut at hi. Requires hi < len(text)."""
    floor = lo + max(1, (hi - lo) // 2)
    for c in range(hi, floor - 1, -1):
        if text[c - 1] in _SENTENCE_END and text[c].isspace():
            return c
    for c in range(hi, lo, -1):
        if text[c].isspace() and not text[c - 1].isspace():
            return c
    return hi


def _rstrip(text: str, start: int, end: int) -> int:
    while end > start + 1 and text[end - 1].isspace():
        end -= 1
    return end


def _skip_whitespace(text: str, pos: int, end: int) -> int:
    while pos < end and text[pos].isspace():
        pos += 1
    return pos


# --- Token-aware chunk assembly ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Tok:
    """One model token located in the page text, plus the boundary facts the cut
    rules need. Offsets are absolute positions in texts[page_number]."""

    uid: int
    page_number: int
    start: int
    end: int
    first_in_unit: bool
    last_in_unit: bool  # a line end
    word_start: bool  # preceded by whitespace or the start of the unit
    sentence_end: bool  # ends with . ! ? and is followed by whitespace/line end


def _section_tokens(
    units: Sequence[_Unit], texts: Mapping[int, str], tokenizer: ChunkTokenizer
) -> tuple[list[_Tok], dict[int, _Unit]]:
    """Tokenize each unit (line) on its own and map every content token back to
    page offsets. A unit whose text yields no tokens (e.g. only characters the
    normalizer drops) becomes one pseudo-token, so its text is never lost."""
    toks: list[_Tok] = []
    by_uid: dict[int, _Unit] = {}
    for unit in units:
        by_uid[unit.uid] = unit
        text = texts[unit.page_number]
        encoded = tokenizer.encode(text[unit.start : unit.end])
        spans = [
            (unit.start + a, unit.start + b)
            for (a, b), special in zip(encoded.offsets, encoded.special_mask)
            if not special and b > a
        ]
        if not spans:
            spans = [(unit.start, unit.end)]
        last = len(spans) - 1
        for i, (start, end) in enumerate(spans):
            toks.append(
                _Tok(
                    uid=unit.uid,
                    page_number=unit.page_number,
                    start=start,
                    end=end,
                    first_in_unit=i == 0,
                    last_in_unit=i == last,
                    word_start=i == 0 or text[start - 1].isspace(),
                    sentence_end=text[end - 1] in _SENTENCE_END
                    and (i == last or text[end].isspace()),
                )
            )
    return toks, by_uid


def _chunk_section_tokens(
    path: tuple[HeadingRef, ...],
    units: list[_Unit],
    texts: Mapping[int, str],
    config: TokenChunkingConfig,
    tokenizer: ChunkTokenizer,
    first_index: int,
) -> list[Chunk]:
    """Walk the section's token stream, cutting chunks of about target_tokens.

    Budgets below are *content* tokens: the config's totals minus the special
    tokens the model adds. Overlap is counted inside the budget. The plan from
    per-line offsets is only a plan; every assembled chunk is recounted whole
    and shortened until it fits, so the model never sees an over-limit input."""
    toks, by_uid = _section_tokens(units, texts, tokenizer)
    specials = tokenizer.special_tokens_per_input
    budget = config.max_tokens - specials
    target = config.target_tokens - specials

    chunks: list[Chunk] = []
    pos = 0
    overlap: tuple[int, int] = (0, 0)  # [lo, hi) token indexes carried from the previous chunk
    while pos < len(toks):
        room = budget - (overlap[1] - overlap[0])
        if room < 1:
            raise ChunkingInvariantError("overlap leaves no room for body tokens.")
        take = _choose_cut(toks, pos, target - (overlap[1] - overlap[0]), room)

        while True:
            builder = _assemble_tokens(toks, by_uid, overlap, (pos, pos + take), texts)
            count = tokenizer.count(builder.text())
            if count <= config.max_tokens:
                break
            if take == 1:  # even one body token is too much: something is badly wrong
                raise ChunkingInvariantError(
                    f"chunk recounts to {count} tokens with a single body token."
                )
            take = _back_off(toks, pos, take)

        chunks.append(_finish(builder, path, first_index + len(chunks), count))
        overlap = _overlap_range(toks, pos, pos + take, config.overlap_tokens)
        pos += take
    return chunks


def _choose_cut(toks: Sequence[_Tok], pos: int, target: int, room: int) -> int:
    """How many body tokens the next chunk takes, in priority order:
    everything left if it fits; the first sentence end at or past the target;
    the last sentence end in the back half before the target; the last line
    end; the last word boundary; a hard cut at `room`."""
    remaining = len(toks) - pos
    if remaining <= room:
        return remaining
    target = max(1, min(target, room))

    for k in range(target, room + 1):
        if toks[pos + k - 1].sentence_end:
            return k
    for k in range(target - 1, max(1, target // 2) - 1, -1):
        if toks[pos + k - 1].sentence_end:
            return k
    for k in range(room, 0, -1):
        if toks[pos + k - 1].last_in_unit:
            return k
    for k in range(room, 0, -1):
        if toks[pos + k].word_start:
            return k
    return room


def _back_off(toks: Sequence[_Tok], pos: int, take: int) -> int:
    """Shorten a planned cut: to the previous word boundary if there is one,
    otherwise by a single token."""
    for k in range(take - 1, 0, -1):
        if toks[pos + k].word_start:
            return k
    return take - 1


def _overlap_range(
    toks: Sequence[_Tok], lo: int, hi: int, overlap_tokens: int
) -> tuple[int, int]:
    """The last `overlap_tokens` body tokens of [lo, hi), moved forward to start
    on a word boundary. Empty when no boundary falls inside the window."""
    start = max(lo, hi - overlap_tokens)
    while start < hi and not toks[start].word_start:
        start += 1
    return (start, hi)


def _assemble_tokens(
    toks: Sequence[_Tok],
    by_uid: Mapping[int, _Unit],
    overlap: tuple[int, int],
    body: tuple[int, int],
    texts: Mapping[int, str],
) -> _ChunkBuilder:
    """Turn token ranges into segments. Consecutive tokens of one unit become a
    single source span (so the original spacing between them is kept); a span
    that starts/ends a unit is widened to the unit's own edges, exactly as the
    character-based chunker does."""
    builder = _ChunkBuilder()
    for role, (lo, hi) in (("overlap", overlap), ("body", body)):
        i = lo
        while i < hi:
            j = i
            while j + 1 < hi and toks[j + 1].uid == toks[i].uid:
                j += 1
            first, last = toks[i], toks[j]
            unit = by_uid[first.uid]
            start = unit.start if first.first_in_unit else first.start
            end = unit.end if last.last_in_unit else last.end
            sep = builder.separator_before(first.uid)
            if sep:
                builder.add_separator(sep)
            builder.add_source(
                first.page_number, start, end, texts[first.page_number], role, first.uid
            )
            i = j + 1
    return builder


# --- Invariant verification --------------------------------------------------------


def verify_chunks(
    chunks: Sequence[Chunk],
    pages: Sequence[PageText],
    config: ChunkingConfig | TokenChunkingConfig,
    tokenizer: ChunkTokenizer | None = None,
) -> None:
    """Raise ChunkingInvariantError if any documented invariant is violated."""
    texts = {page.page_number: page.text for page in pages}
    covered = {number: bytearray(len(text)) for number, text in texts.items()}
    token_mode = isinstance(config, TokenChunkingConfig)
    if token_mode and tokenizer is None:
        raise TypeError("verifying a TokenChunkingConfig result requires the tokenizer.")

    previous: Chunk | None = None
    for expected, chunk in enumerate(chunks, start=1):
        where = f"chunk {chunk.chunk_id}"
        _verify_overlap(chunk, previous, where)
        previous = chunk
        _require(chunk.index == expected and chunk.chunk_id == f"c{expected:04d}",
                 f"{where}: non-sequential id/index")
        if token_mode:
            assert tokenizer is not None and isinstance(config, TokenChunkingConfig)
            _require(chunk.token_count is not None, f"{where}: missing token_count")
            _require(chunk.token_count == tokenizer.count(chunk.text),
                     f"{where}: token_count does not match a recount")
            _require(chunk.token_count <= config.max_tokens,
                     f"{where}: exceeds max_tokens")
        else:
            _require(chunk.token_count is None, f"{where}: token_count set in char mode")
            _require(len(chunk.text) <= config.max_chars, f"{where}: exceeds max_chars")
        _require(bool(chunk.segments), f"{where}: no segments")
        _require(isinstance(chunk.segments[0], SourceSegment)
                 and isinstance(chunk.segments[-1], SourceSegment),
                 f"{where}: must start and end with source text")

        cursor = 0
        rebuilt: list[str] = []
        source_pages: list[int] = []
        for seg in chunk.segments:
            _require(seg.chunk_start == cursor, f"{where}: segments not contiguous")
            if isinstance(seg, SeparatorSegment):
                _require(seg.text in SEPARATOR_TEXTS, f"{where}: bad separator")
                piece = seg.text
            else:
                source = texts.get(seg.page_number)
                _require(source is not None and 0 <= seg.start < seg.end <= len(source),
                         f"{where}: source span out of range")
                assert source is not None
                piece = source[seg.start : seg.end]
                source_pages.append(seg.page_number)
                if seg.role == "body":
                    marks = covered[seg.page_number]
                    for i in range(seg.start, seg.end):
                        if not source[i].isspace():
                            _require(not marks[i], f"{where}: body text duplicated")
                            marks[i] = 1
            _require(seg.chunk_end - seg.chunk_start == len(piece),
                     f"{where}: segment length mismatch")
            rebuilt.append(piece)
            cursor = seg.chunk_end
        _require("".join(rebuilt) == chunk.text, f"{where}: text != segments")
        _require((chunk.page_start, chunk.page_end)
                 == (min(source_pages), max(source_pages)),
                 f"{where}: wrong page range")

    for number, text in texts.items():
        marks = covered[number]
        for i, ch in enumerate(text):
            _require(ch.isspace() or bool(marks[i]),
                     f"page {number}: source text at offset {i} not in any chunk")


def _verify_overlap(chunk: Chunk, previous: Chunk | None, where: str) -> None:
    """Overlap is a leading prefix that repeats exactly the tail of the previous
    chunk: same text, and its source positions end where the previous chunk's
    last source segment ends."""
    overlap = [
        s for s in chunk.segments if isinstance(s, SourceSegment) and s.role == "overlap"
    ]
    if overlap and previous is not None:
        prefix_len = overlap[-1].chunk_end
        _require(previous.text.endswith(chunk.text[:prefix_len]),
                 f"{where}: overlap text is not the previous chunk's tail")
        last_prev = previous.segments[-1]
        _require(isinstance(last_prev, SourceSegment)
                 and (last_prev.page_number, last_prev.end)
                 == (overlap[-1].page_number, overlap[-1].end),
                 f"{where}: overlap does not end at the previous chunk's end")
    seen_body = False
    for seg in chunk.segments:
        if not isinstance(seg, SourceSegment):
            continue
        if seg.role == "body":
            seen_body = True
            continue
        _require(not seen_body, f"{where}: overlap after body text")
        _require(previous is not None, f"{where}: overlap in first chunk")
        assert previous is not None
        _require(
            any(
                isinstance(p, SourceSegment)
                and p.role == "body"
                and p.page_number == seg.page_number
                and p.start <= seg.start
                and seg.end <= p.end
                for p in previous.segments
            ),
            f"{where}: overlap does not repeat previous chunk's body text",
        )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ChunkingInvariantError(message)
