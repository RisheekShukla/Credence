"""Unit tests for app.chunking on hand-built pages (no PDF needed)."""

import itertools

import pytest

from app.chunking import (
    Chunk,
    ChunkingConfig,
    ChunkingResult,
    SeparatorSegment,
    SourceSegment,
    chunk_pages,
)
from app.extraction import LayoutLine, PageLayout, PageText

BODY = 11.0
WORDS = (
    "Rules apply to every account. Exceptions are listed separately! "
    "Does this clause cover refunds? It does, within thirty days. "
)


def make_page(
    number: int,
    lines: list[tuple[str, float | None]],
    needs_ocr: bool = False,
) -> tuple[PageText, PageLayout]:
    """Page text is the lines joined by newlines; lines with a font size get a
    LayoutLine (one block per line), lines with None get no layout hint."""
    text, layout_lines, pos = "", [], 0
    for i, (line, size) in enumerate(lines):
        if i:
            text += "\n"
            pos += 1
        text += line
        if size is not None and line.strip():
            layout_lines.append(LayoutLine(pos, pos + len(line), size, i))
        pos += len(line)
    return PageText(number, text, needs_ocr), PageLayout(number, tuple(layout_lines))


def run(pages_and_layouts, max_chars=1500, overlap_chars=200) -> ChunkingResult:
    pages = [p for p, _ in pages_and_layouts]
    layouts = {lay.page_number: lay for _, lay in pages_and_layouts}
    return chunk_pages(pages, ChunkingConfig(max_chars, overlap_chars), layouts)


def sources(chunk: Chunk, role: str | None = None) -> list[SourceSegment]:
    return [
        s
        for s in chunk.segments
        if isinstance(s, SourceSegment) and (role is None or s.role == role)
    ]


def heading_texts(chunk: Chunk) -> list[str]:
    return [h.text for h in chunk.heuristic_headings]


def assert_no_text_lost(pages: list[PageText], result: ChunkingResult) -> None:
    """Independent of verify_chunks: body text, in order, equals each page's
    non-whitespace content."""
    for page in pages:
        body = "".join(
            page.text[s.start : s.end]
            for c in result.chunks
            for s in sources(c, "body")
            if s.page_number == page.page_number
        )
        assert "".join(body.split()) == "".join(page.text.split())


# --- Short pages and pages spanning --------------------------------------------------


def test_short_pages_merge_into_one_chunk_spanning_pages() -> None:
    pages = [make_page(n, [(f"Short page {n}.", BODY)]) for n in (1, 2, 3)]

    result = run(pages)

    assert len(result.chunks) == 1
    chunk = result.chunks[0]
    assert chunk.text == "Short page 1.\nShort page 2.\nShort page 3."
    assert (chunk.page_start, chunk.page_end) == (1, 3)
    assert [s.page_number for s in sources(chunk)] == [1, 2, 3]
    assert [s.text for s in chunk.segments if isinstance(s, SeparatorSegment)] == ["\n", "\n"]


def test_section_spanning_pages_keeps_heading_and_page_range() -> None:
    pages = [
        make_page(1, [("Preface text on page one.", BODY)]),
        make_page(2, [("Refund Policy", 20.0), ("Refunds are allowed.", BODY)]),
        make_page(3, [("This continues the refund section.", BODY)]),
    ]

    result = run(pages)

    first, second = result.chunks
    assert heading_texts(first) == []
    assert heading_texts(second) == ["Refund Policy"]
    assert (second.page_start, second.page_end) == (2, 3)
    assert second.text.endswith("This continues the refund section.")


# --- Long sections, size limit and overlap -------------------------------------------


def test_long_section_respects_max_chars_including_overlap() -> None:
    page = make_page(1, [(WORDS * 30, BODY)])

    result = run([page], max_chars=200, overlap_chars=50)

    assert len(result.chunks) > 5
    for prev, chunk in itertools.pairwise(result.chunks):
        assert len(chunk.text) <= 200
        overlap = sources(chunk, "overlap")
        assert overlap, "every follow-on chunk in a section starts with overlap"
        overlap_len = overlap[-1].chunk_end
        assert overlap_len <= 50
        assert prev.text.endswith(chunk.text[:overlap_len])
        assert not chunk.text[0].isspace()
    assert_no_text_lost([page[0]], result)


def test_overlap_segments_trace_to_original_page_offsets() -> None:
    page_one = make_page(1, [(WORDS * 3, BODY)])
    page_two = make_page(2, [(WORDS * 3, BODY)])

    result = run([page_one, page_two], max_chars=160, overlap_chars=60)

    texts = {1: page_one[0].text, 2: page_two[0].text}
    overlap_segments = [s for c in result.chunks for s in sources(c, "overlap")]
    assert overlap_segments
    for chunk in result.chunks:
        for seg in sources(chunk):
            assert texts[seg.page_number][seg.start : seg.end] == chunk.text[
                seg.chunk_start : seg.chunk_end
            ]


def test_unbreakable_text_is_hard_cut_and_makes_progress() -> None:
    page = make_page(1, [("x" * 1000, BODY)])

    result = run([page], max_chars=60, overlap_chars=20)

    assert all(len(c.text) <= 60 for c in result.chunks)
    assert sum(s.end - s.start for c in result.chunks for s in sources(c, "body")) == 1000
    assert all(not sources(c, "overlap") for c in result.chunks)  # no word boundary


@pytest.mark.parametrize(("max_chars", "overlap_chars"), [(50, 0), (50, 25), (97, 13), (400, 200)])
def test_invariants_hold_across_configs(max_chars: int, overlap_chars: int) -> None:
    pages = [
        make_page(1, [("Terms", 18.0), (WORDS * 4, BODY), ("Exceptions", 18.0), (WORDS, BODY)]),
        make_page(2, [("plain line without layout", None), ("y" * 130, BODY)]),
        make_page(3, [("   ", None)]),
        make_page(4, [("Appendix", 18.0), ("Last words.", BODY)]),
    ]

    result = run(pages, max_chars, overlap_chars)  # verify_chunks runs inside

    assert all(len(c.text) <= max_chars for c in result.chunks)
    assert_no_text_lost([p for p, _ in pages], result)


# --- Headings (best-effort) ----------------------------------------------------------


def test_headings_detected_by_font_size_with_nesting() -> None:
    page = make_page(
        1,
        [
            ("Part A", 24.0),
            ("Intro body.", BODY),
            ("Section 1", 18.0),
            ("Section one body.", BODY),
            ("Section 2", 18.0),
            ("Section two body.", BODY),
        ],
    )

    result = run([page])

    assert [heading_texts(c) for c in result.chunks] == [
        ["Part A"],
        ["Part A", "Section 1"],
        ["Part A", "Section 2"],
    ]
    section_one = result.chunks[1].heuristic_headings[1]
    assert (section_one.level, section_one.method) == (2, "font_size")
    assert page[0].text[section_one.start : section_one.end] == "Section 1"


# --- Heading-only sections (chunker version 2) -------------------------------------------


def test_title_followed_directly_by_a_subheading_opens_the_subsections_first_chunk() -> None:
    """The corpus shape: a level-1 title, then immediately a level-2 heading.
    Version 1 made the title its own chunk; now it opens the first chunk of 1.1."""
    page = make_page(
        1,
        [
            ("Credence Lending Policy Manual, Part 1", 24.0),
            ("1.1 Minimum Age", 18.0),
            ("Applicants must be at least 21 years old.", BODY),
            ("1.2 Tenure", 18.0),
            ("Six months with the current employer.", BODY),
        ],
    )

    result = run([page])

    assert [heading_texts(c) for c in result.chunks] == [
        ["Credence Lending Policy Manual, Part 1", "1.1 Minimum Age"],
        ["Credence Lending Policy Manual, Part 1", "1.2 Tenure"],
    ]
    first = result.chunks[0]
    assert first.text == "Credence Lending Policy Manual, Part 1\n1.1 Minimum Age\nApplicants must be at least 21 years old."
    title = sources(first, "body")[0]
    assert page[0].text[title.start : title.end] == "Credence Lending Policy Manual, Part 1"
    assert result.chunks[1].text.startswith("1.2 Tenure")
    assert_no_text_lost([page[0]], result)


def test_nested_heading_chain_folds_into_the_first_section_with_body() -> None:
    page = make_page(
        1,
        [
            ("Part A", 30.0),
            ("Chapter 1", 24.0),
            ("1.1 Scope", 18.0),
            ("This policy applies to every unsecured personal loan.", BODY),
        ],
    )

    result = run([page])

    (chunk,) = result.chunks
    assert heading_texts(chunk) == ["Part A", "Chapter 1", "1.1 Scope"]
    assert chunk.text == "Part A\nChapter 1\n1.1 Scope\nThis policy applies to every unsecured personal loan."
    assert [h.level for h in chunk.heuristic_headings] == [1, 2, 3]


def test_multiline_title_merges_as_one_heading() -> None:
    """A wrapped title (two large-font lines in one block) is a single heading
    unit after `_detect_headings`; the merge treats it as one heading-only
    section, and HeadingRef.text keeps the line break of the source."""
    title_1, title_2, heading, body = "Credence Lending Policy Manual, Part 1: Personal Loan", "Eligibility Policy", "1.1 Age", (WORDS * 2).strip()
    text = "\n".join([title_1, title_2, heading, body])
    a, b, c = len(title_1), len(title_1) + 1 + len(title_2), len(title_1) + len(title_2) + 2 + len(heading)
    layout = PageLayout(
        1,
        (
            LayoutLine(0, a, 24.0, 0),
            LayoutLine(a + 1, b, 24.0, 0),  # same block, same size: wrapped heading
            LayoutLine(b + 1, c, 18.0, 1),
            LayoutLine(c + 1, len(text), BODY, 2),
        ),
    )
    page = PageText(1, text, False)

    result = chunk_pages([page], ChunkingConfig(), {1: layout})

    (chunk,) = result.chunks
    assert heading_texts(chunk) == ["Credence Lending Policy Manual, Part 1: Personal Loan\nEligibility Policy", "1.1 Age"]
    assert chunk.text == text
    assert_no_text_lost([page], result)


def test_empty_section_followed_by_a_sibling_is_not_merged() -> None:
    """1.2 has no body and 1.3 is a sibling, not a child: merging them would put
    1.2's heading under 1.3's content. It stays its own chunk."""
    page = make_page(
        1,
        [
            ("1.1 Age", 18.0),
            ("Applicants must be at least 21 years old on the application date.", BODY),
            ("1.2 Reserved", 18.0),
            ("1.3 Tenure", 18.0),
            ("Six months with the current employer are required.", BODY),
        ],
    )

    result = run([page])

    assert [(heading_texts(c), c.text) for c in result.chunks] == [
        (["1.1 Age"], "1.1 Age\nApplicants must be at least 21 years old on the application date."),
        (["1.2 Reserved"], "1.2 Reserved"),
        (["1.3 Tenure"], "1.3 Tenure\nSix months with the current employer are required."),
    ]


def test_heading_only_section_before_an_outer_heading_or_at_the_end_stays_standalone() -> None:
    page = make_page(
        1,
        [
            ("Part A", 24.0),
            ("1.1 Age", 18.0),
            ("Applicants must be at least 21 years old on the application date.", BODY),
            ("1.2 Reserved", 18.0),  # followed by a level-1 heading: not nested, not merged
            ("Part B", 24.0),  # title with nothing after it: stays standalone
        ],
    )

    result = run([page])

    assert [(heading_texts(c), c.text) for c in result.chunks] == [
        (["Part A", "1.1 Age"], "Part A\n1.1 Age\nApplicants must be at least 21 years old on the application date."),
        (["Part A", "1.2 Reserved"], "1.2 Reserved"),
        (["Part B"], "Part B"),
    ]
    assert_no_text_lost([page[0]], result)


def test_merged_section_longer_than_the_limit_still_splits_within_the_limit() -> None:
    page = make_page(1, [("Part A", 24.0), ("1.1 Rules", 18.0), (WORDS * 6, BODY)])

    result = run([page], max_chars=200, overlap_chars=40)

    assert len(result.chunks) > 1
    assert result.chunks[0].text.startswith("Part A\n1.1 Rules\n")
    assert all(len(c.text) <= 200 for c in result.chunks)
    assert all(heading_texts(c) == ["Part A", "1.1 Rules"] for c in result.chunks)
    assert not sources(result.chunks[0], "overlap") and sources(result.chunks[1], "overlap")
    assert_no_text_lost([page[0]], result)


def test_uniform_font_produces_no_headings() -> None:
    page = make_page(1, [("Chapter 1", BODY), ("Some body text.", BODY), ("Scope", BODY)])

    result = run([page])

    assert all(c.heuristic_headings == () for c in result.chunks)


def test_no_layout_means_no_headings() -> None:
    page = PageText(1, "Chapter 1\nSome body text.", False)

    result = chunk_pages([page], ChunkingConfig())

    assert result.chunks[0].heuristic_headings == ()
    assert result.chunks[0].text == "Chapter 1\nSome body text."


def test_long_large_font_line_is_not_a_heading() -> None:
    page = make_page(1, [("Big " * 40, 20.0), (WORDS * 3, BODY)])

    result = run([page])

    assert all(c.heuristic_headings == () for c in result.chunks)


def test_overlap_never_crosses_a_heading() -> None:
    page = make_page(
        1, [("First", 20.0), (WORDS * 5, BODY), ("Second", 20.0), ("Tail text.", BODY)]
    )

    result = run([page], max_chars=200, overlap_chars=80)

    second_section = [c for c in result.chunks if heading_texts(c) == ["Second"]]
    assert second_section and second_section[0].text.startswith("Second")
    assert not sources(second_section[0], "overlap")


# --- Skipped pages, unlocated text, determinism, config ------------------------------


def test_skipped_and_ocr_flagged_pages_are_explicit() -> None:
    pages = [
        make_page(1, [("Real text.", BODY)]),
        make_page(2, [("", None)], needs_ocr=True),
        make_page(3, [(" \n\t ", None)]),
        make_page(4, [("Hi", BODY)], needs_ocr=True),
    ]

    result = run(pages)

    assert [(s.page_number, s.reason, s.needs_ocr) for s in result.skipped_pages] == [
        (2, "no_extractable_text", True),
        (3, "no_extractable_text", False),
    ]
    assert result.ocr_flagged_pages == (4,)


def test_text_without_layout_hints_is_still_chunked() -> None:
    page_text, _ = make_page(1, [("Located line.", BODY), ("Unlocated line.", None)])
    partial = PageLayout(1, (LayoutLine(0, 13, BODY, 0),))

    result = chunk_pages([page_text], ChunkingConfig(), {1: partial})

    assert result.chunks[0].text == "Located line.\nUnlocated line."


def test_identical_input_gives_identical_output() -> None:
    pages = [make_page(n, [("Heading", 20.0), (WORDS * 4, BODY)]) for n in (1, 2)]

    first, second = run(pages, 150, 40), run(pages, 150, 40)

    assert first == second
    assert [c.chunk_id for c in first.chunks] == [
        f"c{i:04d}" for i in range(1, len(first.chunks) + 1)
    ]


@pytest.mark.parametrize(
    ("max_chars", "overlap_chars"), [(49, 0), (20_001, 0), (100, 51), (100, -1)]
)
def test_invalid_config_is_rejected(max_chars: int, overlap_chars: int) -> None:
    with pytest.raises(ValueError):
        ChunkingConfig(max_chars, overlap_chars)


def test_pages_out_of_order_are_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_pages([PageText(2, "b", False), PageText(1, "a", False)])
