"""Token-aware chunking on the in-memory fake tokenizer (offline, no torch).

The fake tokenizer knows ~40 words; anything else is one [UNK] token, and
"refunds" + N * "s" tokenizes to N + 1 pieces, which gives us an unbreakable
multi-token "word" for hard-cut tests.
"""

import itertools

import pytest
from fastapi.testclient import TestClient

import app.api
from app.chunking import (
    Chunk,
    ChunkingConfig,
    ChunkingInvariantError,
    SourceSegment,
    TokenChunkingConfig,
    chunk_pages,
)
from app.embedding import ModelLoadError
from app.errors import InvalidChunkingConfigError
from app.extraction import PageText
from tests.fake_embedding import model_tokenizer
from tests.pdf_builders import build_pdf, sectioned_page, text_page
from tests.test_chunking import assert_no_text_lost, make_page, sources

BODY = 11.0
SENTENCES = "Refunds are allowed within thirty days. Sale items are excluded."
TABLE_ROWS = [f"Tier {i} | {i}.{i}% | Rs {i},000,000 | FOIR 0.{i}" for i in range(1, 13)]
LONG_WORD = "refunds" + "s" * 30  # 31 tokens, no word boundary inside


@pytest.fixture(scope="module")
def tok():
    return model_tokenizer(max_tokens=64)


def run(tok, pages_and_layouts, target=20, max_tokens=24, overlap=4):
    pages = [p for p, _ in pages_and_layouts]
    layouts = {lay.page_number: lay for _, lay in pages_and_layouts}
    return chunk_pages(pages, TokenChunkingConfig(target, max_tokens, overlap), layouts, tok)


def overlap_text(chunk: Chunk) -> str:
    ov = sources(chunk, "overlap")
    return chunk.text[: ov[-1].chunk_end] if ov else ""


def content_tokens(tok, text: str) -> int:
    return tok.count(text) - tok.special_tokens_per_input if text else 0


# --- Sizing ---------------------------------------------------------------------------


def test_every_chunk_fits_and_token_count_is_exact(tok) -> None:
    pages = [make_page(1, [(SENTENCES, BODY)] * 8)]

    result = run(tok, pages)

    assert len(result.chunks) > 1
    for chunk in result.chunks:
        assert chunk.token_count == tok.count(chunk.text) <= 24
    assert_no_text_lost([p for p, _ in pages], result)


SENTENCE_7 = "Refunds are allowed within thirty days."  # 7 content tokens, ends a sentence


def test_target_is_not_a_minimum_sentence_end_wins(tok) -> None:
    # Sentence ends fall at 7, 14, 21... content tokens. target = max = 20 total
    # (18 content): nothing ends a sentence in [18, 18], so the chunker backs up
    # to the last sentence end before the target (14) instead of filling to 18.
    pages = [make_page(1, [(SENTENCE_7, BODY)] * 6)]

    result = run(tok, pages, target=20, max_tokens=20, overlap=0)

    for chunk in result.chunks[:-1]:
        assert chunk.text.endswith("days.")
        assert chunk.token_count == 14 + 2 < 20


def test_sentence_end_past_target_is_preferred_up_to_max(tok) -> None:
    # target 10 (8 content), max 16 (14 content): the first sentence end at or
    # past the target is at 14, within the ceiling, so the chunk runs long.
    pages = [make_page(1, [(SENTENCE_7, BODY)] * 5)]

    result = run(tok, pages, target=10, max_tokens=16, overlap=0)

    assert result.chunks[0].token_count == 14 + 2
    assert result.chunks[0].text.endswith("days.")


def test_table_without_sentences_cuts_at_line_ends(tok) -> None:
    pages = [make_page(1, [(row, BODY) for row in TABLE_ROWS])]

    result = run(tok, pages, target=30, max_tokens=36, overlap=0)

    assert len(result.chunks) > 1
    row_ends = {len("\n".join(TABLE_ROWS[: i + 1])) for i in range(len(TABLE_ROWS))}
    for chunk in result.chunks:
        last_body = sources(chunk, "body")[-1]
        assert last_body.end in row_ends  # the body ends exactly where a row (unit) ends


def test_unbreakable_word_is_hard_cut_and_recounted(tok) -> None:
    pages = [make_page(1, [(LONG_WORD, BODY)])]

    result = run(tok, pages, target=10, max_tokens=12, overlap=0)

    assert len(result.chunks) >= 2
    for chunk in result.chunks:
        assert chunk.token_count == tok.count(chunk.text) <= 12
    assert_no_text_lost([p for p, _ in pages], result)
    # The tail re-tokenizes differently from the planned pieces ([UNK]); the
    # recount, not the plan, is what token_count reports.
    assert result.chunks[-1].token_count == 3


# --- Overlap --------------------------------------------------------------------------


def test_overlap_is_bounded_starts_on_a_word_and_repeats_the_tail(tok) -> None:
    pages = [make_page(1, [(SENTENCES, BODY)] * 8)]

    result = run(tok, pages, target=20, max_tokens=24, overlap=4)

    with_overlap = [c for c in result.chunks[1:] if sources(c, "overlap")]
    assert with_overlap, "expected overlap in continuation chunks"
    for prev, chunk in zip(result.chunks, result.chunks[1:]):
        ov = overlap_text(chunk)
        assert 0 < content_tokens(tok, ov) <= 4
        assert prev.text.endswith(ov)
        page = pages[0][0].text
        first = sources(chunk, "overlap")[0]
        assert first.start == 0 or page[first.start - 1].isspace()


def test_overlap_counts_inside_the_budget(tok) -> None:
    pages = [make_page(1, [(SENTENCES, BODY)] * 8)]

    result = run(tok, pages, target=20, max_tokens=24, overlap=8)

    for chunk in result.chunks:
        assert chunk.token_count <= 24  # overlap + body + specials, all included


def test_overlap_never_crosses_a_heading(tok) -> None:
    pages = [
        make_page(
            1,
            [("Rules", 20.0), (SENTENCES, BODY), (SENTENCES, BODY), ("Exceptions", 20.0), (SENTENCES, BODY)],
        )
    ]

    result = run(tok, pages, target=16, max_tokens=20, overlap=4)

    paths = [[h.text for h in c.heuristic_headings] for c in result.chunks]
    assert ["Exceptions"] in paths
    for prev, chunk in zip(result.chunks, result.chunks[1:]):
        if chunk.heuristic_headings != prev.heuristic_headings:
            assert sources(chunk, "overlap") == []


def test_title_merges_into_the_first_subsection_in_token_mode(tok) -> None:
    pages = [make_page(1, [("Refunds", 24.0), ("Sale items", 18.0), (SENTENCES, BODY), ("Excluded", 18.0), (SENTENCES, BODY)])]

    result = run(tok, pages, target=20, max_tokens=24, overlap=4)

    paths = [[h.text for h in c.heuristic_headings] for c in result.chunks]
    assert ["Refunds"] not in paths  # no title-only chunk
    assert paths[0] == ["Refunds", "Sale items"] and result.chunks[0].text.startswith("Refunds\nSale items\n")
    assert all(c.token_count == tok.count(c.text) <= 24 for c in result.chunks)
    assert_no_text_lost([p for p, _ in pages], result)


def test_merged_title_that_pushes_the_section_past_the_budget_splits_and_recounts(tok) -> None:
    """Title (2 tokens) + heading (2) + 16 tokens of body = 20 content tokens,
    but the budget is 14: the merged section must be cut, every piece
    recounted whole, the title kept with the first piece only."""
    pages = [make_page(1, [("Refunds", 24.0), ("Sale items", 18.0), (SENTENCES, BODY)])]

    result = run(tok, pages, target=12, max_tokens=16, overlap=2)

    assert len(result.chunks) >= 2
    assert result.chunks[0].text.startswith("Refunds\nSale items\n")
    assert all(c.token_count == tok.count(c.text) <= 16 for c in result.chunks)
    assert all([h.text for h in c.heuristic_headings] == ["Refunds", "Sale items"] for c in result.chunks)
    assert sum("Refunds\n" in c.text for c in result.chunks) == 1
    assert_no_text_lost([p for p, _ in pages], result)


def test_zero_overlap(tok) -> None:
    pages = [make_page(1, [(SENTENCES, BODY)] * 6)]

    result = run(tok, pages, overlap=0)

    assert all(sources(c, "overlap") == [] for c in result.chunks)


# --- Invariants, determinism, config ---------------------------------------------------


@pytest.mark.parametrize(
    "target,max_tokens,overlap",
    [(8, 8, 0), (8, 12, 4), (12, 16, 6), (20, 24, 4), (30, 60, 15), (60, 62, 0)],
)
def test_invariants_hold_across_configs(tok, target, max_tokens, overlap) -> None:
    lines = [(SENTENCES, BODY), (LONG_WORD, BODY), ("Rules", 20.0)] + [(r, BODY) for r in TABLE_ROWS]
    pages = [make_page(1, lines), make_page(2, [(SENTENCES, None)] * 3)]

    result = run(tok, pages, target, max_tokens, overlap)  # verify_chunks runs inside

    for chunk in result.chunks:
        assert chunk.token_count == tok.count(chunk.text) <= max_tokens
    assert_no_text_lost([p for p, _ in pages], result)


def test_identical_input_gives_identical_output(tok) -> None:
    pages = [make_page(1, [(SENTENCES, BODY)] * 5 + [(r, BODY) for r in TABLE_ROWS])]

    assert run(tok, pages) == run(tok, pages)


def test_char_mode_is_unchanged_and_has_no_token_count(tok) -> None:
    page = PageText(1, SENTENCES, False)

    result = chunk_pages([page], ChunkingConfig(), tokenizer=tok)  # tokenizer ignored

    assert len(result.chunks) == 1
    assert result.chunks[0].token_count is None


@pytest.mark.parametrize(
    "target,max_tokens,overlap",
    [(4, 8, 0), (20, 16, 0), (20, 24, 11), (20, 24, -1)],
)
def test_invalid_token_config_is_rejected(target, max_tokens, overlap) -> None:
    with pytest.raises(InvalidChunkingConfigError):
        TokenChunkingConfig(target, max_tokens, overlap)


def test_max_tokens_above_model_limit_is_rejected(tok) -> None:
    with pytest.raises(InvalidChunkingConfigError, match="model limit"):
        chunk_pages([PageText(1, "a", False)], TokenChunkingConfig(60, 65, 0), tokenizer=tok)


def test_token_config_requires_a_tokenizer() -> None:
    with pytest.raises(TypeError):
        chunk_pages([PageText(1, "a", False)], TokenChunkingConfig())


def test_invariant_violation_on_bad_token_count_is_detected(tok) -> None:
    from app.chunking import verify_chunks

    page = PageText(1, SENTENCES, False)
    result = chunk_pages([page], TokenChunkingConfig(20, 24, 0), tokenizer=tok)
    forged = Chunk(**{**{f: getattr(result.chunks[0], f) for f in Chunk.__slots__}, "token_count": 1})

    with pytest.raises(ChunkingInvariantError, match="recount"):
        verify_chunks([forged], [page], TokenChunkingConfig(20, 24, 0), tok)


# --- Endpoint ------------------------------------------------------------------------


@pytest.fixture
def fake_shared_tokenizer(monkeypatch, tok):
    monkeypatch.setattr(app.api, "shared_tokenizer", lambda: tok)
    return tok


def post(client: TestClient, data: bytes, **params) -> dict:
    return client.post(
        "/documents/chunk", params=params, files={"file": ("policy.pdf", data, "application/pdf")}
    )


def test_endpoint_token_mode(client: TestClient, fake_shared_tokenizer) -> None:
    pdf = build_pdf(sectioned_page(("Refund Policy", 20), (SENTENCES + " " + SENTENCES, 11)))

    response = post(client, pdf, chunk_by="tokens", target_tokens=16, max_tokens=20, overlap_tokens=4)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["config"] == {"target_tokens": 16, "max_tokens": 20, "overlap_tokens": 4}
    assert len(body["chunks"]) >= 2
    for chunk in body["chunks"]:
        assert chunk["token_count"] == fake_shared_tokenizer.count(chunk["text"]) <= 20


def test_endpoint_default_is_char_mode_with_unchanged_config_shape(client: TestClient) -> None:
    body = post(client, build_pdf(text_page(SENTENCES))).json()

    assert body["config"] == {"max_chars": 1500, "overlap_chars": 200}
    assert body["chunks"][0]["token_count"] is None


def test_endpoint_rejects_invalid_token_config(client: TestClient, fake_shared_tokenizer) -> None:
    response = post(client, build_pdf(text_page(SENTENCES)), chunk_by="tokens", target_tokens=20, max_tokens=10)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_chunking_config"


def test_endpoint_rejects_unknown_chunk_by(client: TestClient) -> None:
    response = post(client, build_pdf(text_page(SENTENCES)), chunk_by="words")

    assert response.status_code == 422


def test_endpoint_reports_unavailable_tokenizer_as_503(client: TestClient, monkeypatch) -> None:
    def boom():
        raise ModelLoadError("no model here")

    monkeypatch.setattr(app.api, "shared_tokenizer", boom)

    response = post(client, build_pdf(text_page(SENTENCES)), chunk_by="tokens")

    assert response.status_code == 503
    assert response.json() == {
        "error": {"code": "embedding_model_unavailable", "message": "Embedding model unavailable."}
    }
