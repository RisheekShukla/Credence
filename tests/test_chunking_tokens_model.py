"""Token-aware chunking with the real BAAI/bge-small-en-v1.5 tokenizer and model.
Opt-in: `pytest -m model`. Uses a synthetic lending-policy PDF built in memory."""

import pytest

from app import config
from app.chunking import ChunkingConfig, TokenChunkingConfig, chunk_pages
from app.embedding import EmbeddingModel, resolve_model_dir, shared_tokenizer
from app.extraction import extract_pages_with_layout
from app.tokenization import ModelTokenizer
from tests.pdf_builders import build_pdf, sectioned_page

pytestmark = pytest.mark.model

POLICY_PROSE = (
    "Applicants must provide the three most recent salary slips and bank statements "
    "covering the last six months. Self-employed applicants must instead provide two "
    "years of audited financial statements and income tax returns. Income from "
    "overtime, bonuses and commissions is counted at fifty percent of the two-year "
    "average. Rental income is counted at seventy percent of the lease amount, net "
    "of any outstanding mortgage on the rented property. "
) * 6

RATE_ROWS = [
    f"Tier {i % 4 + 1} | {3.5 + i * 0.25:.2f}% | Rs {1_000_000 + i * 125_000:,} "
    f"| FOIR 0.{50 + i % 6} | LTV {70 + i % 3 * 5}% | {12 + i}-{36 + i} mo"
    for i in range(24)
]


@pytest.fixture(scope="module")
def tok() -> ModelTokenizer:
    return ModelTokenizer.from_model_dir(resolve_model_dir().path, config.EMBEDDING_MAX_TOKENS)


@pytest.fixture(scope="module")
def model() -> EmbeddingModel:
    return EmbeddingModel.load()


@pytest.fixture(scope="module")
def policy():
    pdf = build_pdf(
        sectioned_page(("1. Income Requirements", 18), (POLICY_PROSE, 10)),
        sectioned_page(("2. Rate Table", 18), ("\n".join(RATE_ROWS), 9)),
    )
    pairs = extract_pages_with_layout(pdf)
    return [p for p, _ in pairs], {lay.page_number: lay for _, lay in pairs}


def test_character_chunking_of_a_rate_table_exceeds_the_model_limit(policy, tok) -> None:
    """The problem token mode solves: a 1500-character table chunk is ~700 tokens."""
    pages, layouts = policy
    result = chunk_pages(pages, ChunkingConfig(), layouts)

    counts = [tok.count(c.text) for c in result.chunks]
    assert max(counts) > config.EMBEDDING_MAX_TOKENS, counts


def test_token_chunks_fit_recount_exactly_and_embed(policy, tok, model) -> None:
    pages, layouts = policy
    result = chunk_pages(pages, TokenChunkingConfig(), layouts, tok)

    assert len(result.chunks) >= 3
    for chunk in result.chunks:
        assert chunk.token_count == model.count_document_tokens(chunk.text)
        assert chunk.token_count <= config.DEFAULT_CHUNK_MAX_TOKENS
    embedded = model.embed_documents([c.text for c in result.chunks])  # would raise if over limit
    assert embedded.token_counts == tuple(c.token_count for c in result.chunks)


def test_prose_chunks_end_on_sentences_and_table_chunks_on_rows(policy, tok) -> None:
    pages, layouts = policy
    result = chunk_pages(pages, TokenChunkingConfig(), layouts, tok)

    prose = [c for c in result.chunks if c.page_start == 1 and c.page_end == 1]
    table = [c for c in result.chunks if c.page_start == 2]
    assert prose and table
    for chunk in prose[:-1]:  # the last one ends where the section ends
        assert chunk.text.endswith(".")
    for chunk in table:
        assert chunk.text.endswith("mo")


def test_overlap_is_at_most_50_tokens_and_repeats_previous_tail(policy, tok) -> None:
    pages, layouts = policy
    result = chunk_pages(pages, TokenChunkingConfig(), layouts, tok)

    seen = 0
    for prev, chunk in zip(result.chunks, result.chunks[1:]):
        overlap = [s for s in chunk.segments if getattr(s, "role", None) == "overlap"]
        if not overlap:
            continue
        seen += 1
        prefix = chunk.text[: overlap[-1].chunk_end]
        assert prev.text.endswith(prefix)
        assert tok.count(prefix) - tok.special_tokens_per_input <= config.DEFAULT_CHUNK_OVERLAP_TOKENS
    assert seen >= 1


def test_real_offsets_index_the_original_text_including_non_ascii(tok) -> None:
    text = "Héllo, WORLD! naïve café İstanbul straße ß 東京 3.14 Rs 1,000,000"
    encoded = tok.encode(text)

    pieces = [text[a:b] for (a, b), special in zip(encoded.offsets, encoded.special_mask) if not special]
    assert "".join(pieces).replace(" ", "") == text.replace(" ", "")


def test_shared_tokenizer_is_the_model_tokenizer(model) -> None:
    shared = shared_tokenizer()
    assert shared is shared_tokenizer()  # created once
    for text in ("Refunds are allowed.", POLICY_PROSE[:300], RATE_ROWS[0]):
        assert shared.count(text) == model.count_document_tokens(text)


def test_query_content_budget_is_502(model) -> None:
    assert model.tokenizer.content_budget == 510
    assert model.query_content_budget == 502
    # A query using exactly the budget is accepted; one more token is not.
    assert model.count_query_tokens(" ".join(["word"] * 502)) == 512
    assert model.count_query_tokens(" ".join(["word"] * 503)) == 513
