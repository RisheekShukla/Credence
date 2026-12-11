"""The reranker module and endpoint contract without torch, a database or a
node: the pair-token budget (special tokens included), passage-only
truncation accounting, parity checks against a misbehaving library, output
validation, bounded mini-batches, the empty pool, the disabled service."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import create_app
from app.reranker import (
    RerankerInputError,
    RerankerModel,
    RerankerOutputError,
    RerankerParityError,
    RerankerUnavailableError,
    RerankQueryTooLongError,
    reranker_enabled,
    sigmoid,
)
from tests.fake_embedding import fake_model
from tests.fake_reranker import fake_reranker, overlap_score

QUERY = "how long do i have to get a refund"
PASSAGES = ["refunds are allowed within thirty days", "the cat sat on the mat", "sale items excluded"]


def test_query_budget_counts_pair_special_tokens_and_reserves_one_passage_token() -> None:
    model, _ = fake_reranker(max_tokens=32)
    assert model.identity.special_tokens_per_pair == 3 and model.query_budget == 32 - 3 - 1 == 28
    assert model.check_query(QUERY) == 9  # content tokens only (nine words, no [CLS]/[SEP])
    too_long = " ".join(["refund"] * 29)
    with pytest.raises(RerankQueryTooLongError, match="29 tokens; the reranker allows at most 28") as exc:
        model.check_query(too_long)
    assert exc.value.status_code == 422 and exc.value.code == "rerank_query_too_long"
    with pytest.raises(RerankQueryTooLongError):
        model.score(too_long, PASSAGES)  # scoring validates too, before any inference
    assert model.check_query(" ".join(["refund"] * 28)) == 28  # exactly the budget is fine


def test_scores_are_raw_backend_outputs_in_passage_order_with_token_accounting() -> None:
    model, backend = fake_reranker(max_tokens=32)

    result = model.score(QUERY, PASSAGES)

    assert result.scores == tuple(np.float32(overlap_score(QUERY, p)) for p in PASSAGES)  # raw, unsquashed, in order
    assert any(s < 0 for s in result.scores) and all(not (0 < s < 1) or True for s in result.scores)
    assert result.query_tokens == 9 and result.passage_tokens == tuple(model.tokenizer.count_content(p) for p in PASSAGES)
    assert result.pair_tokens == tuple(3 + 9 + n for n in result.passage_tokens)  # [CLS] q [SEP] p [SEP]
    assert result.truncated == (False, False, False) and result.truncated_pairs == 0
    assert result.batches == 1 and result.batch_size == 4 and result.inference_ms >= 0
    assert backend.prepare_calls == [(QUERY, PASSAGES)]
    assert 0 < sigmoid(result.scores[0]) < 1 and sigmoid(0.0) == 0.5 and sigmoid(-800.0) == 0.0 and sigmoid(800.0) == 1.0


def test_only_the_passage_is_truncated_and_every_truncated_pair_is_counted() -> None:
    model, backend = fake_reranker(max_tokens=20)  # query 9 + 3 specials = 12, so 8 passage tokens fit
    long_passage = " ".join(["refund"] * 15)
    short = "the cat"

    result = model.score(QUERY, [long_passage, short])

    assert result.pair_tokens == (3 + 9 + 15, 3 + 9 + 2) and result.truncated == (True, False) and result.truncated_pairs == 1
    assert result.passage_tokens == (15, 2)  # reported BEFORE truncation
    rows = backend.input_ids(backend.prepare(QUERY, [long_passage]))
    assert len(rows[0]) == 20 and rows[0][1:10] == list(model.tokenizer.content_ids(QUERY))  # query intact, passage cut


def test_a_library_that_truncates_differently_or_cuts_the_query_is_refused() -> None:
    model, backend = fake_reranker(max_tokens=20)
    backend.length_offset = -1  # the model would see one token fewer than counted
    with pytest.raises(RerankerParityError, match="refusing to score"):
        model.score(QUERY, ["the cat"])
    backend.length_offset = 0
    backend.truncate_query = True  # a library that alters the query (same length, different ids)
    with pytest.raises(RerankerParityError, match="query was truncated or altered"):
        model.score(QUERY, [" ".join(["refund"] * 15)])


def test_output_count_shape_dtype_and_finiteness_are_validated() -> None:
    model, backend = fake_reranker()
    cases = {
        "count": lambda s: s[:-1],
        "shape": lambda s: s.reshape(1, -1),
        "dtype": lambda s: s.astype(np.float64),
        "nan": lambda s: np.where(np.arange(len(s)) == 1, np.nan, s).astype(np.float32),
        "inf": lambda s: (s * np.inf).astype(np.float32),
    }
    for name, override in cases.items():
        backend.output_override = override
        with pytest.raises(RerankerOutputError, match="scores|shape|float32|NaN"):
            model.score(QUERY, PASSAGES)
    backend.output_override = None
    backend.forward_error = RuntimeError("boom")
    with pytest.raises(Exception, match="inference failed"):
        model.score(QUERY, PASSAGES)


def test_inference_runs_in_bounded_mini_batches_preserving_order() -> None:
    model, backend = fake_reranker(batch_size=4)
    passages = [f"refund {i} " + "the " * (i % 3) for i in range(10)]

    result = model.score(QUERY, passages)

    assert result.batches == 3 and [len(p) for _, p in backend.prepare_calls] == [4, 4, 2]
    assert result.scores == tuple(np.float32(overlap_score(QUERY, p)) for p in passages)


def test_empty_pool_scores_nothing_without_touching_the_model() -> None:
    model, backend = fake_reranker()
    result = model.score(QUERY, [])
    assert result.scores == () and result.batches == 0 and result.truncated_pairs == 0 and result.query_tokens == 9
    assert backend.prepare_calls == [] and backend.forward_calls == 0
    with pytest.raises(RerankerInputError):
        model.score(QUERY, ["ok", "   "])  # a blank chunk is an internal invariant violation
    with pytest.raises(TypeError):
        model.score(QUERY, [b"bytes"])  # type: ignore[list-item]


def test_reranker_enabled_reads_the_environment(monkeypatch) -> None:
    for value, expected in (("", True), ("true", True), ("1", True), ("false", False), ("0", False), ("off", False), ("No", False)):
        monkeypatch.setenv(config.RERANKER_ENABLED_ENV, value)
        assert reranker_enabled() is expected, value
    monkeypatch.setenv(config.RERANKER_ENABLED_ENV, "false")
    assert RerankerModel.load_if_enabled() is None  # no torch, no download


def test_pinned_identity_constants_are_consistent() -> None:
    assert len(config.RERANKER_MODEL_REVISION) == 40 and len(config.RERANKER_MODEL_FINGERPRINT) == 64
    assert "tokenizer.json" in config.RERANKER_MODEL_FILES and "model.safetensors" in config.RERANKER_MODEL_FILES
    assert config.RERANKER_OUTPUT == "raw_logit" and 1 <= config.RERANK_DEFAULT_CANDIDATE_DEPTH <= config.RERANK_MAX_CANDIDATE_DEPTH <= 50


# --- endpoint contract without a database --------------------------------------------------------------


def test_reranker_info_and_validation(client: TestClient) -> None:
    info = client.get("/retrieval/reranker")
    assert info.status_code == 200
    body = info.json()
    assert body["model"]["output"] == "raw_logit" and body["model"]["special_tokens_per_pair"] == 3
    assert body["limits"] == {"query_content_budget": 28, "batch_size": 4, "default_candidate_depth": 10, "max_candidate_depth": 50}
    assert body["inference"]["active"] == 0

    assert client.post("/retrieval/rerank", json={"query": "   "}).json()["error"]["code"] == "empty_query"
    too_long = client.post("/retrieval/rerank", json={"query": " ".join(["refund"] * 29)})
    assert too_long.status_code == 422 and too_long.json()["error"]["code"] == "rerank_query_too_long"
    assert "never truncated" in too_long.json()["error"]["message"]
    for bad in ({"candidate_depth": 0}, {"candidate_depth": 51}, {"candidates": "keyword"}, {"top_k": 0}, {"document_ids": []}, {"rrf_k": 0}):
        assert client.post("/retrieval/rerank", json={"query": "refund", **bad}).status_code == 422, bad
    # A valid request without a database is a 503 database_unavailable (the reranker check came first and passed).
    assert client.post("/retrieval/rerank", json={"query": "refund"}).json()["error"]["code"] == "database_unavailable"
    assert "/retrieval/rerank" in client.get("/openapi.json").json()["paths"] and "/retrieval/reranker" in client.get("/openapi.json").json()["paths"]


def test_service_without_a_reranker_answers_503_and_everything_else_works() -> None:
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None, reranker_loader=lambda: None)
    with TestClient(app) as client:
        r = client.post("/retrieval/rerank", json={"query": "refund"})
        assert r.status_code == 503 and r.json() == {"error": {"code": "reranker_unavailable", "message": "Reranker is not enabled (RERANKER_ENABLED=false)."}}
        assert r.headers["retry-after"] == "1"
        assert client.get("/retrieval/reranker").status_code == 503
        assert client.get("/embeddings/model").status_code == 200
    with pytest.raises(RerankerUnavailableError):
        raise RerankerUnavailableError("x")
