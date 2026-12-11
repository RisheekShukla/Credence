"""Reciprocal Rank Fusion, offline: the arithmetic, de-duplication within a
strategy, the stale-drop-before-ranking policy and the total ordering."""

import uuid

import pytest

from app.fusion import Contribution, RankedCandidate, dedupe, rrf, rrf_term

A, B, X, Y, Z = (uuid.UUID(int=i) for i in range(1, 6))


def test_rrf_sums_one_over_k_plus_rank_per_strategy() -> None:
    semantic = [RankedCandidate(X, 0.84), RankedCandidate(A, 0.83), RankedCandidate(Y, 0.80), RankedCandidate(B, 0.74)]
    keyword = [RankedCandidate(A, 20.9), RankedCandidate(B, 18.3), RankedCandidate(Z, 11.1), RankedCandidate(X, 7.0)]

    fused = rrf({"semantic": semantic, "keyword": keyword}, k=60)

    assert [f.chunk_id for f in fused] == [A, X, B, Y, Z]
    a = fused[0]
    assert a.contributions == {"semantic": Contribution(2, 0.83, 1 / 62), "keyword": Contribution(1, 20.9, 1 / 61)}
    assert a.score == pytest.approx(1 / 62 + 1 / 61) and a.strategies == 2 and a.best_rank == 1
    assert fused[1].score == pytest.approx(1 / 61 + 1 / 64)  # X: semantic #1, keyword #4 = 0.03202
    assert fused[2].score == pytest.approx(1 / 64 + 1 / 62)  # B: semantic #4, keyword #2 = 0.03175 -> just below X
    assert fused[3].contributions == {"semantic": Contribution(3, 0.80, 1 / 63)} and "keyword" not in fused[3].contributions
    assert rrf_term(60, 1) == pytest.approx(0.016393, abs=1e-6)


def test_agreement_at_modest_ranks_beats_a_lone_top_rank() -> None:
    both_at_20 = rrf({"s": [RankedCandidate(uuid.UUID(int=i), 0.0) for i in range(1, 21)],
                      "k": [RankedCandidate(uuid.UUID(int=i), 0.0) for i in range(1, 21)]}, k=60)[-1]
    alone_at_1 = rrf({"s": [RankedCandidate(A, 0.99)]}, k=60)[0]
    assert both_at_20.score == pytest.approx(2 / 80) and alone_at_1.score == pytest.approx(1 / 61)
    assert both_at_20.score > alone_at_1.score


def test_single_strategy_fusion_keeps_that_strategys_order() -> None:
    fused = rrf({"semantic": [RankedCandidate(X, 0.9), RankedCandidate(A, 0.8), RankedCandidate(B, 0.7)]}, k=60)
    assert [f.chunk_id for f in fused] == [X, A, B] and [f.strategies for f in fused] == [1, 1, 1]
    assert [f.contributions["semantic"].rank for f in fused] == [1, 2, 3]


def test_dedupe_keeps_the_first_occurrence_and_drops_stale_ids_before_ranking() -> None:
    stale = uuid.UUID(int=99)
    raw = [RankedCandidate(stale, 30.0), RankedCandidate(A, 20.0), RankedCandidate(B, 18.0), RankedCandidate(A, 17.0), RankedCandidate(Z, 11.0)]

    live = dedupe(raw, drop=[stale])

    assert [c.chunk_id for c in live] == [A, B, Z] and live[0].score == 20.0  # first copy of A, stale removed, order kept
    fused = rrf({"keyword": live}, k=60)
    assert fused[0].contributions["keyword"].rank == 1  # A is rank 1: the stale id did not push it to rank 2
    with pytest.raises(ValueError, match="appears twice"):
        rrf({"keyword": raw}, k=60)  # fusing an un-deduplicated list is a programming error, not silently tolerated


def test_ordering_is_total_and_deterministic() -> None:
    # Y and Z: equal fused score, equal strategy count, equal best rank -> the caller's tie-break key decides.
    key = {Y: ("doc-b", 1), Z: ("doc-a", 7)}
    fused = rrf({"semantic": [RankedCandidate(Y, 0.5)], "keyword": [RankedCandidate(Z, 9.0)]}, k=60, tie_break=lambda cid: key[cid])
    assert [f.chunk_id for f in fused] == [Z, Y]  # doc-a before doc-b

    # Equal fused score but different strategy counts: with k=1, rank 1 alone = 1/2 and ranks (3, 3) in both = 1/4 + 1/4.
    filler = lambda n: [RankedCandidate(uuid.UUID(int=100 + n * 10 + i), 0.0) for i in range(2)]  # noqa: E731
    fused = rrf({"s": filler(1) + [RankedCandidate(B, 0.0)], "k": [RankedCandidate(A, 0.0), filler(2)[0], RankedCandidate(B, 0.0)]}, k=1)
    tied = [f for f in fused if f.score == pytest.approx(0.5)]  # B (1/4 + 1/4), A (1/2 alone) and the s-rank-1 filler (1/2 alone)
    assert [f.chunk_id for f in tied][:2] == [B, A]  # two strategies first; then best rank 1 ties, the id key puts A before the filler

    # Scores are exact sums of the terms.
    fused = rrf({"s": filler(3) + [RankedCandidate(A, 0.0)], "k": [RankedCandidate(A, 0.0)]}, k=1)
    assert fused[0].chunk_id == A and fused[0].score == pytest.approx(1 / 4 + 1 / 2)
    assert rrf({}, k=60) == []
    with pytest.raises(ValueError):
        rrf({"s": [RankedCandidate(A, 0.0)]}, k=0)
