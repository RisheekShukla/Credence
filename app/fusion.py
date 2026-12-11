"""Reciprocal Rank Fusion (RRF): combine the ranked lists of several retrieval
strategies by RANK, never by raw score.

    fused(chunk) = sum over strategies that returned the chunk of 1 / (k + rank)

Why ranks: cosine similarity (in [-1, 1]) and BM25 (unbounded, corpus
dependent) are not on a common scale, so adding or normalizing them is
arbitrary; ranks are comparable by construction. With k = 60 a chunk ranked 1
by both strategies scores 2/61 ≈ 0.0328, one ranked 1 by a single strategy
1/61 ≈ 0.0164, and one ranked 20 by both 2/80 = 0.0250: agreement between
strategies outweighs a lone top rank.

Rank-handling policy (documented because it decides the fused order):
  * Within one strategy a chunk contributes at most once: a repeated id keeps
    its first (best) position, later copies are dropped (`dedupe`).
  * Ids the caller has already discarded (stale: indexed but deleted from
    PostgreSQL) are removed BEFORE ranks are assigned, so a stale id at
    keyword position 1 does not push every live candidate down a rank.
  * Ranks are therefore 1-based and compact over the surviving candidates of
    that strategy, the same renumbering /retrieval/keyword applies.

Ordering of the fused list is total and deterministic: fused score desc,
number of contributing strategies desc, best single rank asc, then the
caller's tie-break key (document_id, chunk_index). Pure: no I/O.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RankedCandidate:
    chunk_id: uuid.UUID
    score: float  # the strategy's own score (cosine or BM25); informative only


@dataclass(frozen=True)
class Contribution:
    rank: int
    score: float
    rrf: float


@dataclass(frozen=True)
class FusedCandidate:
    chunk_id: uuid.UUID
    score: float  # the fused RRF score
    contributions: dict[str, Contribution]  # strategy -> contribution (only strategies that returned the chunk)

    @property
    def strategies(self) -> int:
        return len(self.contributions)

    @property
    def best_rank(self) -> int:
        return min(c.rank for c in self.contributions.values())


def dedupe(candidates: Iterable[RankedCandidate], drop: Iterable[uuid.UUID] = ()) -> list[RankedCandidate]:
    """One strategy's list with ids in `drop` removed and repeated ids reduced
    to their first occurrence; order otherwise unchanged. Ranks are the
    positions in the returned list (1-based)."""
    dropped = set(drop)
    seen: set[uuid.UUID] = set()
    out: list[RankedCandidate] = []
    for c in candidates:
        if c.chunk_id in dropped or c.chunk_id in seen:
            continue
        seen.add(c.chunk_id)
        out.append(c)
    return out


def rrf_term(k: int, rank: int) -> float:
    return 1.0 / (k + rank)


def rrf(
    by_strategy: Mapping[str, Sequence[RankedCandidate]],
    k: int,
    tie_break: Callable[[uuid.UUID], Any] = lambda chunk_id: str(chunk_id),
) -> list[FusedCandidate]:
    """Fuse already de-duplicated per-strategy lists (apply `dedupe` first).
    `tie_break(chunk_id)` returns the final ordering key for chunks whose fused
    score, strategy count and best rank are all equal (document_id, chunk_index
    in the application; the id string by default)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    fused: dict[uuid.UUID, dict[str, Contribution]] = {}
    for strategy, candidates in by_strategy.items():
        seen: set[uuid.UUID] = set()
        for position, c in enumerate(candidates, start=1):
            if c.chunk_id in seen:
                raise ValueError(f"{strategy}: chunk {c.chunk_id} appears twice; dedupe the list first")
            seen.add(c.chunk_id)
            fused.setdefault(c.chunk_id, {})[strategy] = Contribution(rank=position, score=c.score, rrf=rrf_term(k, position))
    out = [FusedCandidate(chunk_id=cid, score=sum(c.rrf for c in contribs.values()), contributions=contribs) for cid, contribs in fused.items()]
    out.sort(key=lambda f: (-f.score, -f.strategies, f.best_rank, tie_break(f.chunk_id)))
    return out
