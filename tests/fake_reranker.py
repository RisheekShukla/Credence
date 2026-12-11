"""Offline stand-in for the cross-encoder: the fake embedding tokenizer extended
with a BERT pair template, and a backend whose scores are a deterministic
function of the texts. No torch, no network."""

import threading

import numpy as np
from tokenizers import processors

from app.reranker import ModelFile, PairTokenizer, RerankerIdentity, RerankerModel
from tests.fake_embedding import VOCAB, bert_like_tokenizer


def pair_tokenizer(max_tokens: int = 32) -> PairTokenizer:
    tok = bert_like_tokenizer()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", VOCAB["[CLS]"]), ("[SEP]", VOCAB["[SEP]"])],
    )
    return PairTokenizer(tok, max_tokens)


def overlap_score(query: str, passage: str) -> float:
    """Shared lowercase words minus a small length penalty: deterministic, ties
    are possible on purpose, negative values are possible (a raw logit is)."""
    q, p = set(query.lower().split()), passage.lower().split()
    return float(sum(1 for w in p if w in q) - 0.01 * len(p) - 1.0)


class FakeRerankerBackend:
    """Prepares with its own pair tokenizer (passage-only truncation), reports the
    real row lengths and ids, scores deterministically. Knobs break it."""

    def __init__(self, max_tokens: int = 32) -> None:
        self.max_tokens = max_tokens
        self._tok = pair_tokenizer(max_tokens)
        self.prepare_calls: list[tuple[str, list[str]]] = []
        self.forward_calls = 0
        self.forward_error: Exception | None = None
        self.output_override = None  # callable(scores) -> array
        self.truncate_query = False  # simulate a library that alters the query ids (same length)
        self.length_offset = 0  # simulate a library that truncates differently than counted
        self.forward_delay = 0.0
        self._active = 0
        self.max_concurrent = 0
        self._guard = threading.Lock()

    def prepare(self, query: str, passages: list[str]):
        self.prepare_calls.append((query, list(passages)))
        rows = []
        for p in passages:
            ids = list(self._tok.pair_ids(query, p))
            if len(ids) > self.max_tokens:  # passage-only truncation: drop passage tokens before the final [SEP]
                excess = len(ids) - self.max_tokens
                ids = ids[: len(ids) - 1 - excess] + ids[-1:]
            if self.truncate_query:
                ids = ids[:1] + [VOCAB["[UNK]"]] + ids[2:]  # first query token replaced
            rows.append(ids)
        lengths = [len(r) + self.length_offset for r in rows]
        return {"query": query, "passages": list(passages), "rows": rows, "lengths": lengths}

    def input_lengths(self, features) -> list[int]:
        return list(features["lengths"])

    def input_ids(self, features) -> list[list[int]]:
        return [list(r) for r in features["rows"]]

    def forward(self, features) -> np.ndarray:
        with self._guard:
            self._active += 1
            self.max_concurrent = max(self.max_concurrent, self._active)
            self.forward_calls += 1
        try:
            if self.forward_delay:
                import time

                time.sleep(self.forward_delay)
            if self.forward_error:
                raise self.forward_error
            scores = np.asarray([overlap_score(features["query"], p) for p in features["passages"]], dtype=np.float32)
            return self.output_override(scores) if self.output_override else scores
        finally:
            with self._guard:
                self._active -= 1


def identity(max_tokens: int = 32) -> RerankerIdentity:
    return RerankerIdentity(
        name="fake-reranker", source="local_path", path="memory", revision=None, revision_verified=False,
        fingerprint="1" * 64, files=(ModelFile("tokenizer.json", 1, "1" * 64),), max_tokens=max_tokens,
        special_tokens_per_pair=3, output="raw_logit", library_versions=(),
    )


def fake_reranker(max_tokens: int = 32, batch_size: int = 4) -> tuple[RerankerModel, FakeRerankerBackend]:
    backend = FakeRerankerBackend(max_tokens)
    model = RerankerModel(backend, pair_tokenizer(max_tokens), identity(max_tokens), batch_size=batch_size)
    return model, backend
