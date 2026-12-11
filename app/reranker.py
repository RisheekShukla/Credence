"""Cross-encoder reranking: score (query, passage) pairs with a local
sequence-classification model (cross-encoder/ms-marco-MiniLM-L-6-v2, pinned).

A cross-encoder reads the query and the passage TOGETHER in one forward pass
and outputs one number per pair. It is far too slow to score a whole corpus,
so it is a second stage: a first-stage retriever (semantic, or semantic +
keyword) produces a small candidate pool and the cross-encoder reorders it.

Contract of this module (every point is verified, not assumed):

* Output is the classification head's RAW LOGIT: the model is called directly
  through `transformers`, never through sentence-transformers' CrossEncoder
  (which applies a sigmoid by default for single-label models). Load-time
  verification refuses a model whose head is not a plain linear layer with one
  output. `sigmoid(logit)` is offered to callers for readability only and is
  NOT a calibrated probability of relevance.
* The query is validated against THIS model's own tokenizer budget, special
  tokens included: at most `max_tokens - 3 - 1` content tokens (three specials
  for a pair, one token reserved for the passage). An over-budget query is a
  422, never truncated. The passage is the only side ever truncated
  (`truncation="only_second"`), and every truncated pair is counted and
  reported. The tokenizer's real behaviour is checked at load time (a long
  pair comes back exactly `max_tokens` long with the query ids intact) and
  again on every batch (actual row lengths = expected lengths, query prefix
  intact), the way the embedding module checks tokenizer parity.
* Inference runs in bounded mini-batches (`RERANKER_BATCH_SIZE`) under the
  model's own lock; the caller wraps the whole call in the shared inference
  gate so the two models never compute at the same time.
* An empty candidate list returns an empty result without touching the model.
* Every score vector is checked for count, shape, dtype and finiteness.

Importing this module does not import torch or transformers; `from_dir` does.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from tokenizers import Tokenizer

from app import config
from app.db import load_dotenv
from app.embedding import (
    ModelFile,
    file_manifest,
    library_versions,
    manifest_fingerprint,
    resolve_model_dir,
)
from app.tokenization import pipeline_config

# --- Errors --------------------------------------------------------------------------------


class RerankerError(Exception):
    status_code: int = 500
    code: str = "reranker_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class RerankerUnavailableError(RerankerError):
    """The service runs without a reranker (RERANKER_ENABLED=false)."""

    status_code = 503
    code = "reranker_unavailable"


class RerankerLoadError(RerankerError):
    status_code = 503
    code = "reranker_model_unavailable"


class RerankerVerificationError(RerankerError):
    """The loaded model or tokenizer is not the one this module was designed for."""

    code = "reranker_model_verification_failed"


class RerankQueryTooLongError(RerankerError):
    """The query alone exceeds the reranker's budget (client error: 422)."""

    status_code = 422
    code = "rerank_query_too_long"


class RerankerInputError(RerankerError):
    """A blank passage: chunks are generated internally, so this is a bug (500)."""

    code = "rerank_input_invariant_violated"


class RerankerParityError(RerankerError):
    """The model saw different tokens than this module counted (or the query was cut)."""

    code = "reranker_tokenizer_parity_violation"


class RerankerInferenceError(RerankerError):
    code = "reranker_inference_failed"


class RerankerOutputError(RerankerError):
    code = "reranker_output_invalid"


# --- Identity --------------------------------------------------------------------------------


@dataclass(frozen=True)
class RerankerIdentity:
    name: str
    source: Literal["hub", "local_path"]
    path: str
    revision: str | None
    revision_verified: bool
    fingerprint: str
    files: tuple[ModelFile, ...]
    max_tokens: int
    special_tokens_per_pair: int
    output: str
    """What `score` returns: "raw_logit" (verified at load time)."""
    library_versions: tuple[tuple[str, str], ...]


def reranker_enabled() -> bool:
    """RERANKER_ENABLED from the environment, then .env. Default: enabled."""
    load_dotenv()
    value = os.environ.get(config.RERANKER_ENABLED_ENV, "").strip().lower()
    return value not in ("0", "false", "off", "no")


def sigmoid(x: float) -> float:
    """For display only (see RERANKER_OUTPUT). Overflow-safe."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


# --- Pair tokenizer (exact counts, never truncates) --------------------------------------------


class PairTokenizer:
    """A private `tokenizers` instance with the model's exact pipeline, truncation
    and padding switched off, so every count is the full count. Pairs are
    encoded as the model does ([CLS] query [SEP] passage [SEP] for BERT)."""

    def __init__(self, tokenizer: Tokenizer, max_tokens: int) -> None:
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self._tokenizer = tokenizer
        self._lock = threading.Lock()
        self.max_tokens = max_tokens
        self.special_tokens_per_pair = tokenizer.num_special_tokens_to_add(True)
        if self.special_tokens_per_pair + 2 > max_tokens:
            raise RerankerVerificationError("special tokens leave no room for a query and a passage")

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, max_tokens: int) -> "PairTokenizer":
        path = Path(model_dir) / "tokenizer.json"
        if not path.is_file():
            raise RerankerVerificationError(f"missing tokenizer.json in {model_dir}")
        return cls(Tokenizer.from_file(str(path)), max_tokens)

    @property
    def query_budget(self) -> int:
        """Most content tokens a query may have: the limit minus the pair's
        special tokens minus one token reserved for the passage."""
        return self.max_tokens - self.special_tokens_per_pair - 1

    def content_ids(self, text: str) -> tuple[int, ...]:
        """Token ids of one text WITHOUT special tokens."""
        with self._lock:
            return tuple(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def count_content(self, text: str) -> int:
        return len(self.content_ids(text))

    def pair_ids(self, query: str, passage: str) -> tuple[int, ...]:
        """The full, untruncated pair encoding, special tokens included."""
        with self._lock:
            return tuple(self._tokenizer.encode(query, passage).ids)

    def pair_count(self, query: str, passage: str) -> int:
        return len(self.pair_ids(query, passage))

    def pipeline_config(self) -> dict:
        return pipeline_config(self._tokenizer)


# --- Backend seam (real model or a test fake) --------------------------------------------------


class RerankerBackend(Protocol):
    def prepare(self, query: str, passages: list[str]) -> Any:
        """Model-ready features for the pairs (query, p) with the model library's
        own preprocessing: passage-only truncation to the model limit, padding."""

    def input_lengths(self, features: Any) -> list[int]:
        """Real number of tokens per row the forward pass will see."""

    def input_ids(self, features: Any) -> list[list[int]]:
        """Token ids per row (padded), to check that the query prefix is intact."""

    def forward(self, features: Any) -> np.ndarray:
        """Raw logits, shape (rows,), float32."""


class _TransformersBackend:
    def __init__(self, model: Any, tokenizer: Any, max_tokens: int) -> None:
        import torch

        self._model = model
        self._tokenizer = tokenizer
        self._max_tokens = max_tokens
        self._torch = torch

    def prepare(self, query: str, passages: list[str]) -> Any:
        return self._tokenizer(
            [query] * len(passages), passages,
            padding=True, truncation="only_second", max_length=self._max_tokens, return_tensors="pt",
        )

    def input_lengths(self, features: Any) -> list[int]:
        return [int(n) for n in features["attention_mask"].sum(dim=1).tolist()]

    def input_ids(self, features: Any) -> list[list[int]]:
        return [[int(i) for i in row] for row in features["input_ids"].tolist()]

    def forward(self, features: Any) -> np.ndarray:
        with self._torch.inference_mode():
            logits = self._model(**features).logits
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise RerankerOutputError(f"expected logits of shape (rows, 1), got {tuple(logits.shape)}")
        return logits[:, 0].detach().cpu().numpy()


# --- Model -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RerankResult:
    scores: tuple[float, ...]
    """Raw logits, one per passage, in the passages' order."""
    query_tokens: int
    """Content tokens of the query (no special tokens)."""
    passage_tokens: tuple[int, ...]
    """Content tokens of each passage BEFORE truncation."""
    pair_tokens: tuple[int, ...]
    """Full untruncated pair length (special tokens included) per passage."""
    truncated: tuple[bool, ...]
    """True where the pair exceeded max_tokens and the passage was cut."""
    batch_size: int
    batches: int
    inference_ms: float
    """Wall clock of preparation + forward passes, all batches (inside the gate)."""

    @property
    def truncated_pairs(self) -> int:
        return sum(1 for t in self.truncated if t)


@dataclass
class RerankerModel:
    backend: RerankerBackend
    tokenizer: PairTokenizer
    identity: RerankerIdentity
    batch_size: int = config.RERANKER_BATCH_SIZE
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def load_if_enabled(cls) -> "RerankerModel | None":
        """The app's default loader: None when RERANKER_ENABLED is false."""
        return cls.load() if reranker_enabled() else None

    @classmethod
    def load(cls, local_path: str | Path | None = None, **kwargs: Any) -> "RerankerModel":
        try:
            resolved = resolve_model_dir(
                local_path, repo_id=config.RERANKER_MODEL_NAME, revision=config.RERANKER_MODEL_REVISION,
                files=config.RERANKER_MODEL_FILES, path_env=config.RERANKER_MODEL_PATH_ENV,
            )
        except Exception as exc:  # ModelLoadError from the embedding module: re-raise as ours
            raise RerankerLoadError(str(exc)) from exc
        return cls.from_dir(resolved.path, resolved.source, **kwargs)

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        source: Literal["hub", "local_path"] = "local_path",
        *,
        batch_size: int = config.RERANKER_BATCH_SIZE,
    ) -> "RerankerModel":
        """Load from files already on disk. Never touches the network."""
        model_dir = Path(model_dir)
        try:
            files = file_manifest(model_dir, config.RERANKER_MODEL_FILES)
        except Exception as exc:
            raise RerankerLoadError(str(exc)) from exc
        fingerprint = manifest_fingerprint(files)
        matches = fingerprint == config.RERANKER_MODEL_FINGERPRINT
        if source == "hub" and not matches:
            raise RerankerVerificationError(
                "cached reranker files do not match the pinned revision's fingerprint; the cache may be corrupted or modified"
            )
        revision, verified = (config.RERANKER_MODEL_REVISION, True) if matches else (None, False)
        tokenizer = PairTokenizer.from_model_dir(model_dir, config.RERANKER_MAX_TOKENS)

        try:
            import torch  # noqa: F401  (import cost is part of load; thread count is process-global and set by the embedder)
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            hf_tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            hf_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
        except Exception as exc:
            raise RerankerLoadError(f"failed to load reranker from {model_dir}: {exc}") from exc
        hf_model.eval()  # dropout off

        _verify_model(hf_model, hf_tokenizer, tokenizer)
        identity = RerankerIdentity(
            name=config.RERANKER_MODEL_NAME,
            source=source,
            path=str(model_dir),
            revision=revision,
            revision_verified=verified,
            fingerprint=fingerprint,
            files=files,
            max_tokens=config.RERANKER_MAX_TOKENS,
            special_tokens_per_pair=tokenizer.special_tokens_per_pair,
            output=config.RERANKER_OUTPUT,
            library_versions=library_versions(),
        )
        return cls(_TransformersBackend(hf_model, hf_tokenizer, config.RERANKER_MAX_TOKENS), tokenizer, identity, batch_size)

    # Counting and validation (no inference).

    @property
    def query_budget(self) -> int:
        return self.tokenizer.query_budget

    def count_query_tokens(self, query: str) -> int:
        return self.tokenizer.count_content(query)

    def check_query(self, query: str) -> int:
        """The query's content token count, or RerankQueryTooLongError (422)."""
        n = self.count_query_tokens(query)
        if n > self.query_budget:
            raise RerankQueryTooLongError(
                f"query has {n} tokens; the reranker allows at most {self.query_budget} "
                f"({self.identity.max_tokens} per pair minus {self.identity.special_tokens_per_pair} special tokens "
                "minus 1 reserved for the passage). The query is never truncated."
            )
        return n

    # Scoring.

    def score(self, query: str, passages: Sequence[str]) -> RerankResult:
        """Raw logits for (query, passage) pairs, in order. Empty `passages`
        returns an empty result without any inference. Call inside the gate."""
        if not isinstance(query, str) or not all(isinstance(p, str) for p in passages):
            raise TypeError("query and passages must be strings")
        query_tokens = self.check_query(query)
        passages = list(passages)
        if not passages:
            return RerankResult((), query_tokens, (), (), (), self.batch_size, 0, 0.0)
        blank = [i for i, p in enumerate(passages) if not p.strip()]
        if blank:
            raise RerankerInputError(f"passage(s) at {blank} are empty")

        limit = self.identity.max_tokens
        passage_tokens = tuple(self.tokenizer.count_content(p) for p in passages)
        pair_tokens = tuple(self.tokenizer.pair_count(query, p) for p in passages)
        truncated = tuple(n > limit for n in pair_tokens)
        query_ids = list(self.tokenizer.content_ids(query))

        scores = np.empty(len(passages), dtype=np.float32)
        batches = 0
        t0 = time.perf_counter()
        with self._lock:
            for start in range(0, len(passages), self.batch_size):
                batch = passages[start : start + self.batch_size]
                expected = [min(n, limit) for n in pair_tokens[start : start + self.batch_size]]
                scores[start : start + len(batch)] = self._run_batch(query, batch, expected, query_ids)
                batches += 1
        inference_ms = (time.perf_counter() - t0) * 1000
        _check_scores(scores, len(passages))
        return RerankResult(tuple(float(s) for s in scores), query_tokens, passage_tokens, pair_tokens, truncated,
                            self.batch_size, batches, inference_ms)

    def _run_batch(self, query: str, passages: list[str], expected: list[int], query_ids: list[int]) -> np.ndarray:
        try:
            features = self.backend.prepare(query, passages)
            actual = self.backend.input_lengths(features)
            rows = self.backend.input_ids(features)
        except Exception as exc:
            raise RerankerInferenceError(f"input preparation failed: {exc}") from exc
        if actual != expected:
            raise RerankerParityError(
                f"model received {actual} tokens per pair, this module expected {expected} "
                "(passage-only truncation to the limit); refusing to score"
            )
        for row in rows:
            if row[1 : 1 + len(query_ids)] != query_ids:
                raise RerankerParityError("the query was truncated or altered in the model input; refusing to score")
        try:
            out = self.backend.forward(features)
        except RerankerError:
            raise
        except Exception as exc:
            raise RerankerInferenceError(f"inference failed: {type(exc).__name__}: {exc}") from exc
        out = np.asarray(out)
        if out.shape != (len(passages),):
            raise RerankerOutputError(f"expected {len(passages)} scores, got shape {out.shape}")
        if out.dtype != np.float32:
            raise RerankerOutputError(f"expected float32 scores, got {out.dtype}")
        return out


def _check_scores(scores: np.ndarray, count: int) -> None:
    if scores.shape != (count,):
        raise RerankerOutputError(f"expected {count} scores, got shape {scores.shape}")
    if not np.isfinite(scores).all():
        bad = np.flatnonzero(~np.isfinite(scores)).tolist()
        raise RerankerOutputError(f"scores at {bad} are NaN or infinite")


_PROBE_QUERY = "How many days do I have to return an item for a refund?"
_PROBE_PASSAGES = (
    "Refunds are allowed within thirty days of purchase when the original receipt is provided.",
    "Héllo, WORLD! naïve café İstanbul ß 東京 😀 3.14159 https://ex.com/a_b?c=1",
    "  leading and   multiple   spaces\n\nand\ttabs  ",
)


def _verify_model(hf_model: Any, hf_tokenizer: Any, tokenizer: PairTokenizer) -> None:
    """Refuse to serve unless the loaded model is a single-output, raw-logit
    sequence classifier whose tokenizer behaves exactly as this module counts."""
    import torch

    problems: list[str] = []
    cfg = hf_model.config
    if getattr(cfg, "num_labels", None) != 1:
        problems.append(f"num_labels {getattr(cfg, 'num_labels', None)} != 1 (one relevance logit per pair)")
    head = getattr(hf_model, "classifier", None)
    if not isinstance(head, torch.nn.Linear) or head.out_features != 1:
        problems.append(f"classification head {type(head).__name__} is not a plain Linear(…, 1): output would not be a raw logit")
    activation = getattr(cfg, "sbert_ce_default_activation_function", None)
    if activation is not None and not str(activation).endswith("Identity"):
        problems.append(f"model declares a default activation {activation!r}; this module serves raw logits only")
    max_pos = getattr(cfg, "max_position_embeddings", None)
    if max_pos is not None and max_pos < tokenizer.max_tokens:
        problems.append(f"max_position_embeddings {max_pos} < {tokenizer.max_tokens}")
    if getattr(hf_tokenizer, "model_max_length", tokenizer.max_tokens) < tokenizer.max_tokens:
        problems.append(f"tokenizer model_max_length {hf_tokenizer.model_max_length} < {tokenizer.max_tokens}")
    if pipeline_config(hf_tokenizer.backend_tokenizer) != tokenizer.pipeline_config():
        problems.append("tokenizer pipeline differs from the model's tokenizer")
    for passage in _PROBE_PASSAGES:  # the model's own pair encoding must equal ours, token for token
        model_ids = hf_tokenizer(_PROBE_QUERY, passage)["input_ids"]
        if list(model_ids) != list(tokenizer.pair_ids(_PROBE_QUERY, passage)):
            problems.append(f"pair token IDs differ for probe {passage[:30]!r}")
    # Truncation behaviour, observed rather than assumed: a long pair must come back
    # exactly max_tokens long, the query prefix untouched, the passage cut, [SEP] last.
    long_passage = " ".join(["processing fee"] * tokenizer.max_tokens)
    query_ids = list(tokenizer.content_ids(_PROBE_QUERY))
    encoded = hf_tokenizer(_PROBE_QUERY, long_passage, truncation="only_second", max_length=tokenizer.max_tokens)["input_ids"]
    if len(encoded) != tokenizer.max_tokens:
        problems.append(f"passage-only truncation produced {len(encoded)} tokens, expected {tokenizer.max_tokens}")
    if list(encoded[1 : 1 + len(query_ids)]) != query_ids:
        problems.append("passage-only truncation altered the query")
    if encoded and encoded[-1] != hf_tokenizer.sep_token_id:
        problems.append("truncated pair does not end with [SEP]")
    if not problems:  # one real forward pass: the output must be one raw logit per pair
        with torch.inference_mode():
            logits = hf_model(**hf_tokenizer([_PROBE_QUERY], [_PROBE_PASSAGES[0]], return_tensors="pt")).logits
        if tuple(logits.shape) != (1, 1) or not torch.isfinite(logits).all():
            problems.append(f"probe forward pass returned {tuple(logits.shape)} {logits.tolist()}, expected one finite logit")
    if problems:
        raise RerankerVerificationError("; ".join(problems))
