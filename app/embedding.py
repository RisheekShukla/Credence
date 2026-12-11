"""Local CPU embeddings with BAAI/bge-small-en-v1.5 (Phase 3A foundation).

Not wired into the API yet. Importing this module does not import torch or
sentence-transformers; they are imported only by `EmbeddingModel.from_dir`.

Every call follows the same path:

1. Validate inputs. Queries get the instruction prepended here, by plain string
   concatenation, so counting and encoding see the identical string.
2. Count tokens with this module's own `ModelTokenizer` instance. Anything over
   the hard limit is rejected before inference. Nothing is ever truncated.
3. Under the inference lock, prepare each batch with the model library's own
   preprocessing, then compare the real per-row input lengths with the counts
   from step 2. A mismatch (including library-side truncation) is an error.
4. Forward pass in inference mode, then check shape, dtype, finiteness and
   unit length before returning.
"""

import hashlib
import os
import platform
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from app import config
from app.tokenization import ModelTokenizer, TokenizerConfigError, pipeline_config

InputKind = Literal["query", "document"]

_VERSIONED_PACKAGES = (
    "sentence-transformers",
    "transformers",
    "tokenizers",
    "torch",
    "huggingface-hub",
    "numpy",
)

_PARITY_PROBES = (
    "Refunds are allowed within thirty days.",
    "Héllo, WORLD! naïve café İstanbul ß 東京 😀 3.14159 https://ex.com/a_b?c=1",
    "  leading and   multiple   spaces\n\nand\ttabs  ",
    "x" * 150,
)
"""Inputs whose token IDs must match the model's own preprocessing at load time."""


# --- Errors ------------------------------------------------------------------------
# status_code / code are for Phase 3C's HTTP mapping; nothing is mapped yet.


class EmbeddingError(Exception):
    status_code: int = 500
    code: str = "embedding_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ModelLoadError(EmbeddingError):
    status_code = 503
    code = "embedding_model_unavailable"


class ModelVerificationError(EmbeddingError):
    """The loaded model or tokenizer is not the one we expect."""

    code = "embedding_model_verification_failed"


class EmbeddingInputError(EmbeddingError):
    """Bad input. A bad query is the client's fault (422); a bad document is a
    bug in our chunker (500), because chunks are generated internally."""

    def __init__(self, message: str, kind: InputKind) -> None:
        super().__init__(message)
        self.kind = kind
        self.status_code = 422 if kind == "query" else 500


class EmptyInputError(EmbeddingInputError):
    def __init__(self, indexes: tuple[int, ...], kind: InputKind) -> None:
        super().__init__(f"{kind} input(s) at {list(indexes)} are empty", kind)
        self.code = "empty_query" if kind == "query" else "embedding_input_invariant_violated"
        self.indexes = indexes


class TokenLimitExceededError(EmbeddingInputError):
    def __init__(
        self, violations: tuple[tuple[int, int], ...], limit: int, kind: InputKind
    ) -> None:
        detail = ", ".join(f"#{i}: {n} tokens" for i, n in violations)
        super().__init__(
            f"{kind} input(s) exceed the {limit}-token limit "
            f"(special tokens{' and instruction' if kind == 'query' else ''} included): {detail}",
            kind,
        )
        self.code = "query_too_long" if kind == "query" else "embedding_input_invariant_violated"
        self.violations = violations
        self.limit = limit


class TokenizerParityError(EmbeddingError):
    """The model received a different number of tokens than we counted."""

    code = "tokenizer_parity_violation"


class EmbeddingInferenceError(EmbeddingError):
    code = "embedding_inference_failed"


class EmbeddingOutputError(EmbeddingError):
    code = "embedding_output_invalid"


# --- Identity ------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelFile:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelIdentity:
    name: str
    source: Literal["hub", "local_path"]
    path: str
    revision: str | None
    """Commit SHA, reported only when the file fingerprint proves it."""
    revision_verified: bool
    fingerprint: str
    files: tuple[ModelFile, ...]
    dimension: int
    max_tokens: int
    special_tokens_per_input: int
    pooling: str
    normalized: bool
    query_instruction: str
    library_versions: tuple[tuple[str, str], ...]


def file_manifest(model_dir: Path, names: Sequence[str] = config.EMBEDDING_MODEL_FILES) -> tuple[ModelFile, ...]:
    files = []
    for name in sorted(names):
        path = model_dir / name
        if not path.is_file():
            raise ModelLoadError(f"model file {name} is missing from {model_dir}")
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        files.append(ModelFile(name, path.stat().st_size, digest.hexdigest()))
    return tuple(files)


def manifest_fingerprint(files: Sequence[ModelFile]) -> str:
    lines = "".join(f"{f.path}\t{f.size}\t{f.sha256}\n" for f in files)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def library_versions() -> tuple[tuple[str, str], ...]:
    versions = [("python", platform.python_version())]
    for package in _VERSIONED_PACKAGES:
        try:
            versions.append((package, metadata.version(package)))
        except metadata.PackageNotFoundError:
            versions.append((package, "not installed"))
    return tuple(versions)


def resolve_revision(
    source: Literal["hub", "local_path"], fingerprint: str
) -> tuple[str | None, bool]:
    """Claim the pinned revision only if the files prove it."""
    matches = fingerprint == config.EMBEDDING_MODEL_FINGERPRINT
    if source == "hub" and not matches:
        raise ModelVerificationError(
            "cached model files do not match the pinned revision's fingerprint; "
            "the cache may be corrupted or modified"
        )
    return (config.EMBEDDING_MODEL_REVISION, True) if matches else (None, False)


@dataclass(frozen=True)
class ResolvedModel:
    path: Path
    source: Literal["hub", "local_path"]
    downloaded: bool


def resolve_model_dir(
    local_path: str | Path | None = None,
    *,
    repo_id: str = config.EMBEDDING_MODEL_NAME,
    revision: str = config.EMBEDDING_MODEL_REVISION,
    files: Sequence[str] = config.EMBEDDING_MODEL_FILES,
    path_env: str = config.EMBEDDING_MODEL_PATH_ENV,
) -> ResolvedModel:
    """Find the model files: an explicit local directory, `$<path_env>`, or the
    pinned revision in the Hugging Face cache (downloading it if absent).
    This is the only function that may use the network. The defaults name the
    embedding model; app/reranker.py passes the cross-encoder's identity."""
    local_path = local_path or os.environ.get(path_env)
    if local_path:
        path = Path(local_path)
        if not path.is_dir():
            raise ModelLoadError(f"model directory {path} does not exist")
        return ResolvedModel(path, "local_path", downloaded=False)

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "allow_patterns": list(files),
    }
    try:
        cached = Path(snapshot_download(**kwargs, local_files_only=True))
        if all((cached / name).is_file() for name in files):
            return ResolvedModel(cached, "hub", False)
    except LocalEntryNotFoundError:
        pass  # not cached yet
    try:
        return ResolvedModel(Path(snapshot_download(**kwargs)), "hub", True)
    except Exception as exc:  # network, auth, offline mode, disk
        raise ModelLoadError(
            f"could not obtain {repo_id}@{revision}: {type(exc).__name__}: {exc}"
        ) from exc


# --- Shared tokenizer (token-aware chunking without loading torch) --------------------

_shared_tokenizer: ModelTokenizer | None = None
_shared_tokenizer_lock = threading.Lock()


def shared_tokenizer() -> ModelTokenizer:
    """The process-wide tokenizer for token-aware chunking, created on first use.

    Loads only `tokenizer.json` (no torch, no model weights); the first call may
    download the model files if the Hugging Face cache is empty. The lock makes
    the lazy creation safe when several request threads arrive at once, and
    ModelTokenizer itself locks every encode/count, so the instance can be
    shared freely afterwards. Raises ModelLoadError / ModelVerificationError
    like `EmbeddingModel.load`."""
    global _shared_tokenizer
    with _shared_tokenizer_lock:
        if _shared_tokenizer is None:
            model_dir = resolve_model_dir().path
            try:
                _shared_tokenizer = ModelTokenizer.from_model_dir(
                    model_dir, config.EMBEDDING_MAX_TOKENS
                )
            except TokenizerConfigError as exc:
                raise ModelVerificationError(str(exc)) from exc
        return _shared_tokenizer


# --- Backend seam (real model or a test fake) ----------------------------------------


class EmbeddingBackend(Protocol):
    def prepare(self, texts: list[str]) -> Any:
        """Model-ready features, built by the model library's own preprocessing."""

    def input_lengths(self, features: Any) -> list[int]:
        """Real number of tokens per row that the forward pass will see."""

    def forward(self, features: Any) -> np.ndarray:
        """Embeddings, shape (rows, dimension)."""


class _SentenceTransformerBackend:
    def __init__(self, model: Any) -> None:
        import torch

        self._model = model
        self._torch = torch

    def prepare(self, texts: list[str]) -> Any:
        return self._model.preprocess(texts)

    def input_lengths(self, features: Any) -> list[int]:
        return [int(n) for n in features["attention_mask"].sum(dim=1).tolist()]

    def forward(self, features: Any) -> np.ndarray:
        with self._torch.inference_mode():
            out = self._model(features)["sentence_embedding"]
        return out.detach().cpu().numpy()


# --- Model ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: np.ndarray
    """float32, shape (n, dimension), each row unit length."""
    token_counts: tuple[int, ...]
    """Tokens the model received per input, special tokens and instruction included."""


@dataclass
class EmbeddingModel:
    backend: EmbeddingBackend
    tokenizer: ModelTokenizer
    identity: ModelIdentity
    batch_size: int = config.EMBEDDING_BATCH_SIZE
    query_instruction: str = config.EMBEDDING_QUERY_INSTRUCTION
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def load(cls, local_path: str | Path | None = None, **kwargs: Any) -> "EmbeddingModel":
        resolved = resolve_model_dir(local_path)
        return cls.from_dir(resolved.path, resolved.source, **kwargs)

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        source: Literal["hub", "local_path"] = "local_path",
        *,
        torch_threads: int | None = config.EMBEDDING_TORCH_THREADS,
        batch_size: int = config.EMBEDDING_BATCH_SIZE,
    ) -> "EmbeddingModel":
        """Load from files already on disk. Never touches the network."""
        model_dir = Path(model_dir)
        files = file_manifest(model_dir)
        fingerprint = manifest_fingerprint(files)
        revision, verified = resolve_revision(source, fingerprint)
        try:
            tokenizer = ModelTokenizer.from_model_dir(model_dir, config.EMBEDDING_MAX_TOKENS)
        except TokenizerConfigError as exc:
            raise ModelVerificationError(str(exc)) from exc

        try:
            import torch
            from sentence_transformers import SentenceTransformer

            if torch_threads:
                torch.set_num_threads(torch_threads)
            st_model = SentenceTransformer(
                str(model_dir), device="cpu", local_files_only=True, trust_remote_code=False
            )
        except Exception as exc:
            raise ModelLoadError(f"failed to load model from {model_dir}: {exc}") from exc
        st_model.eval()  # loads in training mode; dropout must be off

        _verify_model(st_model, tokenizer)
        identity = ModelIdentity(
            name=config.EMBEDDING_MODEL_NAME,
            source=source,
            path=str(model_dir),
            revision=revision,
            revision_verified=verified,
            fingerprint=fingerprint,
            files=files,
            dimension=config.EMBEDDING_DIMENSION,
            max_tokens=config.EMBEDDING_MAX_TOKENS,
            special_tokens_per_input=tokenizer.special_tokens_per_input,
            pooling=config.EMBEDDING_POOLING,
            normalized=True,
            query_instruction=config.EMBEDDING_QUERY_INSTRUCTION,
            library_versions=library_versions(),
        )
        return cls(_SentenceTransformerBackend(st_model), tokenizer, identity, batch_size)

    # Counting (no inference, no lock beyond the tokenizer's own).

    def query_text(self, query: str) -> str:
        return self.query_instruction + query

    def count_document_tokens(self, text: str) -> int:
        return self.tokenizer.count(text)

    def count_query_tokens(self, query: str) -> int:
        return self.tokenizer.count(self.query_text(query))

    @property
    def query_content_budget(self) -> int:
        """Most tokens the query text itself may contribute: the model limit
        minus special tokens minus the instruction. `tokenizer.count` of the
        bare instruction already includes the special tokens, so this is simply
        limit - count(instruction). Passages use `tokenizer.content_budget`."""
        return self.identity.max_tokens - self.tokenizer.count(self.query_instruction)

    # Embedding.

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        """Passages/chunks, no instruction. Over-limit input means the chunker
        broke its own invariant: raised as a 500-class error, never truncated."""
        return self._embed(list(texts), list(texts), "document")

    def embed_query(self, query: str) -> EmbeddingResult:
        """One search query, with the BGE retrieval instruction prepended."""
        return self._embed([query], [self.query_text(query)], "query")

    def _embed(self, raw: list[str], prepared: list[str], kind: InputKind) -> EmbeddingResult:
        if not all(isinstance(t, str) for t in raw):
            raise TypeError("inputs must be strings")
        dim = self.identity.dimension
        if not raw:
            return EmbeddingResult(np.empty((0, dim), dtype=np.float32), ())
        empty = tuple(i for i, t in enumerate(raw) if not t.strip())
        if empty:
            raise EmptyInputError(empty, kind)

        counts = [self.tokenizer.count(t) for t in prepared]
        limit = self.identity.max_tokens
        over = tuple((i, n) for i, n in enumerate(counts) if n > limit)
        if over:
            raise TokenLimitExceededError(over, limit, kind)

        # Longest first so each batch pads to similar lengths; order restored below.
        order = sorted(range(len(prepared)), key=lambda i: -counts[i])
        out = np.empty((len(prepared), dim), dtype=np.float32)
        with self._lock:
            for start in range(0, len(order), self.batch_size):
                idx = order[start : start + self.batch_size]
                out[idx] = self._run_batch([prepared[i] for i in idx], [counts[i] for i in idx])
        _check_vectors(out, dim)
        return EmbeddingResult(out, tuple(counts))

    def _run_batch(self, texts: list[str], expected: list[int]) -> np.ndarray:
        try:
            features = self.backend.prepare(texts)
            actual = self.backend.input_lengths(features)
        except Exception as exc:
            raise EmbeddingInferenceError(f"input preparation failed: {exc}") from exc
        if actual != expected:
            raise TokenizerParityError(
                f"model received {actual} tokens per input, counted {expected}; "
                "refusing to embed (possible truncation or tokenizer drift)"
            )
        try:
            vectors = self.backend.forward(features)
        except Exception as exc:
            raise EmbeddingInferenceError(f"inference failed: {type(exc).__name__}: {exc}") from exc
        vectors = np.asarray(vectors)
        if vectors.shape != (len(texts), self.identity.dimension):
            raise EmbeddingOutputError(f"expected shape {(len(texts), self.identity.dimension)}, got {vectors.shape}")
        if vectors.dtype != np.float32:
            raise EmbeddingOutputError(f"expected float32, got {vectors.dtype}")
        return vectors


def _check_vectors(vectors: np.ndarray, dim: int) -> None:
    if vectors.ndim != 2 or vectors.shape[1] != dim:
        raise EmbeddingOutputError(f"expected (n, {dim}), got {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise EmbeddingOutputError("embedding contains NaN or infinity")
    norms = np.linalg.norm(vectors, axis=1)
    bad = np.flatnonzero(np.abs(norms - 1.0) > config.EMBEDDING_NORM_TOLERANCE)
    if bad.size:
        raise EmbeddingOutputError(f"rows {bad.tolist()} are not unit length (norms {norms[bad].tolist()})")


def _verify_model(st_model: Any, tokenizer: ModelTokenizer) -> None:
    """Refuse to serve unless the loaded pipeline is exactly what we designed for."""
    modules = [type(m).__name__ for m in st_model]
    problems = []
    if modules != ["Transformer", "Pooling", "Normalize"]:
        problems.append(f"modules {modules} != Transformer, Pooling, Normalize")
    else:
        pooling = getattr(st_model[1], "pooling_mode", None)
        if pooling != config.EMBEDDING_POOLING:
            problems.append(f"pooling {pooling!r} != {config.EMBEDDING_POOLING!r}")
    dim = st_model.get_embedding_dimension()
    if dim != config.EMBEDDING_DIMENSION:
        problems.append(f"dimension {dim} != {config.EMBEDDING_DIMENSION}")
    if st_model.max_seq_length != config.EMBEDDING_MAX_TOKENS:
        problems.append(f"max_seq_length {st_model.max_seq_length} != {config.EMBEDDING_MAX_TOKENS}")
    hf_model = getattr(st_model[0], "model", None) or st_model[0].auto_model
    max_pos = getattr(hf_model.config, "max_position_embeddings", None)
    if max_pos is not None and max_pos < config.EMBEDDING_MAX_TOKENS:
        problems.append(f"max_position_embeddings {max_pos} < {config.EMBEDDING_MAX_TOKENS}")
    if pipeline_config(st_model.tokenizer.backend_tokenizer) != tokenizer.pipeline_config():
        problems.append("tokenizer pipeline differs from the model's tokenizer")
    for probe in _PARITY_PROBES:
        model_ids = st_model.preprocess([probe])["input_ids"][0].tolist()
        if model_ids != list(tokenizer.encode(probe).ids):
            problems.append(f"token IDs differ for probe {probe[:30]!r}")
    if problems:
        raise ModelVerificationError("; ".join(problems))
