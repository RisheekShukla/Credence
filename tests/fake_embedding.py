"""Offline stand-ins for the embedding model: a tiny BERT-style tokenizer and a
fake backend. No torch, no network, no model download."""

import hashlib
import threading
import time

import numpy as np
from tokenizers import Tokenizer, normalizers, pre_tokenizers, processors
from tokenizers.models import WordPiece

from app.embedding import EmbeddingModel, ModelFile, ModelIdentity
from app.tokenization import ModelTokenizer

WORDS = (
    "refunds are allowed within thirty days sale items excluded the cat sat on mat "
    "how long do i have to get a refund represent this sentence for searching "
    "relevant passages hello world cafe naive"
).split()
VOCAB = {tok: i for i, tok in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *WORDS, ":", ",", ".", "!", "?", "##s"])}


def bert_like_tokenizer() -> Tokenizer:
    tok = Tokenizer(WordPiece(VOCAB, unk_token="[UNK]", max_input_chars_per_word=100))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", VOCAB["[CLS]"]), ("[SEP]", VOCAB["[SEP]"])],
    )
    return tok


def model_tokenizer(max_tokens: int = 16) -> ModelTokenizer:
    return ModelTokenizer(bert_like_tokenizer(), max_tokens)


class FakeBackend:
    """Behaves like the real backend: prepares with its own tokenizer instance,
    reports real lengths, returns deterministic unit vectors. Knobs break it."""

    def __init__(self, dim: int = 8, max_tokens: int = 16) -> None:
        self.dim = dim
        self._tok = model_tokenizer(max_tokens)
        self.prepare_calls: list[list[str]] = []
        self.truncate_at: int | None = None
        self.forward_error: Exception | None = None
        self.output_override = None  # callable(vectors) -> array
        self.forward_delay = 0.0
        self._active = 0
        self.max_concurrent = 0
        self._guard = threading.Lock()

    def prepare(self, texts):
        self.prepare_calls.append(list(texts))
        lengths = [self._tok.count(t) for t in texts]
        if self.truncate_at is not None:
            lengths = [min(n, self.truncate_at) for n in lengths]
        return {"texts": list(texts), "lengths": lengths}

    def input_lengths(self, features):
        return list(features["lengths"])

    def forward(self, features):
        with self._guard:
            self._active += 1
            self.max_concurrent = max(self.max_concurrent, self._active)
        try:
            time.sleep(self.forward_delay)
            if self.forward_error:
                raise self.forward_error
            vectors = np.stack([self.vector(t) for t in features["texts"]])
            return self.output_override(vectors) if self.output_override else vectors
        finally:
            with self._guard:
                self._active -= 1

    def vector(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
        return v / np.linalg.norm(v)


def identity(dim: int = 8, max_tokens: int = 16) -> ModelIdentity:
    return ModelIdentity(
        name="fake",
        source="local_path",
        path="memory",
        revision=None,
        revision_verified=False,
        fingerprint="0" * 64,
        files=(ModelFile("tokenizer.json", 1, "0" * 64),),
        dimension=dim,
        max_tokens=max_tokens,
        special_tokens_per_input=2,
        pooling="cls",
        normalized=True,
        query_instruction="represent this sentence for searching relevant passages: ",
        library_versions=(),
    )


def fake_model(
    dim: int = 8, max_tokens: int = 16, batch_size: int = 32
) -> tuple[EmbeddingModel, FakeBackend]:
    backend = FakeBackend(dim, max_tokens)
    model = EmbeddingModel(
        backend,
        model_tokenizer(max_tokens),
        identity(dim, max_tokens),
        batch_size=batch_size,
        query_instruction="represent this sentence for searching relevant passages: ",
    )
    return model, backend
