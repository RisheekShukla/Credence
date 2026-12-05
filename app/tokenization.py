"""Token counting and token offsets, exactly as the embedding model sees them.

This module depends only on the `tokenizers` package (Rust, no torch), so it can
later run inside the PDF worker process for token-aware chunking (Phase 3B).

It loads the model's own `tokenizer.json`. Truncation and padding are switched off
and never switched back on, so a count is always the full count. The embedding
layer checks at load time that this tokenizer is configured identically to the
one the model uses, and checks every batch's real input lengths against it.
"""

import json
import threading
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer, normalizers

# Tokenizer settings that differ by design between this instance and the model's:
# the model's copy has truncation/padding set per call by its library.
_CALL_TIME_SETTINGS = ("truncation", "padding")


class TokenizerConfigError(Exception):
    """The model directory's tokenizer files are missing or not what we support."""


@dataclass(frozen=True)
class TokenizedText:
    """Full, untruncated tokenization of one input, special tokens included."""

    ids: tuple[int, ...]
    tokens: tuple[str, ...]
    offsets: tuple[tuple[int, int], ...]
    """Character offsets into the input string; (0, 0) for special tokens."""
    special_mask: tuple[bool, ...]

    @property
    def count(self) -> int:
        return len(self.ids)


class ModelTokenizer:
    """A private tokenizer instance with the model's exact configuration."""

    def __init__(self, tokenizer: Tokenizer, max_tokens: int) -> None:
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self._tokenizer = tokenizer
        # Settings are never mutated after this point, which is what triggers the
        # "Already borrowed" error in shared fast tokenizers. The lock is a
        # second line of defence, not the primary one.
        self._lock = threading.Lock()
        self.max_tokens = max_tokens
        self.special_tokens_per_input = tokenizer.num_special_tokens_to_add(False)
        if self.special_tokens_per_input >= max_tokens:
            raise TokenizerConfigError("special tokens leave no room for content")

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, max_tokens: int) -> "ModelTokenizer":
        model_dir = Path(model_dir)
        tokenizer_file = model_dir / "tokenizer.json"
        if not tokenizer_file.is_file():
            raise TokenizerConfigError(f"missing {tokenizer_file.name} in {model_dir}")
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        _apply_do_lower_case(model_dir, tokenizer)
        return cls(tokenizer, max_tokens)

    @property
    def content_budget(self) -> int:
        """Most non-special tokens one *passage* may have (max_tokens minus
        [CLS]/[SEP]). Not valid for queries: the embedding model prepends an
        instruction to those, which costs tokens too. Use
        `EmbeddingModel.query_content_budget` for queries."""
        return self.max_tokens - self.special_tokens_per_input

    def encode(self, text: str) -> TokenizedText:
        with self._lock:
            enc = self._tokenizer.encode(text)
        return TokenizedText(
            ids=tuple(enc.ids),
            tokens=tuple(enc.tokens),
            offsets=tuple((int(a), int(b)) for a, b in enc.offsets),
            special_mask=tuple(bool(m) for m in enc.special_tokens_mask),
        )

    def encode_batch(self, texts: list[str]) -> list[TokenizedText]:
        return [self.encode(t) for t in texts]

    def count(self, text: str) -> int:
        """Total tokens the model would receive for `text`, special tokens included."""
        with self._lock:
            return len(self._tokenizer.encode(text).ids)

    def fits(self, text: str) -> bool:
        return self.count(text) <= self.max_tokens

    def pipeline_config(self) -> dict:
        """Everything that decides token IDs (normalizer, pre-tokenizer, vocab,
        post-processor, added tokens), without the call-time settings."""
        return pipeline_config(self._tokenizer)


def pipeline_config(tokenizer: Tokenizer) -> dict:
    config = json.loads(tokenizer.to_str())
    for key in _CALL_TIME_SETTINGS:
        config.pop(key, None)
    return config


def _apply_do_lower_case(model_dir: Path, tokenizer: Tokenizer) -> None:
    """Reproduce how sentence-transformers applies `do_lower_case`.

    sentence-transformers 6.x prepends a `Lowercase` normalizer unless the
    normalizer already *is* `Lowercase` or a `Sequence` containing one. It does
    not recognise `BertNormalizer(lowercase=True)`, so for BGE the model's real
    normalizer is `Sequence[Lowercase, BertNormalizer]`. We apply the same rule;
    `EmbeddingModel` then compares the full pipeline config with the model's own
    tokenizer and refuses to start if they differ, so a library change cannot
    make the two drift silently.
    """
    st_config = model_dir / "sentence_bert_config.json"
    if not st_config.is_file():
        return
    if not json.loads(st_config.read_text(encoding="utf-8")).get("do_lower_case", False):
        return
    current = tokenizer.normalizer
    if isinstance(current, normalizers.Lowercase):
        return
    if isinstance(current, normalizers.Sequence) and any(
        isinstance(n, normalizers.Lowercase) for n in current
    ):
        return
    chain = [normalizers.Lowercase()]
    if isinstance(current, normalizers.Sequence):
        chain += list(current)
    elif current is not None:
        chain.append(current)
    tokenizer.normalizer = normalizers.Sequence(chain)
