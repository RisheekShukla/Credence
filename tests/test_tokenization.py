"""ModelTokenizer on an in-memory BERT-style tokenizer (offline, no torch)."""

import json

import pytest
from tokenizers import normalizers

from app.tokenization import ModelTokenizer, TokenizerConfigError
from tests.fake_embedding import VOCAB, bert_like_tokenizer, model_tokenizer


def test_count_includes_special_tokens() -> None:
    tok = model_tokenizer(max_tokens=16)

    encoded = tok.encode("Refunds are allowed")

    assert encoded.tokens == ("[CLS]", "refunds", "are", "allowed", "[SEP]")
    assert encoded.count == tok.count("Refunds are allowed") == 5
    assert encoded.special_mask == (True, False, False, False, True)
    assert tok.special_tokens_per_input == 2
    assert tok.content_budget == 14


def test_truncation_is_disabled_even_if_it_was_enabled() -> None:
    raw = bert_like_tokenizer()
    raw.enable_truncation(max_length=4)
    tok = ModelTokenizer(raw, max_tokens=4)

    assert tok.count("the cat sat on the mat") == 8
    assert not tok.fits("the cat sat on the mat")


def test_offsets_point_into_the_original_text() -> None:
    text = "HELLO Café, World!"
    encoded = model_tokenizer().encode(text)

    pieces = [text[a:b] for (a, b), special in zip(encoded.offsets, encoded.special_mask) if not special]

    assert pieces == ["HELLO", "Café", ",", "World", "!"]
    assert encoded.tokens[1:-1] == ("hello", "cafe", ",", "world", "!")


@pytest.mark.parametrize("separator", [" ", "\n", "  \n "])
def test_content_counts_add_up_across_whitespace(separator: str) -> None:
    tok = model_tokenizer(max_tokens=64)
    a, b = "Refunds are allowed.", "Sale items excluded!"

    def content(text: str) -> int:
        return tok.count(text) - tok.special_tokens_per_input

    assert content(a + separator + b) == content(a) + content(b)


def test_unknown_word_is_one_token_not_dropped() -> None:
    assert model_tokenizer().encode("zebra").tokens == ("[CLS]", "[UNK]", "[SEP]")


def write_model_dir(tmp_path, tokenizer, do_lower_case: bool | None) -> None:
    (tmp_path / "tokenizer.json").write_text(tokenizer.to_str(), encoding="utf-8")
    if do_lower_case is not None:
        (tmp_path / "sentence_bert_config.json").write_text(
            json.dumps({"max_seq_length": 16, "do_lower_case": do_lower_case}), encoding="utf-8"
        )


def normalizer_types(tok: ModelTokenizer) -> list[str]:
    norm = tok.pipeline_config()["normalizer"]
    return [n["type"] for n in norm["normalizers"]] if norm["type"] == "Sequence" else [norm["type"]]


def test_do_lower_case_mirrors_sentence_transformers(tmp_path) -> None:
    write_model_dir(tmp_path, bert_like_tokenizer(), do_lower_case=True)

    tok = ModelTokenizer.from_model_dir(tmp_path, 16)

    # sentence-transformers does not recognise BertNormalizer(lowercase=True)
    # and prepends Lowercase; the real BGE model ends up with this exact chain.
    assert normalizer_types(tok) == ["Lowercase", "BertNormalizer"]


@pytest.mark.parametrize("do_lower_case", [False, None])
def test_no_lowercase_rewrite_without_do_lower_case(tmp_path, do_lower_case) -> None:
    write_model_dir(tmp_path, bert_like_tokenizer(), do_lower_case)

    assert normalizer_types(ModelTokenizer.from_model_dir(tmp_path, 16)) == ["BertNormalizer"]


def test_existing_lowercase_in_sequence_is_not_duplicated(tmp_path) -> None:
    raw = bert_like_tokenizer()
    raw.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()])
    write_model_dir(tmp_path, raw, do_lower_case=True)

    assert normalizer_types(ModelTokenizer.from_model_dir(tmp_path, 16)) == ["NFC", "Lowercase"]


def test_missing_tokenizer_file_is_an_error(tmp_path) -> None:
    with pytest.raises(TokenizerConfigError):
        ModelTokenizer.from_model_dir(tmp_path, 16)


def test_pipeline_config_ignores_call_time_settings() -> None:
    plain = bert_like_tokenizer()
    truncating = bert_like_tokenizer()
    truncating.enable_truncation(max_length=8)
    truncating.enable_padding(pad_id=VOCAB["[PAD]"])

    from app.tokenization import pipeline_config

    assert pipeline_config(plain) == pipeline_config(truncating)
