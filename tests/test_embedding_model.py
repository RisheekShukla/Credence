"""Real-model tests for BAAI/bge-small-en-v1.5. Opt-in: `pytest -m model`.

They load the pinned model from the Hugging Face cache (downloading it on first
use) and check the facts the rest of the system relies on.
"""

import shutil
import threading

import numpy as np
import pytest

from app import config
from app.embedding import EmbeddingModel, TokenLimitExceededError, resolve_model_dir

pytestmark = pytest.mark.model

CORPUS = [
    "Refunds are allowed within thirty days of purchase.",
    "Héllo, WORLD! naïve café İstanbul straße ß",
    "東京 서울 北京 — mixed scripts and an em dash",
    "Emoji 😀👍🏽 and symbols ©®™ § ¶ ±",
    "3.14159 1,000,000 2026-11-30 v1.5.0 #42 $9.99 50%",
    "https://example.com/path_to/page?query=1&x=y user@example.com",
    "  leading,   multiple   spaces\n\nnewlines\tand\ttabs  ",
    "Supercalifragilisticexpialidocious antidisestablishmentarianism",
    "x" * 150,
    "Section 4.2(b)(iii): exceptions apply notwithstanding clause 7.",
]


@pytest.fixture(scope="module")
def resolved():
    return resolve_model_dir()


@pytest.fixture(scope="module")
def model(resolved) -> EmbeddingModel:
    return EmbeddingModel.from_dir(resolved.path, resolved.source)


@pytest.fixture(scope="module")
def st(model):
    return model.backend._model


def words_with_tokens(model: EmbeddingModel, total: int, query: bool = False) -> str:
    """A text whose full input (special tokens, and instruction for queries)
    is exactly `total` tokens. 'word' is a single token in this vocabulary."""
    base = model.count_query_tokens("word") if query else model.count_document_tokens("word")
    text = " ".join(["word"] * (1 + total - base))
    count = model.count_query_tokens(text) if query else model.count_document_tokens(text)
    assert count == total
    return text


# --- Identity and configuration ------------------------------------------------------


def test_identity_is_the_pinned_verified_revision(model) -> None:
    ident = model.identity
    assert (ident.source, ident.revision, ident.revision_verified) == (
        "hub",
        config.EMBEDDING_MODEL_REVISION,
        True,
    )
    assert ident.fingerprint == config.EMBEDDING_MODEL_FINGERPRINT
    assert (ident.dimension, ident.max_tokens, ident.special_tokens_per_input) == (384, 512, 2)
    assert dict(ident.library_versions)["torch"].startswith("2.")


def test_loaded_model_matches_expected_configuration(st) -> None:
    assert [type(m).__name__ for m in st] == ["Transformer", "Pooling", "Normalize"]
    assert st[1].pooling_mode == "cls"
    assert st.get_embedding_dimension() == 384
    assert st.max_seq_length == 512
    assert not st.training


def test_modified_local_copy_loads_without_claiming_the_revision(resolved, tmp_path) -> None:
    copy = tmp_path / "bge"
    shutil.copytree(resolved.path, copy)
    exact = EmbeddingModel.from_dir(copy, "local_path").identity
    special = copy / "special_tokens_map.json"
    special.write_text(special.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    modified = EmbeddingModel.from_dir(copy, "local_path").identity

    assert (exact.source, exact.revision, exact.revision_verified) == (
        "local_path",
        config.EMBEDDING_MODEL_REVISION,
        True,
    )
    assert (modified.revision, modified.revision_verified) == (None, False)
    assert modified.fingerprint != config.EMBEDDING_MODEL_FINGERPRINT


# --- Tokenizer parity -------------------------------------------------------------


@pytest.mark.parametrize("text", CORPUS)
def test_token_ids_match_model_preprocessing(model, st, text) -> None:
    for prepared in (text, model.query_text(text)):
        features = st.preprocess([prepared])
        ours = model.tokenizer.encode(prepared)
        assert features["input_ids"][0].tolist() == list(ours.ids)
        assert int(features["attention_mask"][0].sum()) == ours.count


def test_token_ids_match_plain_transformers_tokenizer(model, resolved) -> None:
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(str(resolved.path), local_files_only=True)
    for text in CORPUS:
        assert hf(text, truncation=False)["input_ids"] == list(model.tokenizer.encode(text).ids)


def test_instruction_cost_and_trailing_space(model) -> None:
    instruction = config.EMBEDDING_QUERY_INSTRUCTION
    assert instruction.endswith(": ")
    assert model.tokenizer.count(instruction) - 2 == 8
    # BERT pre-tokenization drops whitespace, so the trailing space cannot change IDs.
    q = "how long do refunds take?"
    assert model.tokenizer.encode(instruction + q).ids == model.tokenizer.encode(
        instruction.rstrip() + q
    ).ids


# --- The 512-token boundary ------------------------------------------------------


def test_document_boundary_512_accepted_513_rejected(model, st) -> None:
    at_limit = words_with_tokens(model, 512)
    over = words_with_tokens(model, 513)

    assert model.embed_documents([at_limit]).token_counts == (512,)
    with pytest.raises(TokenLimitExceededError) as err:
        model.embed_documents([over])
    assert (err.value.violations, err.value.status_code) == (((0, 513),), 500)
    # Why the check is needed: the library itself would silently truncate.
    assert st.preprocess([over])["input_ids"].shape[1] == 512


def test_query_boundary_includes_instruction(model) -> None:
    at_limit = words_with_tokens(model, 512, query=True)
    over = words_with_tokens(model, 513, query=True)

    assert model.count_document_tokens(at_limit) == 512 - 8  # instruction costs 8
    assert model.embed_query(at_limit).token_counts == (512,)
    with pytest.raises(TokenLimitExceededError) as err:
        model.embed_query(over)
    assert (err.value.status_code, err.value.code) == (422, "query_too_long")


# --- Output and equivalence -------------------------------------------------------


def test_output_shape_dtype_and_norm(model) -> None:
    vectors = model.embed_documents(CORPUS).vectors

    assert vectors.shape == (len(CORPUS), 384) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_matches_plain_transformers_cls_reference(model, resolved) -> None:
    """The model card's recipe: CLS token of last_hidden_state, L2-normalised."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(resolved.path), local_files_only=True)
    ref_model = AutoModel.from_pretrained(str(resolved.path), local_files_only=True).eval()
    texts = CORPUS + [model.query_text("how long do refunds take?")]
    with torch.inference_mode():
        enc = tok(texts, padding=True, truncation=False, return_tensors="pt")
        cls = ref_model(**enc).last_hidden_state[:, 0]
        reference = torch.nn.functional.normalize(cls, p=2, dim=1).numpy()

    ours = np.vstack([model.embed_documents(CORPUS).vectors, model.embed_query("how long do refunds take?").vectors])

    cosines = np.sum(ours * reference, axis=1)
    assert cosines.min() >= 0.9999, cosines


def test_matches_library_encode(model, st) -> None:
    ours = model.embed_documents(CORPUS).vectors
    library = st.encode(CORPUS, convert_to_numpy=True)

    assert np.allclose(ours, library, atol=1e-5)


def test_repeatable_and_batch_independent(model) -> None:
    batch = model.embed_documents(CORPUS).vectors
    again = model.embed_documents(CORPUS).vectors
    single = np.vstack([model.embed_documents([t]).vectors for t in CORPUS])

    assert np.allclose(batch, again, atol=1e-6)
    assert np.abs(batch - single).max() < 1e-4


def test_relevant_passage_scores_higher(model) -> None:
    query = model.embed_query("How many days do I have to return an item for a refund?").vectors[0]
    docs = model.embed_documents(
        [
            "Refunds are allowed within thirty days of purchase with a receipt.",
            "The cafeteria serves vegetarian lunch on Tuesdays.",
        ]
    ).vectors

    relevant, unrelated = docs @ query
    assert relevant > unrelated + 0.1


def test_concurrent_threads_get_correct_results(model) -> None:
    expected = {t: model.embed_documents([t]).vectors[0] for t in CORPUS[:5]}
    got: dict[str, np.ndarray] = {}
    errors: list[BaseException] = []

    def work(text: str) -> None:
        try:
            got[text] = model.embed_documents([text]).vectors[0]
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(t,)) for t in list(expected) * 2]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert all(np.abs(got[t] - v).max() < 1e-5 for t, v in expected.items())
