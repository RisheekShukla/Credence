"""EmbeddingModel logic with a fake backend (offline, no torch)."""

import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from app import config
from app.embedding import (
    EmbeddingInferenceError,
    EmbeddingOutputError,
    EmptyInputError,
    ModelLoadError,
    ModelVerificationError,
    TokenizerParityError,
    TokenLimitExceededError,
    file_manifest,
    manifest_fingerprint,
    resolve_model_dir,
    resolve_revision,
)
from tests.fake_embedding import fake_model

# max_tokens = 16: 2 special tokens + 14 content tokens.
FOURTEEN = "the cat sat on the mat " * 2 + "hello world"  # 12 + 2 = 14 content tokens


def test_documents_return_unit_float32_rows_in_input_order() -> None:
    model, backend = fake_model()
    texts = ["the cat sat", "refunds are allowed within thirty days", "hello"]

    result = model.embed_documents(texts)

    assert result.vectors.shape == (3, 8) and result.vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(result.vectors, axis=1), 1.0)
    for row, text in zip(result.vectors, texts):
        assert np.array_equal(row, backend.vector(text))
    assert result.token_counts == (5, 8, 3)


def test_batching_and_length_sorting_preserve_order() -> None:
    model, backend = fake_model(batch_size=2)
    texts = ["hello", FOURTEEN, "the cat", "refunds are allowed", "world"]

    result = model.embed_documents(texts)

    assert len(backend.prepare_calls) == 3
    assert [len(b) for b in backend.prepare_calls] == [2, 2, 1]
    assert np.array_equal(result.vectors, np.stack([backend.vector(t) for t in texts]))


def test_document_at_exact_limit_is_accepted() -> None:
    model, _ = fake_model()

    assert model.count_document_tokens(FOURTEEN) == 16
    assert model.embed_documents([FOURTEEN]).token_counts == (16,)


def test_document_over_limit_is_rejected_before_inference_as_invariant_error() -> None:
    model, backend = fake_model()

    with pytest.raises(TokenLimitExceededError) as err:
        model.embed_documents(["hello", FOURTEEN + " cat"])

    assert err.value.violations == ((1, 17),)
    assert (err.value.status_code, err.value.code) == (500, "embedding_input_invariant_violated")
    assert backend.prepare_calls == []  # nothing reached the model, nothing truncated


def test_query_limit_counts_the_instruction() -> None:
    model, backend = fake_model()
    # instruction = 8 tokens; 2 special; so a query may add at most 6.
    six = "the cat sat on the mat"
    seven = six + " hello"

    assert model.count_query_tokens(six) == 16
    assert model.count_document_tokens(seven) == 9  # fits easily as a passage...
    assert model.embed_query(six).token_counts == (16,)
    with pytest.raises(TokenLimitExceededError) as err:
        model.embed_query(seven)  # ...but not as a query with its instruction
    assert (err.value.status_code, err.value.code, err.value.kind) == (422, "query_too_long", "query")
    assert backend.prepare_calls == [[model.query_instruction + six]]


def test_query_content_budget_subtracts_the_instruction() -> None:
    model, _ = fake_model()

    assert model.tokenizer.content_budget == 14  # passages: 16 - [CLS]/[SEP]
    assert model.query_content_budget == 6  # queries: 16 - count(instruction)=10
    assert model.count_query_tokens("the cat sat on the mat") == 16  # 6 words fit exactly


def test_query_is_embedded_with_instruction_and_passages_without() -> None:
    model, backend = fake_model()

    query = model.embed_query("refund")
    doc = model.embed_documents(["refund"])

    assert np.array_equal(query.vectors[0], backend.vector(model.query_instruction + "refund"))
    assert np.array_equal(doc.vectors[0], backend.vector("refund"))


@pytest.mark.parametrize("bad", ["", "   \n"])
def test_empty_inputs_are_rejected(bad: str) -> None:
    model, _ = fake_model()

    with pytest.raises(EmptyInputError) as q:
        model.embed_query(bad)
    with pytest.raises(EmptyInputError) as d:
        model.embed_documents(["ok", bad])

    assert (q.value.status_code, q.value.code) == (422, "empty_query")
    assert (d.value.status_code, d.value.indexes) == (500, (1,))


def test_no_documents_gives_empty_result() -> None:
    model, backend = fake_model()

    result = model.embed_documents([])

    assert result.vectors.shape == (0, 8) and result.token_counts == ()
    assert backend.prepare_calls == []


def test_non_string_input_is_rejected() -> None:
    model, _ = fake_model()

    with pytest.raises(TypeError):
        model.embed_documents(["ok", 3])  # type: ignore[list-item]


def test_backend_truncation_is_detected_not_returned() -> None:
    model, backend = fake_model()
    backend.truncate_at = 6

    with pytest.raises(TokenizerParityError):
        model.embed_documents(["refunds are allowed within thirty days"])


def test_inference_failure_is_wrapped() -> None:
    model, backend = fake_model()
    backend.forward_error = RuntimeError("boom")

    with pytest.raises(EmbeddingInferenceError, match="boom"):
        model.embed_documents(["hello"])


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda v: v[:, :4],
        lambda v: v.astype(np.float64),
        lambda v: np.where(v > 0, np.nan, v).astype(np.float32),
        lambda v: (v * 2).astype(np.float32),
    ],
    ids=["shape", "dtype", "nan", "not_unit"],
)
def test_invalid_outputs_are_rejected(corrupt) -> None:
    model, backend = fake_model()
    backend.output_override = corrupt

    with pytest.raises(EmbeddingOutputError):
        model.embed_documents(["hello world"])


def test_concurrent_calls_are_serialized_and_correct() -> None:
    model, backend = fake_model()
    backend.forward_delay = 0.01
    texts = [f"hello {w}" for w in ("cat", "mat", "world", "refunds", "sale", "items")]
    results: dict[str, np.ndarray] = {}

    def work(text: str) -> None:
        results[text] = model.embed_documents([text]).vectors[0]

    threads = [threading.Thread(target=work, args=(t,)) for t in texts * 3]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert backend.max_concurrent == 1
    assert all(np.array_equal(results[t], backend.vector(t)) for t in texts)


# --- Identity ----------------------------------------------------------------------


def write_files(directory: Path, names, content: bytes = b"x") -> None:
    for name in names:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content + name.encode())


def test_fingerprint_is_deterministic_and_content_sensitive(tmp_path) -> None:
    write_files(tmp_path, ["a.json", "sub/b.bin"])
    first = manifest_fingerprint(file_manifest(tmp_path, ["sub/b.bin", "a.json"]))
    again = manifest_fingerprint(file_manifest(tmp_path, ["a.json", "sub/b.bin"]))
    (tmp_path / "a.json").write_bytes(b"changed")
    changed = manifest_fingerprint(file_manifest(tmp_path, ["a.json", "sub/b.bin"]))

    assert first == again != changed


def test_missing_model_file_is_a_load_error(tmp_path) -> None:
    with pytest.raises(ModelLoadError, match="missing"):
        file_manifest(tmp_path, ["config.json"])


def test_local_path_claims_revision_only_when_fingerprint_matches() -> None:
    assert resolve_revision("local_path", config.EMBEDDING_MODEL_FINGERPRINT) == (
        config.EMBEDDING_MODEL_REVISION,
        True,
    )
    assert resolve_revision("local_path", "f" * 64) == (None, False)


def test_hub_cache_with_wrong_files_is_refused() -> None:
    with pytest.raises(ModelVerificationError):
        resolve_revision("hub", "f" * 64)


def test_local_path_from_environment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(config.EMBEDDING_MODEL_PATH_ENV, str(tmp_path))

    resolved = resolve_model_dir()

    assert (resolved.path, resolved.source, resolved.downloaded) == (tmp_path, "local_path", False)


def test_missing_local_path_is_a_load_error(tmp_path) -> None:
    with pytest.raises(ModelLoadError):
        resolve_model_dir(tmp_path / "nope")


def test_app_and_embedding_modules_do_not_import_torch() -> None:
    code = (
        "import sys, app.main, app.embedding, app.tokenization; "
        "print(any(m in sys.modules for m in ('torch', 'sentence_transformers', 'transformers')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    assert out.stdout.strip() == "False"
