"""Embedding endpoints on the fake model (offline, no torch)."""

import asyncio
import math
import threading
import time

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from app.embedding import ModelLoadError
from app.inference import InferenceGate
from app.main import create_app
from tests.fake_embedding import fake_model
from tests.pdf_builders import blank_page, build_pdf, sectioned_page, text_page

SENTENCES = "Refunds are allowed within thirty days. Sale items are excluded."
TOKEN_PARAMS = {"target_tokens": 16, "max_tokens": 20, "overlap_tokens": 4}


def norm(vector: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def post_pdf(client: TestClient, path: str, pdf: bytes, **params):
    return client.post(path, params=params, files={"file": ("policy.pdf", pdf, "application/pdf")})


# --- POST /documents/embed -----------------------------------------------------------


def test_embed_document_returns_one_vector_per_chunk(client: TestClient) -> None:
    pdf = build_pdf(sectioned_page(("Refund Policy", 20), (SENTENCES + " " + SENTENCES, 11)))

    response = post_pdf(client, "/documents/embed", pdf, **TOKEN_PARAMS)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["config"] == TOKEN_PARAMS
    assert body["model"] == {
        "name": "fake", "revision": None, "revision_verified": False, "fingerprint": "0" * 64, "dimension": 8,
    }
    assert len(body["chunks"]) >= 2
    for chunk in body["chunks"]:
        assert len(chunk["embedding"]) == 8
        assert abs(norm(chunk["embedding"]) - 1.0) < 1e-5
        assert 0 < chunk["token_count"] <= 20
        # traceability is intact: text == its segments
        assert "".join(
            chunk["text"][s["chunk_start"] : s["chunk_end"]] for s in chunk["segments"]
        ) == chunk["text"]
    assert body["chunks"][0]["heuristic_headings"][0]["text"] == "Refund Policy"


def test_embed_matches_chunk_endpoint_for_the_same_pdf(client: TestClient, monkeypatch) -> None:
    import app.api

    monkeypatch.setattr(app.api, "shared_tokenizer", lambda: client.app.state.embedder.tokenizer)
    pdf = build_pdf(text_page(SENTENCES + " " + SENTENCES))

    chunks = post_pdf(client, "/documents/chunk", pdf, chunk_by="tokens", **TOKEN_PARAMS).json()["chunks"]
    embedded = post_pdf(client, "/documents/embed", pdf, **TOKEN_PARAMS).json()["chunks"]

    assert [{k: v for k, v in c.items() if k != "embedding"} for c in embedded] == chunks


def test_embed_document_with_no_text_returns_no_chunks(client: TestClient) -> None:
    body = post_pdf(client, "/documents/embed", build_pdf(blank_page())).json()

    assert body["chunks"] == []
    assert body["skipped_pages"] == [{"page_number": 1, "reason": "no_extractable_text", "needs_ocr": True}]


def test_embed_document_rejects_bad_config_and_bad_upload(client: TestClient) -> None:
    bad_config = post_pdf(client, "/documents/embed", build_pdf(text_page("x")), target_tokens=40, max_tokens=20)
    assert (bad_config.status_code, bad_config.json()["error"]["code"]) == (422, "invalid_chunking_config")

    not_pdf = client.post("/documents/embed", files={"file": ("n.txt", b"hello", "text/plain")})
    assert (not_pdf.status_code, not_pdf.json()["error"]["code"]) == (415, "unsupported_file_type")


# --- POST /embeddings/query ----------------------------------------------------------


def test_query_embedding(client: TestClient) -> None:
    response = client.post("/embeddings/query", json={"query": "how long do I have to get a refund?"})

    assert response.status_code == 200, response.text
    body = response.json()
    tokenizer = client.app.state.embedder.tokenizer
    assert body["token_count"] == tokenizer.count(
        client.app.state.embedder.query_instruction + body["query"]
    )
    assert len(body["embedding"]) == 8 and abs(norm(body["embedding"]) - 1.0) < 1e-5
    assert body["model"]["name"] == "fake"


@pytest.mark.parametrize("query", ["", "   \n"])
def test_empty_query_is_422(client: TestClient, query: str) -> None:
    response = client.post("/embeddings/query", json={"query": query})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_query"


def test_too_long_query_is_422_with_counts(client: TestClient) -> None:
    response = client.post("/embeddings/query", json={"query": " ".join(["word"] * 503)})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "query_too_long"
    assert "513 tokens" in error["message"] and "512-token limit" in error["message"]


def test_oversized_query_string_is_rejected_before_tokenizing(client: TestClient) -> None:
    response = client.post("/embeddings/query", json={"query": "x" * 10_001})

    assert response.status_code == 422  # FastAPI/Pydantic validation shape


# --- GET /embeddings/model -------------------------------------------------------------


def test_model_info(client: TestClient) -> None:
    body = client.get("/embeddings/model").json()

    assert body["model"]["name"] == "fake" and body["model"]["dimension"] == 8
    assert body["model"]["max_tokens"] == 512 and body["model"]["pooling"] == "cls"
    assert body["limits"]["passage_content_budget"] == 510
    assert body["limits"]["query_content_budget"] == 502
    assert body["limits"]["chunking_defaults"] == {"target_tokens": 400, "max_tokens": 480, "overlap_tokens": 50}
    assert body["inference"] == {"max_waiting": 8, "wait_timeout_seconds": 30.0, "active": 0, "waiting": 0}


# --- Lifespan and concurrency ----------------------------------------------------------


def test_startup_fails_fast_when_the_model_cannot_load() -> None:
    def loader():
        raise ModelLoadError("no model files")

    with pytest.raises(ModelLoadError):
        with TestClient(create_app(model_loader=loader, database=None, elasticsearch=None)):
            pass


def slow_app(max_waiting: int, delay: float):
    model, backend = fake_model(max_tokens=512)
    backend.forward_delay = delay
    app = create_app(
        model_loader=lambda: model, inference_gate=InferenceGate(max_waiting, wait_timeout=5), database=None, elasticsearch=None
    )
    return app, backend


def test_concurrent_requests_run_one_at_a_time_and_overflow_gets_503() -> None:
    app, backend = slow_app(max_waiting=0, delay=0.5)
    statuses: list[int] = []
    with TestClient(app) as client:
        def call():
            statuses.append(client.post("/embeddings/query", json={"query": "refund"}).status_code)

        threads = [threading.Thread(target=call) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)

        assert backend.max_concurrent == 1
        assert sorted(statuses) == [200, 503, 503]
        rejected = client.post  # a fresh request after the burst works again
        assert rejected("/embeddings/query", json={"query": "refund"}).status_code == 200


def test_waiting_requests_are_served_in_turn() -> None:
    app, backend = slow_app(max_waiting=8, delay=0.05)
    statuses: list[int] = []
    with TestClient(app) as client:
        threads = [
            threading.Thread(
                target=lambda: statuses.append(client.post("/embeddings/query", json={"query": "refund"}).status_code)
            )
            for _ in range(5)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)

    assert statuses == [200] * 5
    assert backend.max_concurrent == 1
    assert len(backend.prepare_calls) == 5


def test_cancelled_request_does_not_release_a_running_inference_slot() -> None:
    """Real asyncio cancellation of the request coroutine while the forward
    pass is running: the slot stays held until the thread finishes, then a new
    request gets it normally."""
    app, backend = slow_app(max_waiting=0, delay=0.6)

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            gate = app.state.gate
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as http:
                task = asyncio.create_task(http.post("/embeddings/query", json={"query": "refund"}))
                deadline = time.monotonic() + 2
                while gate.stats["active"] == 0:
                    assert time.monotonic() < deadline, "inference never started"
                    await asyncio.sleep(0.01)

                task.cancel()
                await asyncio.sleep(0.1)  # inference thread is still computing
                assert gate.stats["active"] == 1, "cancellation must not free a busy slot"
                with pytest.raises(Exception) as err:  # the slot is genuinely still taken
                    await asyncio.to_thread(gate.run, lambda: "steal")
                assert type(err.value).__name__ == "InferenceQueueFullError"

                with pytest.raises(asyncio.CancelledError):
                    await task
                deadline = time.monotonic() + 2
                while gate.stats["active"] != 0:
                    assert time.monotonic() < deadline, "slot never released"
                    await asyncio.sleep(0.01)

                follow_up = await http.post("/embeddings/query", json={"query": "refund"})
                assert follow_up.status_code == 200
                assert backend.max_concurrent == 1

    asyncio.run(scenario())
