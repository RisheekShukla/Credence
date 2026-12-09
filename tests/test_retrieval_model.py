"""Semantic smoke run: real BAAI/bge-small-en-v1.5 + the test database +
the synthetic lending-policy corpus and its labelled queries
(pytest -m model_db -s to see the report).

Deterministic properties are asserted. Relevance quality is REPORTED, not
asserted: there is no agreed threshold or target yet, and hardcoding one
here would be arbitrary. The report is the input to that calibration."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

pytestmark = pytest.mark.model_db

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "synthetic" / "corpus" / "pdf"
QUERIES = ROOT / "data" / "synthetic" / "eval" / "queries.json"


@pytest.fixture(scope="module")
def corpus_client(db_url_module: str):
    with TestClient(create_app(database=db_url_module, elasticsearch=None)) as client:  # real model via lifespan
        for pdf in sorted(PDF_DIR.glob("*.pdf")):
            r = client.post("/documents/ingest", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
            assert r.status_code == 200, r.text
        yield client


def is_relevant(hit: dict, labels: list[dict]) -> bool:
    stem = Path(hit["document"]["filename"]).stem
    headings = {h["text"] for h in hit["heuristic_headings"]}
    return any(
        label["document"] == stem and (label["section"] in headings or label["section"] in hit["text"])
        for label in labels
    )


def test_corpus_is_ingested_once_and_searchable(corpus_client: TestClient) -> None:
    listing = corpus_client.get("/documents").json()
    assert listing["total"] == 8
    fingerprint = corpus_client.get("/embeddings/model").json()["model"]["fingerprint"]

    body = corpus_client.post("/retrieval/search", json={"query": "processing fee", "top_k": 5}).json()

    assert body["model"]["fingerprint"] == fingerprint
    assert body["corpus"]["compatible_documents"] == 8 and body["corpus"]["incompatible_documents"] == 0
    assert body["corpus"]["candidate_chunks"] == sum(d["chunk_count"] for d in listing["documents"])
    assert len(body["results"]) == 5
    scores = [h["score"] for h in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert corpus_client.post("/retrieval/search", json={"query": "processing fee", "top_k": 5}).json()["results"] == body["results"]


def test_labelled_queries_report(corpus_client: TestClient) -> None:
    """Runs every labelled query at top_k=5 and prints rank of the first
    relevant hit, top score, and failures. Asserts only response structure."""
    queries = json.loads(QUERIES.read_text(encoding="utf-8"))["queries"]
    rows: list[tuple[str, str, str, float, str]] = []
    for q in queries:
        body = corpus_client.post("/retrieval/search", json={"query": q["query"], "top_k": 5}).json()
        hits = body["results"]
        assert len(hits) == 5 and [h["rank"] for h in hits] == [1, 2, 3, 4, 5]
        first_relevant = next((h["rank"] for h in hits if is_relevant(h, q["relevant"])), None)
        found = sum(1 for h in hits if is_relevant(h, q["relevant"]))
        if q["type"] == "out_of_corpus":
            outcome = f"top score {hits[0]['score']:.3f} (no relevant section exists)"
        elif first_relevant is None:
            outcome = "MISS: no relevant chunk in top 5"
        else:
            outcome = f"first relevant at rank {first_relevant}; {found} relevant in top 5"
        top_heading = hits[0]["heuristic_headings"][-1]["text"] if hits[0]["heuristic_headings"] else "(no heading)"
        rows.append((q["id"], q["type"], outcome, hits[0]["score"], top_heading))

    print("\n\nRetrieval smoke report (top_k=5, no threshold):")
    for qid, qtype, outcome, score, heading in rows:
        print(f"  {qid} {qtype:<14} top={score:.3f}  {outcome:<48} top hit: {heading}")
    in_corpus = [r for r in rows if r[1] != "out_of_corpus"]
    hit1 = sum(1 for r in in_corpus if "rank 1" in r[2])
    hit5 = sum(1 for r in in_corpus if "MISS" not in r[2])
    print(f"  in-corpus queries: {len(in_corpus)}; relevant at rank 1: {hit1}; relevant within top 5: {hit5}")
    assert len(rows) == len(queries)
