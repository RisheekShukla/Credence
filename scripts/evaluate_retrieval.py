"""Reproducible retrieval evaluation over the synthetic corpus, through the
running HTTP API.

    python scripts/evaluate_retrieval.py [--base-url http://127.0.0.1:8000] [--label NAME]

Steps: check the server and model; ingest the eight corpus PDFs (idempotent);
verify their stored chunking config, chunker version and model fingerprint
match the intended benchmark configuration (a stale ingest from an older
chunker is refused: run `scripts/synthetic_corpus.py reset --delete` first);
run every labelled query once with top_k=50 filtered
to exactly those documents; run a separate top_k=5 latency pass; compute the
metrics (app/retrieval_eval.py); write benchmarks/retrieval/<label>/results.json
and report.md. results.json keeps per-query hits with their match decisions,
so every metric can be recomputed without re-running inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.retrieval_eval import (  # noqa: E402
    K_VALUES,
    TOP_K,
    Hit,
    Label,
    QueryEvaluation,
    aggregate,
    failures,
    latency_stats,
    render_markdown,
    score_summary,
    threshold_analysis,
    threshold_grid,
)

PDF_DIR = ROOT / "data" / "synthetic" / "corpus" / "pdf"
QUERIES_FILE = ROOT / "data" / "synthetic" / "eval" / "queries.json"
OUT_DIR = ROOT / "benchmarks" / "retrieval"
INTENDED_CHUNKING = {
    "target_tokens": config.DEFAULT_CHUNK_TARGET_TOKENS,
    "max_tokens": config.DEFAULT_CHUNK_MAX_TOKENS,
    "overlap_tokens": config.DEFAULT_CHUNK_OVERLAP_TOKENS,
}
THRESHOLDS = {"start": 0.0, "stop": 1.0, "step": 0.01}

LIMITATIONS = [
    "Relevance is matched by section heading (exact detected heading or whole line of the chunk text); it is specific to this corpus, where every section is heading-isolated and headings are unique.",
    f"Chunker version {config.CHUNKER_VERSION} (see app/config.py: CHUNKER_VERSION for the history). Title-only chunks (a document's level-1 title alone) never match a section label and count as irrelevant hits; version 2 merges them into the following nested section.",
    "Only four out-of-corpus queries: the false-acceptance side of the threshold analysis is statistically weak.",
    "Chunk-level Precision@K has a low ceiling because each section is one chunk: a query with two labelled sections cannot exceed 0.4 at K=5.",
    "Latency is measured on this machine (CPU inference, local Docker PostgreSQL) and is comparable only with runs on the same host.",
    "The threshold analysis uses ground-truth labels the production system does not have; it describes the score distribution, it is not a decision rule.",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def provenance_code() -> tuple[str, list[str]]:
    commit = git("rev-parse", "HEAD")
    dirty = [line[3:] for line in git("status", "--porcelain").splitlines()]
    return commit, dirty


def fail(message: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def ingest_corpus(client: httpx.Client) -> list[dict]:
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if len(pdfs) != 8:
        fail(f"expected 8 corpus PDFs in {PDF_DIR}, found {len(pdfs)}; run scripts/synthetic_corpus.py build")
    docs = []
    for pdf in pdfs:
        r = client.post("/documents/ingest", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")})
        if r.status_code != 200:
            fail(f"ingest {pdf.name}: HTTP {r.status_code} {r.text}")
        body = r.json()
        local_sha = sha256_file(pdf)
        if body["sha256"] != local_sha:
            fail(f"{pdf.name}: server sha256 {body['sha256']} != local {local_sha}")
        docs.append({
            "filename": pdf.name,
            "sha256": local_sha,
            "document_id": body["document_id"],
            "chunk_count": body["chunk_count"],
            "created": body["created"],
            "stored_chunking": body["config"],
            "stored_chunker_version": body["chunker_version"],
            "stored_model_fingerprint": body["model"]["fingerprint"],
        })
    return docs


def verify_benchmark_configuration(docs: list[dict], model: dict) -> dict:
    """The stored documents must have been chunked with the intended config BY
    THE CURRENT CHUNKER VERSION and embedded by the model currently loaded;
    otherwise the run would silently describe something else (the SHA-256
    duplicate check returns old rows for an unchanged PDF)."""
    reset_hint = "Run `python scripts/synthetic_corpus.py reset` (then `--delete`) and re-run."
    for d in docs:
        if d["stored_chunking"] != INTENDED_CHUNKING:
            fail(f"{d['filename']} was stored with chunking {d['stored_chunking']}, benchmark expects {INTENDED_CHUNKING}. {reset_hint}")
        if d["stored_chunker_version"] != config.CHUNKER_VERSION:
            fail(f"{d['filename']} was chunked by chunker version {d['stored_chunker_version']}, this code is version "
                 f"{config.CHUNKER_VERSION}. {reset_hint}")
        if d["stored_model_fingerprint"] != model["fingerprint"]:
            fail(f"{d['filename']} was embedded by model fingerprint {d['stored_model_fingerprint']}, loaded model is {model['fingerprint']}.")
    return {**INTENDED_CHUNKING, "chunker_version": config.CHUNKER_VERSION}


def search(client: httpx.Client, query: str, top_k: int, document_ids: list[str]) -> tuple[dict, float]:
    t0 = time.perf_counter()
    r = client.post("/retrieval/search", json={"query": query, "top_k": top_k, "document_ids": document_ids})
    ms = (time.perf_counter() - t0) * 1000
    if r.status_code != 200:
        fail(f"search failed: HTTP {r.status_code} {r.text}")
    return r.json(), ms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--label", default=None, help="output folder name (default: UTC timestamp)")
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args(argv)

    timestamp = datetime.now(timezone.utc).replace(microsecond=0)
    label = args.label or timestamp.strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) / label
    commit, dirty = provenance_code()
    if dirty:
        print(f"warning: working tree has uncommitted changes ({len(dirty)} files); recorded in provenance")

    with httpx.Client(base_url=args.base_url, timeout=300) as client:
        try:
            info = client.get("/embeddings/model")
        except httpx.HTTPError as exc:
            fail(f"cannot reach {args.base_url}: {exc}. Start the service first (uvicorn app.main:app).")
        if info.status_code != 200:
            fail(f"GET /embeddings/model -> {info.status_code}")
        model = info.json()["model"]

        docs = ingest_corpus(client)
        chunking = verify_benchmark_configuration(docs, model)
        document_ids = [d["document_id"] for d in docs]
        print(f"corpus: {len(docs)} documents, {sum(d['chunk_count'] for d in docs)} chunks "
              f"({sum(1 for d in docs if d['created'])} newly ingested), chunker version {config.CHUNKER_VERSION} verified")

        queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))["queries"]
        evaluations: list[QueryEvaluation] = []
        raw_queries: list[dict] = []
        top_k_latencies: list[float] = []
        for q in queries:
            body, ms = search(client, q["query"], TOP_K, document_ids)
            corpus = body["corpus"]
            if corpus["compatible_documents"] != len(docs) or corpus["incompatible_documents"] != 0:
                fail(f"{q['id']}: isolation broken: corpus block {corpus}")
            labels = [Label(r["document"], r["section"]) for r in q["relevant"]]
            hits = [Hit.from_api(h) for h in body["results"]]
            ev = QueryEvaluation.build(q["id"], q["type"], labels, hits)
            evaluations.append(ev)
            top_k_latencies.append(ms)
            raw_queries.append({
                "id": q["id"], "type": q["type"], "query": q["query"], "notes": q.get("notes"),
                "labels": [{"document": l.document, "section": l.section} for l in labels],
                "latency_ms": ms, "query_token_count": body["query_token_count"], "corpus": corpus,
                "hits": [
                    {
                        "rank": h.rank, "score": h.score, "chunk_id": h.chunk_id, "document": h.document,
                        "chunk_index": h.chunk_index, "headings": list(h.headings),
                        "matched_sections": [{"document": l.document, "section": l.section} for l in sorted(m, key=lambda x: (x.document, x.section))],
                    }
                    for h, m in zip(ev.hits, ev.matched)
                ],
            })
            first = ev.first_relevant_rank() if ev.has_labels else None
            print(f"  {q['id']} {q['type']:<14} {ms:6.0f} ms  top-1 {hits[0].score:.3f}  " + (f"first relevant rank {first}" if ev.has_labels else "out-of-corpus"))

        top5_latencies = [search(client, q["query"], 5, document_ids)[1] for q in queries]

    thresholds = threshold_grid(**THRESHOLDS)
    results = {
        "run": {"label": label, "timestamp": timestamp.isoformat(), "query_count": len(queries)},
        "config": {
            "base_url": args.base_url, "top_k": TOP_K, "k_values": list(K_VALUES), "threshold_grid": THRESHOLDS,
            "queries_file": str(QUERIES_FILE.relative_to(ROOT)), "coverage_k": 5, "irrelevant_k": 5,
            "intended_chunking": INTENDED_CHUNKING,
        },
        "provenance": {
            "git_commit": commit, "uncommitted_files": dirty,
            "model": {k: model[k] for k in ("name", "revision", "revision_verified", "fingerprint", "dimension")},
            "chunking": chunking,
            "queries_sha256": sha256_file(QUERIES_FILE),
            "corpus": [{k: d[k] for k in ("filename", "sha256", "document_id", "chunk_count", "created", "stored_chunker_version")} for d in docs],
            "corpus_sha256": hashlib.sha256("".join(d["sha256"] for d in docs).encode()).hexdigest(),
        },
        "metrics": aggregate(evaluations),
        "out_of_corpus": score_summary([e for e in evaluations if not e.has_labels]),
        "threshold_analysis": threshold_analysis(evaluations, thresholds),
        "latency": {"top_k_request": latency_stats(top_k_latencies), "top_5_reference": latency_stats(top5_latencies)},
        "failures": failures(evaluations),
        "limitations": LIMITATIONS,
        "queries": raw_queries,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(results), encoding="utf-8")

    overall = results["metrics"]["all_in_corpus"]["at_k"]
    print(f"\nall in-corpus ({results['metrics']['all_in_corpus']['queries']} queries): "
          f"hit@1 {overall['1']['hit_rate']:.3f}  recall@5 {overall['5']['section_recall']:.3f}  "
          f"precision@5 {overall['5']['chunk_precision']:.3f}  MRR@10 {overall['10']['mrr']:.3f}")
    lat = results["latency"]["top_k_request"]
    print(f"top-50 latency: median {lat['median_ms']:.0f} ms, p95 {lat['p95_ms']:.0f} ms; failures: {len(results['failures'])}")
    print(f"wrote {out_dir / 'results.json'} and {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
