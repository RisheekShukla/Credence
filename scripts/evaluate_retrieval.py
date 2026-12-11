"""Reproducible retrieval evaluation over the synthetic corpus, through the
running HTTP API.

    python scripts/evaluate_retrieval.py [--base-url http://127.0.0.1:8000] [--label NAME]
    python scripts/evaluate_retrieval.py --label NAME --strategies semantic,keyword
    python scripts/evaluate_retrieval.py --label NAME --strategies semantic,keyword,hybrid --hybrid-depths 10,20,50

Steps: check the server and model; ingest the eight corpus PDFs (idempotent);
verify their stored chunking config, chunker version and model fingerprint
match the intended benchmark configuration (a stale ingest from an older
chunker is refused: run `scripts/synthetic_corpus.py reset --delete` first);
run every labelled query once with top_k=50 filtered
to exactly those documents; run a separate top_k=5 latency pass; compute the
metrics (app/retrieval_eval.py); write benchmarks/retrieval/<label>/results.json
and report.md. results.json keeps per-query hits with their match decisions,
so every metric can be recomputed without re-running inference.

Strategies: `semantic` (POST /retrieval/search, always run; its results keep
the top-level layout of every earlier report) and `keyword` (POST
/retrieval/keyword, Elasticsearch BM25). For keyword the runner first talks to
Elasticsearch directly (ELASTICSEARCH_URL) and verifies that the index the
server uses holds EXACTLY the corpus chunk ids and nothing else (a clean,
corpus-only index built with `scripts/index_chunks.py --recreate --only-corpus`),
because any other indexed chunk would shape BM25's corpus statistics even when
the document filter keeps it out of the results. It records the Elasticsearch
version, index settings, mapping, analyzer and fingerprint in provenance, then
writes results["keyword"], report-keyword.md and
strategies-semantic-vs-keyword.{json,md}.

`hybrid` (POST /retrieval/hybrid, Reciprocal Rank Fusion) runs once per value
of --hybrid-depths (default 20) and is stored under results["hybrid_d<N>"]: the
candidate depth is part of the block name, never implicit, and never raised to
satisfy top_k. Every hybrid request asks for allow_degraded=false, so a run can
never silently measure semantic-only results, and both strategy blocks of every
response are checked for isolation (8 compatible documents; stored = indexed =
index total, no stale hits). strategies-sweep.md tabulates every block.

`rerank` (POST /retrieval/rerank, cross-encoder over a candidate pool) runs once
per value of --rerank-depths (default 10) for BOTH pools: results["rerank_sem_d<N>"]
(semantic top-N) and results["rerank_hyb_d<N>"] (union of semantic and keyword
top-N). Every response must report pairs scored = pool size, degraded = false and
the requested depth. The full candidate pool of every query is recorded with its
first-stage ranks, and its section recall BEFORE reranking is computed
independently of top_k (pool_summary): the ceiling the reranker could reach.
Inference time, queue wait, batch size and truncated pairs come from the server.
The reranker's identity (GET /retrieval/reranker) goes into provenance.

Warm-up: before each block is measured, the first labelled query is sent
--warmup times (default 3) at the measured top_k and discarded, so the cold
first inference after a model load never lands in one query's latency; the
procedure is recorded in results["run"]["warmup"], never the warm-up timings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
    STRATEGIES,
    TOP_K,
    hybrid_depth,
    Hit,
    Label,
    QueryEvaluation,
    aggregate,
    compare_results,
    document_stem,
    failures,
    latency_stats,
    pool_summary,
    render_comparison,
    render_markdown,
    render_strategy_sweep,
    rerank_key,
    rerank_spec,
    score_summary,
    strategy_results,
    threshold_analysis,
    threshold_grid,
)

STRATEGY_PATHS = {"semantic": "/retrieval/search", "keyword": "/retrieval/keyword", "hybrid": "/retrieval/hybrid", "rerank": "/retrieval/rerank"}
RRF_K = config.RRF_DEFAULT_K
FOCUS_QUERIES = ("q25", "q27", "q28", "q09", "q19", "q20", "q23", "q29", "q31")
"""Marked in the sweep table: the multi-section failures of the semantic baseline (q25, q27, q28), the queries the keyword
strategy regressed (q09, q19, q20, q23, q29, q31) and, of those, the ones hybrid RRF regressed against semantic (q09, q20, q23)."""

PDF_DIR = ROOT / "data" / "synthetic" / "corpus" / "pdf"
QUERIES_FILE = ROOT / "data" / "synthetic" / "eval" / "queries.json"
OUT_DIR = ROOT / "benchmarks" / "retrieval"
INTENDED_CHUNKING = {
    "target_tokens": config.DEFAULT_CHUNK_TARGET_TOKENS,
    "max_tokens": config.DEFAULT_CHUNK_MAX_TOKENS,
    "overlap_tokens": config.DEFAULT_CHUNK_OVERLAP_TOKENS,
}
THRESHOLDS = {"start": 0.0, "stop": 1.0, "step": 0.01}
WARMUP_REQUESTS = 3
"""Unrecorded requests per strategy block before measuring (see warm_up); recorded in run.warmup."""

LIMITATIONS = [
    "Relevance is matched by section heading (exact detected heading or whole line of the chunk text); it is specific to this corpus, where every section is heading-isolated and headings are unique.",
    f"Chunker version {config.CHUNKER_VERSION} (see app/config.py: CHUNKER_VERSION for the history). Title-only chunks (a document's level-1 title alone) never match a section label and count as irrelevant hits; version 2 merges them into the following nested section.",
    "Only four out-of-corpus queries: the false-acceptance side of the threshold analysis is statistically weak.",
    "Chunk-level Precision@K has a low ceiling because each section is one chunk: a query with two labelled sections cannot exceed 0.4 at K=5.",
    "Latency is measured on this machine (CPU inference, local Docker PostgreSQL) and is comparable only with runs on the same host.",
    "The threshold analysis uses ground-truth labels the production system does not have; it describes the score distribution, it is not a decision rule.",
]

KEYWORD_LIMITATIONS = [
    LIMITATIONS[0],
    LIMITATIONS[1],
    LIMITATIONS[3],
    "BM25 scores are unbounded and depend on the corpus statistics (IDF, average chunk length); no threshold analysis is computed and scores are not comparable with cosine similarities.",
    "The english analyzer stems and drops stop words but knows no synonyms: a paraphrase that shares no stem with the section text cannot match.",
    "The index was verified to hold exactly the corpus chunks; a larger index would change the statistics and therefore the scores (not necessarily the ranks).",
    "Latency is measured on this machine (local Docker Elasticsearch and PostgreSQL, no inference) and is comparable only with runs on the same host.",
]


HYBRID_LIMITATIONS = [
    LIMITATIONS[0],
    LIMITATIONS[1],
    LIMITATIONS[3],
    "Fused RRF scores are sums of 1/(k + rank) terms: not similarities, not comparable with cosine or BM25 values, no threshold analysis.",
    "The fused list holds at most (semantic candidates + keyword candidates) distinct chunks; with a small candidate depth, metrics at large K see a shorter list rather than a deeper fetch (by design).",
    "RRF ignores score magnitudes: a strongly matched single-strategy chunk can rank below two weakly matched chunks the strategies agree on.",
    "Latency is the slower of the two concurrent strategies plus one hydration (measured on this machine; comparable only with runs on the same host).",
]


RERANK_LIMITATIONS = [
    LIMITATIONS[0],
    LIMITATIONS[1],
    LIMITATIONS[3],
    "Scores are the cross-encoder's raw logits: unbounded, query-dependent, not probabilities, not comparable with cosine, BM25 or RRF values; no threshold analysis.",
    "The reranker can only reorder its candidate pool: a labelled section missing from the pool (pool recall < 1) is unreachable at any depth below the one that contains it. Pool recall is reported per query.",
    "Pool entries are matched to labels by document and detected headings only (the pool block carries no chunk text); for this corpus every section heading is detected, so this equals the hit matcher.",
    "Pairs longer than the reranker's 512-token limit have their chunk text truncated (the query never is); the count of truncated pairs is recorded per query and per block.",
    "Latency is end-to-end on this machine (CPU inference for the embedding AND the cross-encoder, local Docker services) and is comparable only with runs on the same host; the server-side inference time and queue wait are recorded separately.",
]


def endpoint_and_body(strategy: str, query: str, top_k: int, document_ids: list[str]) -> tuple[str, dict]:
    body = {"query": query, "top_k": top_k, "document_ids": document_ids}
    depth = hybrid_depth(strategy)
    if depth is not None:
        return STRATEGY_PATHS["hybrid"], {**body, "candidate_depth": depth, "rrf_k": RRF_K, "allow_degraded": False}
    spec = rerank_spec(strategy)
    if spec is not None:
        pool, depth = spec
        return STRATEGY_PATHS["rerank"], {**body, "candidates": pool, "candidate_depth": depth, "rrf_k": RRF_K, "allow_degraded": False}
    return STRATEGY_PATHS[strategy], body


def uses_keyword_index(strategy: str) -> bool:
    spec = rerank_spec(strategy)
    return strategy == "keyword" or hybrid_depth(strategy) is not None or (spec is not None and spec[0] == "hybrid")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    # rstrip only: a `git status --porcelain` line starts with the status columns, and " M app/x.py"
    # must keep its leading space or the path below loses its first character.
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.rstrip("\r\n")


def provenance_code() -> tuple[str, list[str]]:
    commit = git("rev-parse", "HEAD")
    dirty = [line[3:] for line in git("status", "--porcelain").splitlines() if line.strip()]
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


def search(client: httpx.Client, strategy: str, query: str, top_k: int, document_ids: list[str]) -> tuple[dict, float]:
    path, body = endpoint_and_body(strategy, query, top_k, document_ids)
    t0 = time.perf_counter()
    r = client.post(path, json=body)
    ms = (time.perf_counter() - t0) * 1000
    if r.status_code != 200:
        fail(f"{strategy} search failed: HTTP {r.status_code} {r.text}")
    return r.json(), ms


def corpus_chunk_ids(client: httpx.Client, docs: list[dict]) -> set[str]:
    ids: set[str] = set()
    for d in docs:
        r = client.get(f"/documents/{d['document_id']}")
        if r.status_code != 200:
            fail(f"GET /documents/{d['document_id']} -> {r.status_code}")
        ids |= {c["chunk_id"] for c in r.json()["chunks"]}
    return ids


def verify_keyword_index(client: httpx.Client, docs: list[dict], document_ids: list[str], es_url: str | None) -> dict:
    """Talk to Elasticsearch directly and prove the benchmark is isolated:
    the index the server searches must contain EXACTLY the corpus chunk ids
    (exact set equality, not just equal counts) and carry the code's mapping
    fingerprint. Returns the provenance block."""
    from elasticsearch import Elasticsearch, helpers

    from app.keyword_index import MAPPING_FINGERPRINT, elasticsearch_url, stored_mapping_fingerprint

    probe = client.post(STRATEGY_PATHS["keyword"], json={"query": "probe", "top_k": 1, "document_ids": document_ids})
    if probe.status_code != 200:
        fail(f"keyword search is not available: HTTP {probe.status_code} {probe.text}")
    served = probe.json()["index"]
    if served["mapping_fingerprint"] != MAPPING_FINGERPRINT:
        fail(f"server expects mapping fingerprint {served['mapping_fingerprint']}, this code {MAPPING_FINGERPRINT}: different code versions")
    url = es_url or elasticsearch_url()
    if not url:
        fail(f"{config.ELASTICSEARCH_URL_ENV} is not set; the runner needs it to verify the index the server uses ({served['name']})")
    index = served["name"]
    pg_ids = corpus_chunk_ids(client, docs)

    es = Elasticsearch(url, request_timeout=30)
    try:
        info = es.info()
        if not es.indices.exists(index=index):
            fail(f"index {index!r} does not exist at {url}; run: python scripts/index_chunks.py --recreate --only-corpus")
        stored_fp = stored_mapping_fingerprint(dict(es.indices.get_mapping(index=index)), index)
        settings = dict(es.indices.get_settings(index=index))[index]["settings"]["index"]
        mapping = dict(es.indices.get_mapping(index=index))[index]["mappings"]
        es_ids = {h["_id"] for h in helpers.scan(es, index=index, query={"query": {"match_all": {}}}, _source=False)}
        total = int(es.count(index=index)["count"])
    finally:
        es.close()

    if stored_fp != MAPPING_FINGERPRINT:
        fail(f"index {index!r} was built from mapping fingerprint {stored_fp}, code expects {MAPPING_FINGERPRINT}; rebuild with scripts/index_chunks.py --recreate --only-corpus")
    extra, missing = es_ids - pg_ids, pg_ids - es_ids
    if extra or missing:
        fail(f"index {index!r} is not a clean corpus-only index: {len(extra)} chunk ids in the index are not corpus chunks, "
             f"{len(missing)} corpus chunks are not indexed. BM25 statistics would not describe the corpus. "
             "Run: python scripts/index_chunks.py --recreate --only-corpus")
    if total != len(pg_ids):
        fail(f"index {index!r} count {total} != {len(pg_ids)} corpus chunks")
    return {
        "url": url, "version": info["version"]["number"], "lucene_version": info["version"]["lucene_version"],
        "index": index, "analyzer": served["analyzer"], "query_fields": served["fields"],
        "settings": {k: settings[k] for k in ("number_of_shards", "number_of_replicas")},
        "mapping": mapping, "mapping_fingerprint": MAPPING_FINGERPRINT, "stored_mapping_fingerprint": stored_fp,
        "isolation": {"postgres_chunk_ids": len(pg_ids), "index_chunk_ids": len(es_ids), "index_total": total,
                      "exact_match": True, "extra_in_index": 0, "missing_from_index": 0},
    }


def check_isolation(strategy: str, qid: str, corpus: dict, docs: list[dict]) -> None:
    n_docs, n_chunks = len(docs), sum(d["chunk_count"] for d in docs)
    if strategy == "semantic":
        if corpus["compatible_documents"] != n_docs or corpus["incompatible_documents"] != 0:
            fail(f"{qid}: isolation broken: corpus block {corpus}")
        return
    if hybrid_depth(strategy) is not None:  # `corpus` is the whole hybrid response here: check both strategy blocks
        if corpus["degraded"] or corpus["strategies"]["keyword"]["status"] != "ok":
            fail(f"{qid}: hybrid response is degraded: {corpus['strategies']['keyword']}")
        check_isolation("semantic", qid, corpus["strategies"]["semantic"]["corpus"], docs)
        check_isolation("keyword", qid, corpus["strategies"]["keyword"]["corpus"], docs)
        if corpus["fusion"]["candidate_depth"] != hybrid_depth(strategy) or corpus["fusion"]["k"] != RRF_K:
            fail(f"{qid}: server fused with {corpus['fusion']}, the run asked for depth {hybrid_depth(strategy)}, k {RRF_K}")
        return
    spec = rerank_spec(strategy)
    if spec is not None:  # `corpus` is the whole rerank response
        pool, depth = spec
        c = corpus["candidates"]
        if corpus["degraded"] or c["source"] != pool or c["requested_depth"] != depth:
            fail(f"{qid}: rerank response does not match the request (pool {pool}, depth {depth}): degraded={corpus['degraded']} candidates={ {k: c[k] for k in ('source', 'requested_depth', 'pool_size')} }")
        check_isolation("semantic", qid, c["semantic"]["corpus"], docs)
        if pool == "hybrid":
            if c["keyword"] is None or c["keyword"]["status"] != "ok":
                fail(f"{qid}: hybrid pool is degraded: {c['keyword']}")
            check_isolation("keyword", qid, c["keyword"]["corpus"], docs)
            if c["rrf_k"] != RRF_K:
                fail(f"{qid}: server used rrf_k {c['rrf_k']} for the pool order, the run asked for {RRF_K}")
        elif c["keyword"] is not None:
            fail(f"{qid}: a semantic pool must not carry a keyword block")
        if corpus["rerank"]["pairs_scored"] != c["pool_size"] or len(corpus["pool"]) != c["pool_size"]:
            fail(f"{qid}: pairs scored {corpus['rerank']['pairs_scored']} / pool entries {len(corpus['pool'])} != pool size {c['pool_size']}")
        if corpus["reranker"]["output"] != "raw_logit":
            fail(f"{qid}: reranker output is {corpus['reranker']['output']!r}, expected raw_logit")
        return
    if corpus["documents"] != n_docs or corpus["stored_chunks"] != n_chunks:
        fail(f"{qid}: keyword corpus block does not describe the corpus: {corpus}")
    if not (corpus["stored_chunks"] == corpus["indexed_chunks"] == corpus["index_total_chunks"]):
        fail(f"{qid}: index is not corpus-only or is stale: stored {corpus['stored_chunks']}, indexed {corpus['indexed_chunks']}, index total {corpus['index_total_chunks']}")
    if corpus["stale_hits_dropped"] != 0:
        fail(f"{qid}: {corpus['stale_hits_dropped']} stale hits dropped; the index is behind PostgreSQL")


def warm_up(client: httpx.Client, strategy: str, queries: list[dict], document_ids: list[str], requests: int) -> None:
    """Unrecorded requests before a block is measured: the first request after a
    model load pays for lazy allocations and cold caches (hundreds of ms for the
    cross-encoder), which would otherwise land in one query's latency. The first
    labelled query is sent `requests` times at the measured top_k; status is
    checked, the responses are discarded, nothing is recorded but the procedure."""
    for _ in range(requests):
        search(client, strategy, queries[0]["query"], TOP_K, document_ids)


def run_strategy(client: httpx.Client, strategy: str, queries: list[dict], docs: list[dict], document_ids: list[str], warmup: int) -> dict:
    """Warm-up, then every labelled query once at top_k=50, then the top-5 latency pass. Returns the per-strategy block."""
    warm_up(client, strategy, queries, document_ids, warmup)
    evaluations: list[QueryEvaluation] = []
    raw_queries: list[dict] = []
    top_k_latencies: list[float] = []
    depth = hybrid_depth(strategy)
    spec = rerank_spec(strategy)
    candidates: list[dict] = []
    pools: list[dict] = []
    rerank_stats: list[dict] = []
    reranker_model: dict | None = None
    describe = f", candidate depth {depth}, RRF k {RRF_K}" if depth else (f", {spec[0]} pool, depth {spec[1]}" if spec else "")
    print(f"\n{strategy} ({endpoint_and_body(strategy, 'x', 1, [])[0]}{describe}; {warmup} warm-up request(s) sent, not recorded)")
    for q in queries:
        body, ms = search(client, strategy, q["query"], TOP_K, document_ids)
        labels = [Label(r["document"], r["section"]) for r in q["relevant"]]
        extra: dict = {}
        if depth is not None:
            check_isolation(strategy, q["id"], body, docs)
            corpus = {"semantic": body["strategies"]["semantic"]["corpus"], "keyword": body["strategies"]["keyword"]["corpus"]}
            candidates.append({"semantic": body["strategies"]["semantic"]["candidates"], "keyword": body["strategies"]["keyword"]["candidates"],
                               "fused": body["fusion"]["fused_candidates"], "both": body["fusion"]["both_strategies"],
                               "server_ms": {"semantic": body["strategies"]["semantic"]["latency_ms"], "keyword": body["strategies"]["keyword"]["latency_ms"]}})
            extra["candidates"] = candidates[-1]
        elif spec is not None:
            check_isolation(strategy, q["id"], body, docs)
            c, kw = body["candidates"], body["candidates"]["keyword"]
            corpus = {"semantic": c["semantic"]["corpus"], "keyword": kw["corpus"] if kw else None}
            candidates.append({"semantic": c["semantic"]["candidates"], "keyword": kw["candidates"] if kw else None,
                               "pool": c["pool_size"], "both": c["both_strategies"],
                               "server_ms": {"semantic": c["semantic"]["latency_ms"], "keyword": kw["latency_ms"] if kw else None}})
            # The pool BEFORE reranking: ranked by pool_rank, matched by document + headings (no text in the pool block).
            pool_hits = [
                Hit(rank=p["candidate"]["pool_rank"], score=p["score"], document=document_stem(p["document"]["filename"] or ""),
                    headings=tuple(h["text"] for h in p["heuristic_headings"]), chunk_id=p["chunk_id"], chunk_index=p["index"])
                for p in body["pool"]
            ]
            pool_ev = QueryEvaluation.build(q["id"], q["type"], labels, pool_hits)
            pools.append(pool_summary(pool_ev) if labels else {"pool_size": len(pool_hits)})
            rerank_stats.append({k: body["rerank"][k] for k in ("pairs_scored", "truncated_pairs", "query_tokens", "batch_size", "batches", "queue_wait_ms", "inference_ms")})
            reranker_model = body["reranker"]
            extra.update({
                "candidates": candidates[-1], "pool_summary": pools[-1], "rerank": rerank_stats[-1],
                "pool": [
                    {"pool_rank": p["candidate"]["pool_rank"], "semantic_rank": p["candidate"]["semantic_rank"], "keyword_rank": p["candidate"]["keyword_rank"],
                     "rerank_rank": p["rerank_rank"], "score": p["score"], "sigmoid_score": p["sigmoid_score"], "truncated": p["truncated"],
                     "chunk_id": p["chunk_id"], "document": document_stem(p["document"]["filename"] or ""), "chunk_index": p["index"],
                     "headings": [h["text"] for h in p["heuristic_headings"]],
                     "matched_sections": [{"document": l.document, "section": l.section} for l in sorted(m, key=lambda x: (x.document, x.section))]}
                    for p, (h, m) in zip(body["pool"], sorted(zip(pool_ev.hits, pool_ev.matched), key=lambda hm: hm[0].rank))
                ],
            })
        else:
            corpus = body["corpus"]
            check_isolation(strategy, q["id"], corpus, docs)
        hits = [Hit.from_api(h) for h in body["results"]]
        ev = QueryEvaluation.build(q["id"], q["type"], labels, hits)
        evaluations.append(ev)
        top_k_latencies.append(ms)
        raw_queries.append({
            "id": q["id"], "type": q["type"], "query": q["query"], "notes": q.get("notes"),
            "labels": [{"document": l.document, "section": l.section} for l in labels],
            "latency_ms": ms, "query_token_count": body.get("query_token_count"), "corpus": corpus,
            **extra,
            "hits": [
                {
                    "rank": h.rank, "score": h.score, "chunk_id": h.chunk_id, "document": h.document,
                    "chunk_index": h.chunk_index, "headings": list(h.headings),
                    "matched_sections": [{"document": l.document, "section": l.section} for l in sorted(m, key=lambda x: (x.document, x.section))],
                    **({"contributions": next((r["contributions"] for r in body["results"] if r["chunk_id"] == h.chunk_id), None)} if depth is not None else {}),
                    **({"candidate": next((r["candidate"] for r in body["results"] if r["chunk_id"] == h.chunk_id), None),
                        "sigmoid_score": next((r["sigmoid_score"] for r in body["results"] if r["chunk_id"] == h.chunk_id), None),
                        "truncated": next((r["truncated"] for r in body["results"] if r["chunk_id"] == h.chunk_id), None)} if spec is not None else {}),
                }
                for h, m in zip(ev.hits, ev.matched)
            ],
        })
        first = ev.first_relevant_rank() if ev.has_labels else None
        top1 = f"top-1 {hits[0].score:.3f}" if hits else "no hits   "
        pool_note = ""
        if spec is not None and labels:
            ps = pools[-1]
            pool_note = f"  pool {ps['pool_size']:>3} R {ps['section_recall']:.2f} first@pool {ps['first_relevant_pool_rank']}  rerank {rerank_stats[-1]['inference_ms']:5.0f} ms"
        print(f"  {q['id']} {q['type']:<14} {ms:6.0f} ms  {top1}  " + (f"first relevant rank {first}" if ev.has_labels else "out-of-corpus") + pool_note)

    top5_latencies = [search(client, strategy, q["query"], 5, document_ids)[1] for q in queries]
    block = {
        "metrics": aggregate(evaluations),
        "out_of_corpus": score_summary([e for e in evaluations if not e.has_labels]),
        "threshold_analysis": threshold_analysis(evaluations, threshold_grid(**THRESHOLDS)) if strategy == "semantic" else None,
        "latency": {"top_k_request": latency_stats(top_k_latencies), "top_5_reference": latency_stats(top5_latencies)},
        "failures": failures(evaluations),
        "limitations": LIMITATIONS if strategy == "semantic" else (HYBRID_LIMITATIONS if depth is not None else (RERANK_LIMITATIONS if spec is not None else KEYWORD_LIMITATIONS)),
        "queries": raw_queries,
    }
    if depth is not None:
        n = len(candidates)
        block["fusion"] = {
            "method": "rrf", "rrf_k": RRF_K, "candidate_depth": depth, "allow_degraded": False, "model_fingerprint_filter": True,
            "mean_candidates": {k: sum(c[k] for c in candidates) / n for k in ("semantic", "keyword", "fused", "both")},
            "min_candidates": {k: min(c[k] for c in candidates) for k in ("semantic", "keyword", "fused")},
            "mean_server_ms": {k: sum(c["server_ms"][k] for c in candidates) / n for k in ("semantic", "keyword")},
        }
    if spec is not None:
        n = len(candidates)
        labelled = [p for p in pools if "section_recall" in p]
        inference = sorted(r["inference_ms"] for r in rerank_stats)
        block["rerank"] = {
            "method": "cross_encoder", "model": reranker_model, "candidates": spec[0], "candidate_depth": spec[1], "rrf_k": RRF_K if spec[0] == "hybrid" else None,
            "allow_degraded": False, "top_k": TOP_K,
            "mean_candidates": {"semantic": sum(c["semantic"] for c in candidates) / n,
                                "keyword": (sum(c["keyword"] for c in candidates) / n) if spec[0] == "hybrid" else None,
                                "both": sum(c["both"] for c in candidates) / n},
            "mean_pool_size": sum(c["pool"] for c in candidates) / n, "min_pool_size": min(c["pool"] for c in candidates), "max_pool_size": max(c["pool"] for c in candidates),
            "in_corpus_queries": len(labelled),
            "mean_pool_section_recall": sum(p["section_recall"] for p in labelled) / len(labelled) if labelled else None,
            "queries_with_full_pool_recall": sum(1 for p in labelled if p["section_recall"] == 1.0),
            "queries_with_relevant_in_pool": sum(1 for p in labelled if p["first_relevant_pool_rank"] is not None),
            "pairs_scored_total": sum(r["pairs_scored"] for r in rerank_stats), "truncated_pairs_total": sum(r["truncated_pairs"] for r in rerank_stats),
            "batch_size": rerank_stats[0]["batch_size"] if rerank_stats else None,
            "mean_inference_ms": sum(inference) / n, "p95_inference_ms": inference[max(0, math.ceil(0.95 * n) - 1)], "max_inference_ms": inference[-1],
            "mean_queue_wait_ms": sum(r["queue_wait_ms"] for r in rerank_stats) / n, "max_queue_wait_ms": max(r["queue_wait_ms"] for r in rerank_stats),
            "mean_server_ms": {"semantic": sum(c["server_ms"]["semantic"] for c in candidates) / n,
                               "keyword": (sum(c["server_ms"]["keyword"] for c in candidates) / n) if spec[0] == "hybrid" else None},
        }
    return block


def print_summary(strategy: str, block: dict) -> None:
    overall = block["metrics"]["all_in_corpus"]["at_k"]
    lat = block["latency"]["top_k_request"]
    rr = block.get("rerank")
    note = "" if rr is None else f"  |  pool recall {rr['mean_pool_section_recall']:.3f}, mean pool {rr['mean_pool_size']:.1f}, rerank {rr['mean_inference_ms']:.0f} ms, truncated {rr['truncated_pairs_total']}"
    print(f"{strategy:<14} all in-corpus ({block['metrics']['all_in_corpus']['queries']} queries): "
          f"hit@1 {overall['1']['hit_rate']:.3f}  recall@5 {overall['5']['section_recall']:.3f}  "
          f"precision@5 {overall['5']['chunk_precision']:.3f}  MRR@10 {overall['10']['mrr']:.3f}  |  "
          f"top-50 latency median {lat['median_ms']:.0f} ms, p95 {lat['p95_ms']:.0f} ms; failures {len(block['failures'])}: "
          + ", ".join(f["query_id"] for f in block["failures"]) + note)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--label", default=None, help="output folder name (default: UTC timestamp)")
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--strategies", default="semantic", help="comma-separated subset of semantic,keyword,hybrid,rerank; semantic is always included")
    parser.add_argument("--hybrid-depths", default=str(config.HYBRID_DEFAULT_CANDIDATE_DEPTH), help="comma-separated candidate depths for the hybrid strategy, one block (hybrid_d<N>) each")
    parser.add_argument("--rerank-depths", default=str(config.RERANK_DEFAULT_CANDIDATE_DEPTH), help="comma-separated candidate depths for the rerank strategy; two blocks per depth (rerank_sem_d<N>, rerank_hyb_d<N>)")
    parser.add_argument("--elasticsearch-url", default=None, help=f"for the keyword index check (default: ${config.ELASTICSEARCH_URL_ENV} / .env)")
    parser.add_argument("--warmup", type=int, default=WARMUP_REQUESTS, help="unrecorded requests sent to each strategy block before it is measured (0 disables)")
    args = parser.parse_args(argv)
    if args.warmup < 0:
        fail("--warmup must be >= 0")
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    unknown = [s for s in strategies if s not in STRATEGIES]
    if unknown:
        fail(f"unknown strategies {unknown}; choose from {list(STRATEGIES)}")
    if "semantic" not in strategies:
        strategies.insert(0, "semantic")  # the top-level layout of every report is the semantic run
    strategies = [s for s in STRATEGIES if s in strategies]
    if "hybrid" in strategies:
        depths = sorted({int(d) for d in args.hybrid_depths.split(",") if d.strip()})
        if not depths or any(d < 1 or d > config.HYBRID_MAX_CANDIDATE_DEPTH for d in depths):
            fail(f"--hybrid-depths must be within 1..{config.HYBRID_MAX_CANDIDATE_DEPTH}")
        strategies = [s for s in strategies if s != "hybrid"] + [f"hybrid_d{d}" for d in depths]
    if "rerank" in strategies:
        depths = sorted({int(d) for d in args.rerank_depths.split(",") if d.strip()})
        if not depths or any(d < 1 or d > config.RERANK_MAX_CANDIDATE_DEPTH for d in depths):
            fail(f"--rerank-depths must be within 1..{config.RERANK_MAX_CANDIDATE_DEPTH}")
        strategies = [s for s in strategies if s != "rerank"] + [rerank_key(pool, d) for pool in ("semantic", "hybrid") for d in depths]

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

        elasticsearch = None
        if any(uses_keyword_index(s) for s in strategies):  # keyword, hybrid and hybrid-pool rerank blocks rank through the same index
            elasticsearch = verify_keyword_index(client, docs, document_ids, args.elasticsearch_url)
            iso = elasticsearch["isolation"]
            print(f"keyword index {elasticsearch['index']} on Elasticsearch {elasticsearch['version']}: {iso['index_chunk_ids']} indexed chunk ids "
                  f"= exactly the {iso['postgres_chunk_ids']} corpus chunk ids (mapping fingerprint {elasticsearch['mapping_fingerprint'][:12]}... verified)")

        reranker = None
        if any(rerank_spec(s) for s in strategies):
            info = client.get("/retrieval/reranker")
            if info.status_code != 200:
                fail(f"GET /retrieval/reranker -> {info.status_code} {info.text}: start the service with the reranker enabled")
            reranker = info.json()
            if not reranker["model"]["revision_verified"] or reranker["model"]["output"] != "raw_logit":
                fail(f"reranker identity not verified or not raw-logit: {reranker['model']}")
            print(f"reranker {reranker['model']['name']} revision {reranker['model']['revision'][:12]} fingerprint {reranker['model']['fingerprint'][:12]}... "
                  f"(output {reranker['model']['output']}, query budget {reranker['limits']['query_content_budget']}, batch {reranker['limits']['batch_size']})")

        queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))["queries"]
        blocks = {s: run_strategy(client, s, queries, docs, document_ids, args.warmup) for s in strategies}

    results = {
        "run": {"label": label, "timestamp": timestamp.isoformat(), "query_count": len(queries), "strategy": "semantic", "strategies": strategies,
                "warmup": {"requests_per_block": args.warmup, "query_id": queries[0]["id"], "top_k": TOP_K, "recorded": False}},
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
            **({"elasticsearch": elasticsearch} if elasticsearch is not None else {}),
            **({"reranker": reranker} if reranker is not None else {}),
        },
        **blocks["semantic"],
        **{s: blocks[s] for s in strategies if s != "semantic"},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(strategy_results(results, "semantic")), encoding="utf-8")
    written = [out_dir / "results.json", out_dir / "report.md"]
    for s in strategies:
        if s == "semantic":
            continue
        (out_dir / f"report-{s}.md").write_text(render_markdown(strategy_results(results, s)), encoding="utf-8")
        cmp = compare_results(strategy_results(results, "semantic"), strategy_results(results, s))
        (out_dir / f"strategies-semantic-vs-{s}.json").write_text(json.dumps(cmp, indent=2), encoding="utf-8")
        (out_dir / f"strategies-semantic-vs-{s}.md").write_text(render_comparison(cmp), encoding="utf-8")
        written += [out_dir / f"report-{s}.md", out_dir / f"strategies-semantic-vs-{s}.md"]
    if len(strategies) > 1:
        (out_dir / "strategies-sweep.md").write_text(render_strategy_sweep(results, FOCUS_QUERIES), encoding="utf-8")
        written.append(out_dir / "strategies-sweep.md")

    print()
    for s in strategies:
        print_summary(s, blocks[s])
    print("wrote " + ", ".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
