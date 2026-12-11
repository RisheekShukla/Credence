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
    STRATEGIES,
    TOP_K,
    hybrid_depth,
    Hit,
    Label,
    QueryEvaluation,
    aggregate,
    compare_results,
    failures,
    latency_stats,
    render_comparison,
    render_markdown,
    render_strategy_sweep,
    score_summary,
    strategy_results,
    threshold_analysis,
    threshold_grid,
)

STRATEGY_PATHS = {"semantic": "/retrieval/search", "keyword": "/retrieval/keyword", "hybrid": "/retrieval/hybrid"}
RRF_K = config.RRF_DEFAULT_K
FOCUS_QUERIES = ("q25", "q27", "q28", "q09", "q19", "q20", "q23", "q29", "q31")
"""Marked in the sweep table: the multi-section failures of the semantic baseline (q25, q27, q28) and the queries the keyword strategy regressed."""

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


def endpoint_and_body(strategy: str, query: str, top_k: int, document_ids: list[str]) -> tuple[str, dict]:
    body = {"query": query, "top_k": top_k, "document_ids": document_ids}
    depth = hybrid_depth(strategy)
    if depth is not None:
        return STRATEGY_PATHS["hybrid"], {**body, "candidate_depth": depth, "rrf_k": RRF_K, "allow_degraded": False}
    return STRATEGY_PATHS[strategy], body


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
    if corpus["documents"] != n_docs or corpus["stored_chunks"] != n_chunks:
        fail(f"{qid}: keyword corpus block does not describe the corpus: {corpus}")
    if not (corpus["stored_chunks"] == corpus["indexed_chunks"] == corpus["index_total_chunks"]):
        fail(f"{qid}: index is not corpus-only or is stale: stored {corpus['stored_chunks']}, indexed {corpus['indexed_chunks']}, index total {corpus['index_total_chunks']}")
    if corpus["stale_hits_dropped"] != 0:
        fail(f"{qid}: {corpus['stale_hits_dropped']} stale hits dropped; the index is behind PostgreSQL")


def run_strategy(client: httpx.Client, strategy: str, queries: list[dict], docs: list[dict], document_ids: list[str]) -> dict:
    """Every labelled query once at top_k=50, then the top-5 latency pass. Returns the per-strategy block."""
    evaluations: list[QueryEvaluation] = []
    raw_queries: list[dict] = []
    top_k_latencies: list[float] = []
    depth = hybrid_depth(strategy)
    candidates: list[dict] = []
    print(f"\n{strategy} ({endpoint_and_body(strategy, 'x', 1, [])[0]}" + (f", candidate depth {depth}, RRF k {RRF_K}" if depth else "") + ")")
    for q in queries:
        body, ms = search(client, strategy, q["query"], TOP_K, document_ids)
        if depth is not None:
            check_isolation(strategy, q["id"], body, docs)
            corpus = {"semantic": body["strategies"]["semantic"]["corpus"], "keyword": body["strategies"]["keyword"]["corpus"]}
            candidates.append({"semantic": body["strategies"]["semantic"]["candidates"], "keyword": body["strategies"]["keyword"]["candidates"],
                               "fused": body["fusion"]["fused_candidates"], "both": body["fusion"]["both_strategies"],
                               "server_ms": {"semantic": body["strategies"]["semantic"]["latency_ms"], "keyword": body["strategies"]["keyword"]["latency_ms"]}})
        else:
            corpus = body["corpus"]
            check_isolation(strategy, q["id"], corpus, docs)
        labels = [Label(r["document"], r["section"]) for r in q["relevant"]]
        hits = [Hit.from_api(h) for h in body["results"]]
        ev = QueryEvaluation.build(q["id"], q["type"], labels, hits)
        evaluations.append(ev)
        top_k_latencies.append(ms)
        raw_queries.append({
            "id": q["id"], "type": q["type"], "query": q["query"], "notes": q.get("notes"),
            "labels": [{"document": l.document, "section": l.section} for l in labels],
            "latency_ms": ms, "query_token_count": body.get("query_token_count"), "corpus": corpus,
            **({"candidates": candidates[-1]} if depth is not None else {}),
            "hits": [
                {
                    "rank": h.rank, "score": h.score, "chunk_id": h.chunk_id, "document": h.document,
                    "chunk_index": h.chunk_index, "headings": list(h.headings),
                    "matched_sections": [{"document": l.document, "section": l.section} for l in sorted(m, key=lambda x: (x.document, x.section))],
                    **({"contributions": next((r["contributions"] for r in body["results"] if r["chunk_id"] == h.chunk_id), None)} if depth is not None else {}),
                }
                for h, m in zip(ev.hits, ev.matched)
            ],
        })
        first = ev.first_relevant_rank() if ev.has_labels else None
        top1 = f"top-1 {hits[0].score:.3f}" if hits else "no hits   "
        print(f"  {q['id']} {q['type']:<14} {ms:6.0f} ms  {top1}  " + (f"first relevant rank {first}" if ev.has_labels else "out-of-corpus"))

    top5_latencies = [search(client, strategy, q["query"], 5, document_ids)[1] for q in queries]
    block = {
        "metrics": aggregate(evaluations),
        "out_of_corpus": score_summary([e for e in evaluations if not e.has_labels]),
        "threshold_analysis": threshold_analysis(evaluations, threshold_grid(**THRESHOLDS)) if strategy == "semantic" else None,
        "latency": {"top_k_request": latency_stats(top_k_latencies), "top_5_reference": latency_stats(top5_latencies)},
        "failures": failures(evaluations),
        "limitations": LIMITATIONS if strategy == "semantic" else (HYBRID_LIMITATIONS if depth is not None else KEYWORD_LIMITATIONS),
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
    return block


def print_summary(strategy: str, block: dict) -> None:
    overall = block["metrics"]["all_in_corpus"]["at_k"]
    lat = block["latency"]["top_k_request"]
    print(f"{strategy:<9} all in-corpus ({block['metrics']['all_in_corpus']['queries']} queries): "
          f"hit@1 {overall['1']['hit_rate']:.3f}  recall@5 {overall['5']['section_recall']:.3f}  "
          f"precision@5 {overall['5']['chunk_precision']:.3f}  MRR@10 {overall['10']['mrr']:.3f}  |  "
          f"top-50 latency median {lat['median_ms']:.0f} ms, p95 {lat['p95_ms']:.0f} ms; failures {len(block['failures'])}: "
          + ", ".join(f["query_id"] for f in block["failures"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--label", default=None, help="output folder name (default: UTC timestamp)")
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--strategies", default="semantic", help="comma-separated subset of semantic,keyword,hybrid; semantic is always included")
    parser.add_argument("--hybrid-depths", default=str(config.HYBRID_DEFAULT_CANDIDATE_DEPTH), help="comma-separated candidate depths for the hybrid strategy, one block (hybrid_d<N>) each")
    parser.add_argument("--elasticsearch-url", default=None, help=f"for the keyword index check (default: ${config.ELASTICSEARCH_URL_ENV} / .env)")
    args = parser.parse_args(argv)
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
        if len(strategies) > 1:  # keyword and every hybrid block rank through the same index
            elasticsearch = verify_keyword_index(client, docs, document_ids, args.elasticsearch_url)
            iso = elasticsearch["isolation"]
            print(f"keyword index {elasticsearch['index']} on Elasticsearch {elasticsearch['version']}: {iso['index_chunk_ids']} indexed chunk ids "
                  f"= exactly the {iso['postgres_chunk_ids']} corpus chunk ids (mapping fingerprint {elasticsearch['mapping_fingerprint'][:12]}... verified)")

        queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))["queries"]
        blocks = {s: run_strategy(client, s, queries, docs, document_ids) for s in strategies}

    results = {
        "run": {"label": label, "timestamp": timestamp.isoformat(), "query_count": len(queries), "strategy": "semantic", "strategies": strategies},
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
