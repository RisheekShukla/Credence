"""Retrieval evaluation: pure functions, no I/O, no server, no database.

Vocabulary
  label    a ground-truth (document, section heading) pair from the eval file
  hit      one retrieved chunk (rank, score, document, headings, text)
  match    a hit matches a label when it is from the label's document AND the
           section heading is one of the chunk's detected headings, or appears
           as a whole line of the chunk text (never a bare substring: "3.2
           Processing Fee" inside "13.2 Processing Fee ..." does not match)
  relevant a hit that matches at least one of the query's labels

Metrics at K (computed on hits[:K] of one top-50 request)
  hit_rate@K           1 if any relevant hit in the top K, else 0
  section_recall@K     distinct labelled sections matched by the top K / labelled
                       sections. Counted over SECTIONS: two chunks of the same
                       section cover it once.
  chunk_precision@K    relevant hits in the top K / K. Counted over CHUNKS: a
                       second chunk of an already-covered section is still a
                       relevant hit. The denominator is always K; when fewer
                       than K hits were returned the missing positions count
                       as non-relevant.
  mrr@K                1 / rank of the first relevant hit if that rank <= K, else 0

Threshold analysis is DIAGNOSTIC: it uses ground-truth labels the production
system never has. It must not be read as a decision rule.

Limitations of heading-based matching: labels name sections by their heading
text; a chunk that continues a section without repeating the heading matches
only if the heading-detection heuristic attached the heading to it (it does
for the synthetic corpus, where sections are heading-isolated). The matcher is
corpus-specific and depends on headings being unique.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

K_VALUES: tuple[int, ...] = (1, 3, 5, 10, 20, 50)
TOP_K = 50
STRATEGIES: tuple[str, ...] = ("semantic", "keyword", "hybrid", "rerank")
"""semantic = POST /retrieval/search (pgvector cosine); keyword = POST /retrieval/keyword
(Elasticsearch BM25); hybrid = POST /retrieval/hybrid (Reciprocal Rank Fusion of both);
rerank = POST /retrieval/rerank (cross-encoder over a semantic or hybrid pool).
A hybrid run is recorded per candidate depth under the block key `hybrid_d<N>`, a
rerank run per pool and depth under `rerank_sem_d<N>` / `rerank_hyb_d<N>` (the
depth is never implicit), so `strategy_keys()` lists the blocks of a run."""
_HYBRID_BLOCK = re.compile(r"^hybrid_d(\d+)$")
_RERANK_BLOCK = re.compile(r"^rerank_(sem|hyb)_d(\d+)$")
RERANK_POOLS = {"sem": "semantic", "hyb": "hybrid"}


def is_strategy_key(name: str) -> bool:
    return name in STRATEGIES or _HYBRID_BLOCK.match(name) is not None or _RERANK_BLOCK.match(name) is not None


def hybrid_depth(name: str) -> int | None:
    m = _HYBRID_BLOCK.match(name)
    return int(m.group(1)) if m else None


def rerank_spec(name: str) -> tuple[str, int] | None:
    """('semantic' | 'hybrid', depth) for a rerank block key, else None."""
    m = _RERANK_BLOCK.match(name)
    return (RERANK_POOLS[m.group(1)], int(m.group(2))) if m else None


def rerank_key(pool: str, depth: int) -> str:
    return f"rerank_{ {v: k for k, v in RERANK_POOLS.items()}[pool] }_d{depth}"


def pool_summary(pool: QueryEvaluation) -> dict[str, Any]:
    """What the candidate pool itself contained, BEFORE reranking: `pool` is a
    QueryEvaluation whose hits are the pool entries ranked by pool_rank. Section
    recall over the whole pool is the ceiling any reranker can reach."""
    n = len(pool.hits)
    recall = pool.metrics_at(n)["section_recall"] if n else 0.0
    return {
        "pool_size": n,
        "section_recall": recall,
        "first_relevant_pool_rank": pool.first_relevant_rank(),
        "relevant_chunks_in_pool": len(pool.relevant_ranks()),
        "sections_in_pool": [{"document": l.document, "section": l.section, "pool_rank": pool.section_rank(l)} for l in pool.labels],
    }


def strategy_keys(results: dict[str, Any]) -> list[str]:
    """The strategy blocks of a run, semantic first (older reports: semantic only)."""
    listed = results.get("run", {}).get("strategies") or ["semantic"]
    return [s for s in listed if s == "semantic" or s in results]
STRATEGY_BLOCK_KEYS: tuple[str, ...] = ("metrics", "out_of_corpus", "threshold_analysis", "latency", "failures", "queries", "limitations")
"""The per-strategy part of a results.json. The semantic run keeps these at the
top level (the shape of every earlier report); other strategies nest the same
keys under results[<strategy>]."""
IN_CORPUS_TYPES: tuple[str, ...] = ("direct", "paraphrase", "multi_section", "hard_negative")
OUT_OF_CORPUS_TYPE = "out_of_corpus"
METRIC_NAMES: tuple[str, ...] = ("hit_rate", "section_recall", "chunk_precision", "mrr")


@dataclass(frozen=True)
class Label:
    document: str  # file stem, e.g. 03_interest_rate_and_fee_schedule
    section: str  # exact heading text


@dataclass(frozen=True)
class Hit:
    rank: int
    score: float
    document: str  # file stem
    headings: tuple[str, ...]
    text: str = ""
    chunk_id: str = ""
    chunk_index: int = 0

    @classmethod
    def from_api(cls, raw: dict[str, Any]) -> "Hit":
        filename = raw["document"].get("filename") or ""
        return cls(
            rank=int(raw["rank"]),
            score=float(raw["score"]),
            document=document_stem(filename),
            headings=tuple(h["text"] for h in raw.get("heuristic_headings", [])),
            text=raw.get("text", ""),
            chunk_id=str(raw.get("chunk_id", "")),
            chunk_index=int(raw.get("index", 0)),
        )


def document_stem(filename: str) -> str:
    return re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE)


# --- matching ------------------------------------------------------------------------------


def matches(hit: Hit, label: Label) -> bool:
    """Same document, and the section heading is a detected heading of the
    chunk or a whole line of its text. Whole-line, not substring."""
    if hit.document != label.document:
        return False
    if label.section in hit.headings:
        return True
    pattern = r"(?m)^[ \t]*" + re.escape(label.section) + r"[ \t]*$"
    return re.search(pattern, hit.text) is not None


def matched_labels(hit: Hit, labels: Iterable[Label]) -> frozenset[Label]:
    return frozenset(label for label in labels if matches(hit, label))


# --- per-query metrics -------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryEvaluation:
    query_id: str
    query_type: str
    labels: tuple[Label, ...]
    hits: tuple[Hit, ...]
    matched: tuple[frozenset[Label], ...] = field(default=())  # per hit, aligned with hits

    @classmethod
    def build(cls, query_id: str, query_type: str, labels: Sequence[Label], hits: Sequence[Hit]) -> "QueryEvaluation":
        hits = tuple(sorted(hits, key=lambda h: h.rank))
        return cls(query_id, query_type, tuple(labels), hits, tuple(matched_labels(h, labels) for h in hits))

    @property
    def has_labels(self) -> bool:
        return bool(self.labels)

    def relevant_ranks(self) -> list[int]:
        return [h.rank for h, m in zip(self.hits, self.matched) if m]

    def first_relevant_rank(self) -> int | None:
        ranks = self.relevant_ranks()
        return ranks[0] if ranks else None

    def best_relevant_score(self) -> float | None:
        scores = [h.score for h, m in zip(self.hits, self.matched) if m]
        return max(scores) if scores else None

    def section_rank(self, label: Label) -> int | None:
        """Rank of the first hit that covers this section, if any."""
        for h, m in zip(self.hits, self.matched):
            if label in m:
                return h.rank
        return None

    def metrics_at(self, k: int, min_score: float | None = None) -> dict[str, float]:
        """Metrics on the top-k slice. With `min_score`, hits below it are
        treated as filtered out (diagnostic threshold analysis only)."""
        if not self.has_labels:
            raise ValueError(f"{self.query_id}: no labels; retrieval metrics are undefined")
        top = [(h, m) for h, m in zip(self.hits, self.matched) if h.rank <= k]
        if min_score is not None:
            top = [(h, m) for h, m in top if h.score >= min_score]
        relevant = [(h, m) for h, m in top if m]
        covered: set[Label] = set()
        for _, m in relevant:
            covered |= m
        first = relevant[0][0].rank if relevant else None
        return {
            "hit_rate": 1.0 if relevant else 0.0,
            "section_recall": len(covered) / len(self.labels),
            "chunk_precision": len(relevant) / k,
            "mrr": (1.0 / first) if first is not None else 0.0,
        }

    def metrics(self, ks: Sequence[int] = K_VALUES) -> dict[int, dict[str, float]]:
        return {k: self.metrics_at(k) for k in ks}


# --- aggregation ----------------------------------------------------------------------------


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate(evaluations: Sequence[QueryEvaluation], ks: Sequence[int] = K_VALUES) -> dict[str, Any]:
    """Mean metrics per query type and over all in-corpus queries.
    Out-of-corpus queries (no labels) are excluded: their metrics are undefined."""
    labelled = [e for e in evaluations if e.has_labels]
    groups: dict[str, list[QueryEvaluation]] = {}
    for e in labelled:
        groups.setdefault(e.query_type, []).append(e)
    if labelled:
        groups["all_in_corpus"] = list(labelled)

    out: dict[str, Any] = {}
    for name, members in groups.items():
        per_k: dict[str, dict[str, float]] = {}
        for k in ks:
            ms = [e.metrics_at(k) for e in members]
            per_k[str(k)] = {metric: mean([m[metric] for m in ms]) for metric in METRIC_NAMES}
        out[name] = {"queries": len(members), "at_k": per_k}
    return out


# --- out-of-corpus score summary ---------------------------------------------------------------


def score_summary(evaluations: Sequence[QueryEvaluation], top: int = 5) -> list[dict[str, Any]]:
    rows = []
    for e in evaluations:
        scores = [h.score for h in e.hits[:top]]
        rows.append({
            "query_id": e.query_id,
            "query_type": e.query_type,
            "top1_score": scores[0] if scores else None,
            f"top{top}_min": min(scores) if scores else None,
            f"top{top}_max": max(scores) if scores else None,
            "hits": len(e.hits),
        })
    return rows


# --- threshold analysis (diagnostic) ----------------------------------------------------------------


def threshold_grid(start: float = 0.0, stop: float = 1.0, step: float = 0.01) -> list[float]:
    n = int(round((stop - start) / step))
    return [round(start + i * step, 10) for i in range(n + 1)]


def threshold_analysis(
    evaluations: Sequence[QueryEvaluation],
    thresholds: Sequence[float],
    coverage_k: int = 5,
    irrelevant_k: int = 5,
) -> dict[str, Any]:
    """Four separate views per threshold t (a hit is "accepted" when score >= t).

    query_level     share of queries whose HIGHEST retrieved score is accepted:
                    in-corpus (would get an answer) and out-of-corpus
                    (false acceptance: nothing relevant exists). Needs no labels.
    evidence        in-corpus queries that have >= 1 relevant hit in the
                    retrieved list: share whose BEST relevant hit is retained
                    (score >= t) vs lost. Queries with no relevant hit at all
                    are reported once, independent of t. Needs labels.
    coverage        mean section_recall@coverage_k after dropping hits below
                    t (in-corpus). Needs labels.
    irrelevant      share of irrelevant hits in the top irrelevant_k that are
                    accepted, for in-corpus and for out-of-corpus queries.
                    Needs labels (in-corpus) / is by definition all hits (OOC).
    """
    in_corpus = [e for e in evaluations if e.has_labels]
    ooc = [e for e in evaluations if not e.has_labels]
    with_evidence = [e for e in in_corpus if e.first_relevant_rank() is not None]

    def top_score(e: QueryEvaluation) -> float | None:
        return e.hits[0].score if e.hits else None

    rows = []
    for t in thresholds:
        in_top = [top_score(e) for e in in_corpus if e.hits]
        ooc_top = [top_score(e) for e in ooc if e.hits]
        best = [e.best_relevant_score() for e in with_evidence]
        irrelevant_in = [h.score for e in in_corpus for h, m in zip(e.hits[:irrelevant_k], e.matched[:irrelevant_k]) if not m]
        irrelevant_ooc = [h.score for e in ooc for h in e.hits[:irrelevant_k]]
        rows.append({
            "threshold": t,
            "query_level": {
                "in_corpus_accepted": _share([s >= t for s in in_top]),
                "out_of_corpus_accepted": _share([s >= t for s in ooc_top]),  # false acceptance
            },
            "evidence": {
                "retained": _share([s >= t for s in best]),
                "lost": _share([s < t for s in best]),
            },
            "coverage": {
                f"section_recall_at_{coverage_k}": mean([e.metrics_at(coverage_k, min_score=t)["section_recall"] for e in in_corpus]),
            },
            "irrelevant": {
                f"in_corpus_top{irrelevant_k}_accepted": _share([s >= t for s in irrelevant_in]),
                f"out_of_corpus_top{irrelevant_k}_accepted": _share([s >= t for s in irrelevant_ooc]),
            },
        })
    return {
        "note": "Diagnostic only: uses ground-truth labels the production system does not have.",
        "in_corpus_queries": len(in_corpus),
        "in_corpus_without_any_relevant_hit": len(in_corpus) - len(with_evidence),
        "out_of_corpus_queries": len(ooc),
        "coverage_k": coverage_k,
        "irrelevant_k": irrelevant_k,
        "rows": rows,
    }


def _share(flags: Sequence[bool]) -> float | None:
    return (sum(1 for f in flags if f) / len(flags)) if flags else None


# --- latency ---------------------------------------------------------------------------------


def latency_stats(values_ms: Sequence[float]) -> dict[str, float | int]:
    if not values_ms:
        return {"count": 0}
    s = sorted(values_ms)
    n = len(s)
    return {
        "count": n,
        "min_ms": s[0],
        "median_ms": s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2,
        "p95_ms": s[max(0, math.ceil(0.95 * n) - 1)],  # nearest-rank
        "max_ms": s[-1],
        "mean_ms": sum(s) / n,
    }


# --- failures --------------------------------------------------------------------------------


def failures(evaluations: Sequence[QueryEvaluation], k: int = 5) -> list[dict[str, Any]]:
    """In-corpus queries with hit_rate@1 = 0 or section_recall@k < 1, with what
    is missing and what outranked the first relevant hit."""
    out = []
    for e in evaluations:
        if not e.has_labels:
            continue
        m1, mk = e.metrics_at(1), e.metrics_at(k)
        if m1["hit_rate"] == 1.0 and mk["section_recall"] == 1.0:
            continue
        first = e.first_relevant_rank()
        out.append({
            "query_id": e.query_id,
            "query_type": e.query_type,
            "first_relevant_rank": first,
            f"section_recall_at_{k}": mk["section_recall"],
            "sections": [
                {"document": l.document, "section": l.section, "found_at_rank": e.section_rank(l)} for l in e.labels
            ],
            "outranking_hits": [
                {"rank": h.rank, "document": h.document, "heading": h.headings[-1] if h.headings else None, "score": h.score}
                for h in e.hits
                if first is None and h.rank <= k or first is not None and h.rank < first
            ],
            "best_relevant_score": e.best_relevant_score(),
        })
    return out


# --- markdown report ---------------------------------------------------------------------------


def _f(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def run_strategy(results: dict[str, Any]) -> str:
    return results["run"].get("strategy", "semantic")


def strategy_results(results: dict[str, Any], strategy: str) -> dict[str, Any]:
    """A self-contained results document for one strategy of a run. The
    semantic strategy IS the top level (older reports have no strategy key at
    all); another strategy's block replaces the per-strategy keys."""
    blocks = set(strategy_keys(results)) | set(STRATEGIES)
    if strategy == "semantic":
        return {**{k: v for k, v in results.items() if k not in blocks}, "run": {**results["run"], "strategy": "semantic"}}
    block = results.get(strategy)
    if block is None:
        raise ValueError(f"run {results['run']['label']!r} has no {strategy!r} results (strategies: {results['run'].get('strategies', ['semantic'])})")
    base = {k: v for k, v in results.items() if k not in STRATEGY_BLOCK_KEYS and k not in blocks}
    return {**base, **block, "run": {**results["run"], "strategy": strategy}}


def render_markdown(results: dict[str, Any]) -> str:
    cfg, prov = results["config"], results["provenance"]
    strategy = run_strategy(results)
    lines: list[str] = []
    add = lines.append
    if strategy == "semantic":
        add(f"# Retrieval evaluation baseline — {results['run']['label']}")
    else:
        add(f"# Retrieval evaluation — {results['run']['label']} — {strategy} strategy")
    add("")
    add(f"Generated {results['run']['timestamp']} against `{cfg['base_url']}`.")
    add("")
    add("## Provenance")
    add("")
    add(f"- Code: commit `{prov['git_commit']}`" + (" **with uncommitted changes**: " + ", ".join(prov["uncommitted_files"]) if prov["uncommitted_files"] else " (clean working tree)"))
    m = prov["model"]
    add(f"- Model: `{m['name']}` revision `{m['revision']}` fingerprint `{m['fingerprint']}` ({m['dimension']}-d)")
    add(f"- Stored chunking config (from the ingested documents): `{prov['chunking']}`")
    add(f"- Evaluation queries: `{cfg['queries_file']}` sha256 `{prov['queries_sha256']}` ({results['run']['query_count']} queries)")
    add(f"- Corpus identity (combined sha256 of the {len(prov['corpus'])} PDFs): `{prov['corpus_sha256']}`")
    if strategy == "semantic":
        add(f"- Isolation: every search filtered to the {len(prov['corpus'])} corpus document ids; compatible_documents asserted = {len(prov['corpus'])}, incompatible = 0.")
    es = prov.get("elasticsearch")
    fusion = results.get("fusion")
    rerank = results.get("rerank")
    if fusion is not None:
        add(f"- Fusion: Reciprocal Rank Fusion, k = {fusion['rrf_k']}, candidate depth {fusion['candidate_depth']} per strategy (requested; actual candidates per query are recorded: "
            f"mean semantic {_f(fusion['mean_candidates']['semantic'], 1)}, mean keyword {_f(fusion['mean_candidates']['keyword'], 1)}, mean fused {_f(fusion['mean_candidates']['fused'], 1)}). "
            f"Keyword candidates filtered by the loaded model's fingerprint; every response asserted degraded = false.")
    if rerank is not None:
        rm = rerank["model"]
        add(f"- Reranking: cross-encoder `{rm['name']}` revision `{rm['revision']}` fingerprint `{rm['fingerprint']}`, output `{rm['output']}` (raw logits, never a probability), "
            f"max {rm['max_tokens']} tokens per pair, batch size {rerank['batch_size']}. Candidates: the {rerank['candidates']} pool at depth {rerank['candidate_depth']} "
            f"(mean pool size {_f(rerank['mean_pool_size'], 1)}, min {rerank['min_pool_size']}, max {rerank['max_pool_size']}; "
            f"mean section recall of the pool before reranking {_f(rerank['mean_pool_section_recall'])}, queries with every labelled section in the pool "
            f"{rerank['queries_with_full_pool_recall']}/{rerank['in_corpus_queries']}). Pairs scored {rerank['pairs_scored_total']}, truncated pairs {rerank['truncated_pairs_total']}; "
            f"mean inference {_f(rerank['mean_inference_ms'], 1)} ms (p95 {_f(rerank['p95_inference_ms'], 1)} ms), mean wait for the inference slot {_f(rerank['mean_queue_wait_ms'], 1)} ms. "
            f"Every response asserted degraded = false and pairs scored = pool size.")
    if es is not None and strategy != "semantic" and (rerank is None or rerank["candidates"] == "hybrid"):
        iso = es["isolation"]
        add(f"- Elasticsearch `{es['version']}` (Lucene `{es['lucene_version']}`), index `{es['index']}`, analyzer `{es['analyzer']}`, query fields `{es['query_fields']}`, settings `{es['settings']}`, mapping fingerprint `{es['mapping_fingerprint']}` (stored in the index: `{es['stored_mapping_fingerprint']}`).")
        add(f"- Isolation: the index holds exactly the corpus chunks: {iso['index_chunk_ids']} indexed ids = {iso['postgres_chunk_ids']} PostgreSQL ids of the {len(prov['corpus'])} corpus documents (exact set match: {iso['exact_match']}, extra {iso['extra_in_index']}, missing {iso['missing_from_index']}); every search filtered to those document ids with stored = indexed = index total asserted.")
    add(f"- K values {cfg['k_values']} sliced from one top-{cfg['top_k']} request per query; thresholds {cfg['threshold_grid']['start']}–{cfg['threshold_grid']['stop']} step {cfg['threshold_grid']['step']}.")
    add("")
    add("| Corpus file | sha256 | document_id | chunks |")
    add("|---|---|---|---|")
    for d in prov["corpus"]:
        add(f"| {d['filename']} | `{d['sha256'][:16]}…` | `{d['document_id']}` | {d['chunk_count']} |")
    add("")

    add("## Metrics by query type")
    add("")
    add("Section-level Recall@K counts distinct labelled sections; chunk-level Precision@K counts relevant chunks over a fixed denominator K (positions beyond the returned list count as non-relevant). Out-of-corpus queries have no labels and are excluded here.")
    add("")
    agg = results["metrics"]
    ks = [str(k) for k in cfg["k_values"]]
    for metric, title in (("hit_rate", "Hit Rate@K"), ("section_recall", "Section-level Recall@K"), ("chunk_precision", "Chunk-level Precision@K"), ("mrr", "MRR@K")):
        add(f"### {title}")
        add("")
        add("| type | n | " + " | ".join(f"K={k}" for k in ks) + " |")
        add("|---|---|" + "|".join("---" for _ in ks) + "|")
        for name, block in agg.items():
            add(f"| {name} | {block['queries']} | " + " | ".join(_f(block["at_k"][k][metric]) for k in ks) + " |")
        add("")

    add("## Out-of-corpus queries (no relevant section exists)")
    add("")
    add("| query | top-1 score | top-5 min | top-5 max |")
    add("|---|---|---|---|")
    for r in results["out_of_corpus"]:
        add(f"| {r['query_id']} | {_f(r['top1_score'])} | {_f(r['top5_min'])} | {_f(r['top5_max'])} |")
    add("")

    th = results["threshold_analysis"]
    add("## Threshold analysis (diagnostic, not a production rule)")
    add("")
    if th is None:
        if rerank is not None:
            add("Not computed for this strategy: the scores are the cross-encoder's raw logits (unbounded, query-dependent, not probabilities); a fixed 0–1 grid has no meaning. The out-of-corpus score table above is the only score-distribution view.")
        elif fusion is not None:
            add("Not computed for this strategy: fused RRF scores are sums of 1/(k + rank) terms, not similarities; a fixed 0–1 grid has no meaning. The out-of-corpus score table above is the only score-distribution view.")
        else:
            add("Not computed for this strategy: BM25 scores are unbounded and depend on the corpus statistics, so a fixed 0–1 grid has no meaning. The out-of-corpus score table above is the only score-distribution view.")
        add("")
    else:
        add(th["note"] + f" In-corpus queries: {th['in_corpus_queries']} (without any relevant hit in the top {cfg['top_k']}: {th['in_corpus_without_any_relevant_hit']}); out-of-corpus: {th['out_of_corpus_queries']}. A hit is accepted when score ≥ t.")
        add("")
        add("| t | in-corpus top-1 accepted | OOC top-1 accepted (false acceptance) | relevant evidence retained | relevant evidence lost | section recall@5 after filter | irrelevant in-corpus top-5 accepted | OOC top-5 accepted |")
        add("|---|---|---|---|---|---|---|---|")
        for row in th["rows"]:
            t = row["threshold"]
            if round(t * 100) % 5:
                continue
            q, ev, cov, ir = row["query_level"], row["evidence"], row["coverage"], row["irrelevant"]
            add(f"| {t:.2f} | {_f(q['in_corpus_accepted'], 2)} | {_f(q['out_of_corpus_accepted'], 2)} | {_f(ev['retained'], 2)} | {_f(ev['lost'], 2)} | {_f(cov['section_recall_at_5'], 2)} | {_f(ir['in_corpus_top5_accepted'], 2)} | {_f(ir['out_of_corpus_top5_accepted'], 2)} |")
        add("")
        add("The full 0.01-step grid is in `results.json`.")
        add("")

    lat = results["latency"]
    add("## Latency (end-to-end HTTP, client wall clock)")
    add("")
    add(f"- **Top-{cfg['top_k']} request** (the one the metrics come from): median {_f(lat['top_k_request']['median_ms'], 1)} ms, p95 {_f(lat['top_k_request']['p95_ms'], 1)} ms, min {_f(lat['top_k_request']['min_ms'], 1)} ms, max {_f(lat['top_k_request']['max_ms'], 1)} ms over {lat['top_k_request']['count']} requests.")
    add(f"- **Separate top-5 pass** (reference only, not used for metrics): median {_f(lat['top_5_reference']['median_ms'], 1)} ms, p95 {_f(lat['top_5_reference']['p95_ms'], 1)} ms over {lat['top_5_reference']['count']} requests.")
    add("- Metrics at K < 50 are slices of the top-50 response and have no latency of their own.")
    add("")

    add("## Per-query failures (hit_rate@1 = 0 or section_recall@5 < 1)")
    add("")
    if not results["failures"]:
        add("None.")
    for f in results["failures"]:
        add(f"### {f['query_id']} ({f['query_type']}) — first relevant at rank {f['first_relevant_rank']}, section recall@5 {_f(f['section_recall_at_5'], 2)}")
        add("")
        for s in f["sections"]:
            where = f"rank {s['found_at_rank']}" if s["found_at_rank"] is not None else f"not in top {cfg['top_k']}"
            add(f"- expected `{s['document']}` / {s['section']}: {where}")
        if f["outranking_hits"]:
            add("- outranked by:")
            for h in f["outranking_hits"]:
                add(f"  - #{h['rank']} {_f(h['score'])} `{h['document']}` / {h['heading']}")
        add("")

    add("## Limitations")
    add("")
    for item in results["limitations"]:
        add(f"- {item}")
    add("")
    return "\n".join(lines)


# --- comparing two runs ------------------------------------------------------------------------

COMPARABLE_CONFIG_KEYS: tuple[str, ...] = (
    "top_k", "k_values", "threshold_grid", "queries_file", "coverage_k", "irrelevant_k", "intended_chunking",
)


class NotComparableError(ValueError):
    """Two runs measured different things; a metric delta would be meaningless."""


def check_comparable(before: dict[str, Any], after: dict[str, Any]) -> None:
    """Same corpus bytes, same queries file, same model, same evaluation
    configuration (K values, top_k, thresholds, intended chunking). The
    chunking ALGORITHM (provenance.chunking.chunker_version) and the code commit
    are allowed to differ: they are what a comparison is for."""
    checks = {
        "corpus_sha256": (before["provenance"]["corpus_sha256"], after["provenance"]["corpus_sha256"]),
        "queries_sha256": (before["provenance"]["queries_sha256"], after["provenance"]["queries_sha256"]),
        "model.fingerprint": (before["provenance"]["model"]["fingerprint"], after["provenance"]["model"]["fingerprint"]),
        "model.name": (before["provenance"]["model"]["name"], after["provenance"]["model"]["name"]),
        "query_count": (before["run"]["query_count"], after["run"]["query_count"]),
    }
    for key in COMPARABLE_CONFIG_KEYS:
        checks[f"config.{key}"] = (before["config"].get(key), after["config"].get(key))
    mismatches = [f"{k}: {a!r} != {b!r}" for k, (a, b) in checks.items() if a != b]
    if mismatches:
        raise NotComparableError("runs are not comparable: " + "; ".join(mismatches))


def evaluations_from_results(results: dict[str, Any]) -> list[QueryEvaluation]:
    """Rebuild per-query evaluations from a results.json, trusting its recorded
    match decisions (the chunk text is not stored, so matches are not redone)."""
    out = []
    for q in results["queries"]:
        labels = tuple(Label(l["document"], l["section"]) for l in q["labels"])
        hits = tuple(
            Hit(rank=h["rank"], score=h["score"], document=h["document"], headings=tuple(h["headings"]),
                chunk_id=h["chunk_id"], chunk_index=h["chunk_index"])
            for h in q["hits"]
        )
        matched = tuple(frozenset(Label(m["document"], m["section"]) for m in h["matched_sections"]) for h in q["hits"])
        out.append(QueryEvaluation(q["id"], q["type"], labels, hits, matched))
    return out


def _rank_better(before: int | None, after: int | None) -> int:
    """-1 regressed, 0 unchanged, +1 improved (None = not retrieved, worst)."""
    if before == after:
        return 0
    if after is None:
        return -1
    if before is None:
        return 1
    return 1 if after < before else -1


def _verdict(signals: Sequence[int]) -> str:
    if any(s > 0 for s in signals) and any(s < 0 for s in signals):
        return "mixed"
    if any(s > 0 for s in signals):
        return "improved"
    if any(s < 0 for s in signals):
        return "regressed"
    return "unchanged"


def _title_only_hits(evaluations: Sequence[QueryEvaluation]) -> dict[str, Any]:
    """Distinct retrieved chunks whose heading path is a single level (the
    document title alone) and that match no label: the title-only artefact as
    it shows up in results. Measured over the top-5 and over all hits."""
    all_hits = {(h.document, h.chunk_index) for e in evaluations for h, m in zip(e.hits, e.matched) if len(h.headings) == 1 and not m}
    top5 = {(h.document, h.chunk_index) for e in evaluations for h, m in zip(e.hits[:5], e.matched[:5]) if len(h.headings) == 1 and not m}
    queries_top5 = sum(1 for e in evaluations if any(len(h.headings) == 1 and not m for h, m in zip(e.hits[:5], e.matched[:5])))
    return {"distinct_chunks_in_all_hits": len(all_hits), "distinct_chunks_in_top5": len(top5), "queries_with_one_in_top5": queries_top5}


def compare_results(before: dict[str, Any], after: dict[str, Any], k_detail: int = 5) -> dict[str, Any]:
    check_comparable(before, after)
    ev_before = {e.query_id: e for e in evaluations_from_results(before)}
    ev_after = {e.query_id: e for e in evaluations_from_results(after)}
    if set(ev_before) != set(ev_after):
        raise NotComparableError(f"query ids differ: {sorted(set(ev_before) ^ set(ev_after))}")

    def run_summary(r: dict[str, Any]) -> dict[str, Any]:
        es = r["provenance"].get("elasticsearch")
        return {
            "label": r["run"]["label"], "timestamp": r["run"]["timestamp"], "strategy": run_strategy(r),
            "git_commit": r["provenance"]["git_commit"],
            "uncommitted_files": r["provenance"]["uncommitted_files"], "chunking": r["provenance"]["chunking"],
            "total_chunks": sum(d["chunk_count"] for d in r["provenance"]["corpus"]),
            "elasticsearch": None if es is None or run_strategy(r) == "semantic" else {
                "version": es["version"], "index": es["index"], "analyzer": es["analyzer"], "mapping_fingerprint": es["mapping_fingerprint"]},
            "fusion": None if r.get("fusion") is None else {"rrf_k": r["fusion"]["rrf_k"], "candidate_depth": r["fusion"]["candidate_depth"]},
            "rerank": None if r.get("rerank") is None else {
                "candidates": r["rerank"]["candidates"], "candidate_depth": r["rerank"]["candidate_depth"],
                "model": r["rerank"]["model"]["name"], "fingerprint": r["rerank"]["model"]["fingerprint"], "output": r["rerank"]["model"]["output"],
                "mean_pool_section_recall": r["rerank"]["mean_pool_section_recall"], "mean_inference_ms": r["rerank"]["mean_inference_ms"]},
        }

    metrics: dict[str, Any] = {}
    for group, block_a in after["metrics"].items():
        block_b = before["metrics"].get(group)
        if block_b is None:
            continue
        metrics[group] = {"queries": block_a["queries"], "at_k": {}}
        for k, vals in block_a["at_k"].items():
            metrics[group]["at_k"][k] = {
                m: {"before": block_b["at_k"][k][m], "after": vals[m], "delta": vals[m] - block_b["at_k"][k][m]}
                for m in METRIC_NAMES
            }

    latency = {}
    for pass_name in ("top_k_request", "top_5_reference"):
        la, lb = after["latency"][pass_name], before["latency"][pass_name]
        latency[pass_name] = {
            stat: {"before": lb.get(stat), "after": la.get(stat), "delta": (la[stat] - lb[stat]) if stat in la and stat in lb else None}
            for stat in ("median_ms", "p95_ms", "max_ms")
        }

    queries = []
    for qid in sorted(ev_before):
        b, a = ev_before[qid], ev_after[qid]
        row: dict[str, Any] = {"query_id": qid, "query_type": a.query_type,
                               "top1_score": {"before": b.hits[0].score if b.hits else None, "after": a.hits[0].score if a.hits else None}}
        if a.has_labels:
            rb, ra = b.first_relevant_rank(), a.first_relevant_rank()
            recb, reca = b.metrics_at(k_detail)["section_recall"], a.metrics_at(k_detail)["section_recall"]
            precb, preca = b.metrics_at(k_detail)["chunk_precision"], a.metrics_at(k_detail)["chunk_precision"]
            row.update({
                "first_relevant_rank": {"before": rb, "after": ra},
                f"section_recall_at_{k_detail}": {"before": recb, "after": reca},
                f"chunk_precision_at_{k_detail}": {"before": precb, "after": preca},
                "verdict": _verdict([_rank_better(rb, ra), (reca > recb) - (reca < recb), (preca > precb) - (preca < precb)]),
            })
        else:
            row["verdict"] = "out_of_corpus"
        queries.append(row)

    fb = {f["query_id"] for f in before["failures"]}
    fa = {f["query_id"] for f in after["failures"]}
    chunk_counts = []
    before_counts = {d["filename"]: d["chunk_count"] for d in before["provenance"]["corpus"]}
    for d in after["provenance"]["corpus"]:
        chunk_counts.append({"filename": d["filename"], "before": before_counts.get(d["filename"]), "after": d["chunk_count"]})

    return {
        "before": run_summary(before),
        "after": run_summary(after),
        "k_detail": k_detail,
        "metrics": metrics,
        "latency": latency,
        "queries": queries,
        "verdict_counts": {v: sum(1 for q in queries if q["verdict"] == v) for v in ("improved", "regressed", "mixed", "unchanged", "out_of_corpus")},
        "failures": {"before_only": sorted(fb - fa), "after_only": sorted(fa - fb), "both": sorted(fa & fb)},
        "chunk_counts": chunk_counts,
        "title_only_hits": {"before": _title_only_hits(list(ev_before.values())), "after": _title_only_hits(list(ev_after.values()))},
    }


def _delta(d: dict[str, Any], digits: int = 3) -> str:
    if d["before"] is None or d["after"] is None:
        return f"{_f(d['before'], digits)} → {_f(d['after'], digits)}"
    sign = "+" if d["delta"] > 0 else ""
    return f"{_f(d['before'], digits)} → {_f(d['after'], digits)} ({sign}{d['delta']:.{digits}f})"


def render_comparison(cmp: dict[str, Any]) -> str:
    b, a = cmp["before"], cmp["after"]
    lines: list[str] = []
    add = lines.append
    same_strategy = b["strategy"] == a["strategy"]
    if same_strategy:
        add(f"# Retrieval comparison — {b['label']} → {a['label']}")
        add("")
        add("Same corpus bytes, queries file, model fingerprint and evaluation configuration (verified before comparing). Only the code and the chunking algorithm differ.")
    else:
        add(f"# Retrieval strategy comparison — {b['strategy']} → {a['strategy']} ({b['label']} → {a['label']})")
        add("")
        add(f"Same corpus bytes, queries file, model fingerprint and evaluation configuration (verified before comparing). The retrieval strategy differs: `{b['strategy']}` (before) vs `{a['strategy']}` (after). Ranks and label-based metrics are comparable; the top-1 scores are not (different score kinds, e.g. cosine similarity vs BM25 vs fused RRF).")
    add("")
    add("| | before | after |")
    add("|---|---|---|")
    add(f"| run | `{b['label']}` ({b['timestamp']}) | `{a['label']}` ({a['timestamp']}) |")
    add(f"| strategy | {b['strategy']} | {a['strategy']} |")
    add(f"| commit | `{b['git_commit'][:12]}`{' + uncommitted' if b['uncommitted_files'] else ''} | `{a['git_commit'][:12]}`{' + uncommitted' if a['uncommitted_files'] else ''} |")
    add(f"| chunking | `{b['chunking']}` | `{a['chunking']}` |")
    add(f"| total chunks | {b['total_chunks']} | {a['total_chunks']} |")
    if b.get("fusion") or a.get("fusion"):
        fmt = lambda f: "—" if not f else f"RRF k={f['rrf_k']}, depth {f['candidate_depth']}"  # noqa: E731
        add(f"| fusion | {fmt(b.get('fusion'))} | {fmt(a.get('fusion'))} |")
    if b.get("rerank") or a.get("rerank"):
        fmt = lambda r: "—" if not r else f"`{r['model']}` ({r['output']}) over the {r['candidates']} pool, depth {r['candidate_depth']}; pool recall {_f(r['mean_pool_section_recall'])}, mean inference {_f(r['mean_inference_ms'], 1)} ms"  # noqa: E731
        add(f"| rerank | {fmt(b.get('rerank'))} | {fmt(a.get('rerank'))} |")
    for side, s in (("before", b), ("after", a)):
        if s["elasticsearch"]:
            e = s["elasticsearch"]
            add(f"| elasticsearch ({side}) | " + (f"`{e['version']}` index `{e['index']}` analyzer `{e['analyzer']}` mapping `{e['mapping_fingerprint'][:12]}…`" if side == "before" else "") + " | "
                + (f"`{e['version']}` index `{e['index']}` analyzer `{e['analyzer']}` mapping `{e['mapping_fingerprint'][:12]}…`" if side == "after" else "") + " |")
    add("")
    add("## Chunk counts per document")
    add("")
    add("| file | before | after |")
    add("|---|---|---|")
    for c in cmp["chunk_counts"]:
        add(f"| {c['filename']} | {c['before']} | {c['after']} |")
    add("")
    t = cmp["title_only_hits"]
    add("## Title-only chunks among retrieved hits")
    add("")
    add("Chunks whose heading path is a single level and that match no label (the artefact being measured).")
    add("")
    add("| | before | after |")
    add("|---|---|---|")
    for key, title in (("distinct_chunks_in_all_hits", "distinct such chunks in any top-50 list"), ("distinct_chunks_in_top5", "distinct such chunks in a top-5"), ("queries_with_one_in_top5", "queries with one in their top-5")):
        add(f"| {title} | {t['before'][key]} | {t['after'][key]} |")
    add("")
    add("## Metrics (before → after, delta)")
    add("")
    for metric, title in (("hit_rate", "Hit Rate@K"), ("section_recall", "Section-level Recall@K"), ("chunk_precision", "Chunk-level Precision@K"), ("mrr", "MRR@K")):
        add(f"### {title}")
        add("")
        ks = list(next(iter(cmp["metrics"].values()))["at_k"]) if cmp["metrics"] else []
        add("| type | n | " + " | ".join(f"K={k}" for k in ks) + " |")
        add("|---|---|" + "|".join("---" for _ in ks) + "|")
        for group, block in cmp["metrics"].items():
            add(f"| {group} | {block['queries']} | " + " | ".join(_delta(block["at_k"][k][metric]) for k in ks) + " |")
        add("")
    add("## Latency (same host required for this to mean anything)")
    add("")
    add("| pass | median | p95 | max |")
    add("|---|---|---|---|")
    for pass_name, row in cmp["latency"].items():
        add(f"| {pass_name} | " + " | ".join(_delta(row[s], 1) + " ms" for s in ("median_ms", "p95_ms", "max_ms")) + " |")
    add("")
    kd = cmp["k_detail"]
    vc = cmp["verdict_counts"]
    add(f"## Per-query changes (first relevant rank, section recall@{kd}, chunk precision@{kd})")
    add("")
    add(f"Improved {vc['improved']}, regressed {vc['regressed']}, mixed {vc['mixed']}, unchanged {vc['unchanged']}; {vc['out_of_corpus']} out-of-corpus queries (top-1 score only).")
    add("")
    add(f"| query | type | first relevant rank | section recall@{kd} | chunk precision@{kd} | top-1 score | verdict |")
    add("|---|---|---|---|---|---|---|")
    for q in cmp["queries"]:
        if q["verdict"] == "out_of_corpus":
            add(f"| {q['query_id']} | {q['query_type']} | — | — | — | {_f(q['top1_score']['before'])} → {_f(q['top1_score']['after'])} | out-of-corpus |")
            continue
        fr = q["first_relevant_rank"]
        add(f"| {q['query_id']} | {q['query_type']} | {fr['before']} → {fr['after']} | "
            f"{_f(q[f'section_recall_at_{kd}']['before'], 2)} → {_f(q[f'section_recall_at_{kd}']['after'], 2)} | "
            f"{_f(q[f'chunk_precision_at_{kd}']['before'], 2)} → {_f(q[f'chunk_precision_at_{kd}']['after'], 2)} | "
            f"{_f(q['top1_score']['before'])} → {_f(q['top1_score']['after'])} | {q['verdict']} |")
    add("")
    f = cmp["failures"]
    add("## Failure set (hit_rate@1 = 0 or section_recall@5 < 1)")
    add("")
    add(f"- fixed (before only): {', '.join(f['before_only']) or 'none'}")
    add(f"- new (after only): {', '.join(f['after_only']) or 'none'}")
    add(f"- persisting: {', '.join(f['both']) or 'none'}")
    add("")
    return "\n".join(lines)


# --- strategy / depth sweep table -------------------------------------------------------------------


def render_strategy_sweep(results: dict[str, Any], focus_ids: Sequence[str] = ()) -> str:
    """One table across every strategy block of a run (semantic, keyword, each
    hybrid depth): quality at comparable cutoffs, latency, actual candidate
    counts; then the first relevant rank of every in-corpus query per block,
    with the focus queries (e.g. q25, q27, q28 and the paraphrases) marked."""
    keys = strategy_keys(results)
    blocks = {k: strategy_results(results, k) for k in keys}
    lines: list[str] = []
    add = lines.append
    add(f"# Strategy and candidate-depth sweep — {results['run']['label']}")
    add("")
    add("Same corpus, queries, model and isolation for every column (one run, one snapshot). Hybrid columns differ only in the "
        "candidate depth requested from EACH strategy; top_k was 50 for every request, so a hybrid list holds at most "
        "(semantic candidates + keyword candidates) distinct chunks and metrics at K beyond that length see a shorter list, never a deeper fetch. "
        "Rerank columns score the whole candidate pool (semantic top-N, or the union of semantic and keyword top-N) with the cross-encoder; "
        "`pool recall` is the mean section recall of that pool BEFORE reranking (the ceiling), `rerank ms` the mean cross-encoder inference time per query.")
    add("")
    add("| strategy | config | mean candidates (sem / kw / pool) | pool recall | Hit@1 | Recall@5 | Precision@5 | Recall@10 | MRR@10 | median ms | p95 ms | rerank ms | failures |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        r = blocks[k]
        agg = r["metrics"]["all_in_corpus"]["at_k"]
        lat = r["latency"]["top_k_request"]
        fusion, rerank = r.get("fusion"), r.get("rerank")
        if rerank is not None:
            desc = f"cross-encoder over the {rerank['candidates']} pool, depth {rerank['candidate_depth']}"
            mc = rerank["mean_candidates"]
            cand = f"{_f(mc['semantic'], 1)} / {('—' if mc.get('keyword') is None else _f(mc['keyword'], 1))} / {_f(rerank['mean_pool_size'], 1)}"
            recall, rr_ms = _f(rerank["mean_pool_section_recall"]), _f(rerank["mean_inference_ms"], 1)
        elif fusion is not None:
            desc = f"RRF k={fusion['rrf_k']}, depth {fusion['candidate_depth']}"
            cand = f"{_f(fusion['mean_candidates']['semantic'], 1)} / {_f(fusion['mean_candidates']['keyword'], 1)} / {_f(fusion['mean_candidates']['fused'], 1)}"
            recall, rr_ms = "—", "—"
        else:
            desc, cand, recall, rr_ms = "—", "—", "—", "—"
        cell = lambda kk, m: _f(agg[kk][m]) if kk in agg else "—"  # noqa: E731  (a run may use other K values)
        add(f"| {k} | {desc} | {cand} | {recall} | {cell('1', 'hit_rate')} | {cell('5', 'section_recall')} | {cell('5', 'chunk_precision')} | "
            f"{cell('10', 'section_recall')} | {cell('10', 'mrr')} | {_f(lat['median_ms'], 1)} | {_f(lat['p95_ms'], 1)} | {rr_ms} | {len(r['failures'])} |")
    add("")
    add("## First relevant rank per in-corpus query")
    add("")
    add("`—` = no relevant chunk in the returned list. Focus queries are marked with `*`.")
    add("")
    add("| query | type | " + " | ".join(keys) + " |")
    add("|---|---|" + "|".join("---" for _ in keys) + "|")
    evals = {k: {e.query_id: e for e in evaluations_from_results(blocks[k])} for k in keys}
    first = blocks["semantic"]
    for q in first["queries"]:
        if not q["labels"]:
            continue
        qid = q["id"]
        mark = "*" if qid in focus_ids else ""
        cells = []
        for k in keys:
            e = evals[k].get(qid)
            rank = e.first_relevant_rank() if e is not None else None
            recall = e.metrics_at(5)["section_recall"] if e is not None else None
            cells.append(("—" if rank is None else str(rank)) + (f" (R@5 {recall:.2f})" if recall is not None and len(q["labels"]) > 1 else ""))
        add(f"| {qid}{mark} | {q['type']} | " + " | ".join(cells) + " |")
    add("")

    rerank_keys = [k for k in keys if blocks[k].get("rerank") is not None]
    if rerank_keys:
        add("## Candidate pool per in-corpus query (rerank blocks)")
        add("")
        add("Per block: `pool size · section recall of the pool · first relevant pool rank → first relevant rank after reranking`. "
            "A pool recall below 1.00 cannot be repaired by any reranker; a pool rank far from the reranked rank is what the cross-encoder changed.")
        add("")
        add("| query | type | " + " | ".join(rerank_keys) + " |")
        add("|---|---|" + "|".join("---" for _ in rerank_keys) + "|")
        for q in first["queries"]:
            if not q["labels"]:
                continue
            qid = q["id"]
            mark = "*" if qid in focus_ids else ""
            cells = []
            for k in rerank_keys:
                rq = next((x for x in blocks[k]["queries"] if x["id"] == qid), None)
                e = evals[k].get(qid)
                if rq is None or e is None or "pool_summary" not in rq:
                    cells.append("—")
                    continue
                ps = rq["pool_summary"]
                after = e.first_relevant_rank()
                cells.append(f"{ps['pool_size']} · {ps['section_recall']:.2f} · {ps['first_relevant_pool_rank'] if ps['first_relevant_pool_rank'] is not None else '—'} → {after if after is not None else '—'}")
            add(f"| {qid}{mark} | {q['type']} | " + " | ".join(cells) + " |")
        add("")
    return "\n".join(lines) + "\n"
