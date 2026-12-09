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


def render_markdown(results: dict[str, Any]) -> str:
    cfg, prov = results["config"], results["provenance"]
    lines: list[str] = []
    add = lines.append
    add(f"# Retrieval evaluation baseline — {results['run']['label']}")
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
    add(f"- Isolation: every search filtered to the {len(prov['corpus'])} corpus document ids; compatible_documents asserted = {len(prov['corpus'])}, incompatible = 0.")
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
