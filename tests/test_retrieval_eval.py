"""Deterministic tests of the evaluation metrics (app/retrieval_eval.py).
No server, model or database: hits are built by hand."""

import math

import pytest

from app.retrieval_eval import (
    Hit,
    Label,
    NotComparableError,
    QueryEvaluation,
    aggregate,
    check_comparable,
    compare_results,
    evaluations_from_results,
    failures,
    latency_stats,
    matches,
    render_comparison,
    render_markdown,
    score_summary,
    strategy_results,
    threshold_analysis,
    threshold_grid,
)

DOC3 = "03_interest_rate_and_fee_schedule"
DOC1 = "01_personal_loan_eligibility"
S31 = Label(DOC3, "3.1 Base Rate and Risk Premium Tiers")
S32 = Label(DOC3, "3.2 Processing Fee")


def hit(rank: int, score: float, document: str, heading: str | None, text: str = "", **kw) -> Hit:
    return Hit(rank=rank, score=score, document=document, headings=(heading,) if heading else (), text=text, **kw)


def q25() -> QueryEvaluation:
    """The worked example from the proposal: ranks 1-2 wrong document, 3.2 at
    rank 3, something irrelevant at rank 4, 3.1 at rank 5."""
    return QueryEvaluation.build("q25", "multi_section", [S31, S32], [
        hit(1, 0.7195, DOC1, "1.3 Credit Score Bands"),
        hit(2, 0.7187, DOC1, "1.6 Guarantor Requirements for Band C Applicants"),
        hit(3, 0.7159, DOC3, "3.2 Processing Fee"),
        hit(4, 0.7145, DOC1, "1.4 Minimum Net Monthly Income Thresholds"),
        hit(5, 0.6897, DOC3, "3.1 Base Rate and Risk Premium Tiers"),
    ])


# --- matching ------------------------------------------------------------------------------


def test_match_requires_same_document_and_exact_heading_or_whole_line() -> None:
    assert matches(hit(1, 0.9, DOC3, "3.2 Processing Fee"), S32)
    assert not matches(hit(1, 0.9, DOC1, "3.2 Processing Fee"), S32)  # wrong document
    assert matches(hit(1, 0.9, DOC3, None, text="intro\n3.2 Processing Fee\nA processing fee of…"), S32)
    assert not matches(hit(1, 0.9, DOC3, None, text="see 13.2 Processing Fee rules"), S32)  # substring, not a line
    assert not matches(hit(1, 0.9, DOC3, None, text="3.2 Processing Fee and more on one line"), S32)
    assert not matches(hit(1, 0.9, DOC3, "Credence Lending Policy Manual, Part 3"), S32)  # title-only chunk


def test_hit_from_api_strips_pdf_suffix_and_keeps_headings() -> None:
    raw = {"rank": 2, "score": 0.5, "document": {"filename": "03_interest_rate_and_fee_schedule.PDF"},
           "heuristic_headings": [{"text": "Title"}, {"text": "3.2 Processing Fee"}], "text": "x", "chunk_id": "c", "index": 4}
    h = Hit.from_api(raw)
    assert (h.document, h.headings, h.chunk_index) == (DOC3, ("Title", "3.2 Processing Fee"), 4)


# --- per-query metrics -------------------------------------------------------------------------


def test_worked_example_q25() -> None:
    m = q25().metrics(ks=(1, 3, 5, 10))

    assert m[1] == {"hit_rate": 0.0, "section_recall": 0.0, "chunk_precision": 0.0, "mrr": 0.0}
    assert m[3] == pytest.approx({"hit_rate": 1.0, "section_recall": 0.5, "chunk_precision": 1 / 3, "mrr": 1 / 3})
    assert m[5] == pytest.approx({"hit_rate": 1.0, "section_recall": 1.0, "chunk_precision": 0.4, "mrr": 1 / 3})
    assert m[10] == pytest.approx({"hit_rate": 1.0, "section_recall": 1.0, "chunk_precision": 0.2, "mrr": 1 / 3})


def test_empty_result_list_gives_zero_metrics_without_errors() -> None:
    e = QueryEvaluation.build("q", "direct", [S32], [])

    for k in (1, 5, 50):
        assert e.metrics_at(k) == {"hit_rate": 0.0, "section_recall": 0.0, "chunk_precision": 0.0, "mrr": 0.0}
    assert e.first_relevant_rank() is None and e.best_relevant_score() is None


def test_fewer_than_k_hits_keep_the_fixed_denominator() -> None:
    e = QueryEvaluation.build("q", "direct", [S32], [hit(1, 0.9, DOC3, "3.2 Processing Fee")])

    assert e.metrics_at(50)["chunk_precision"] == pytest.approx(1 / 50)  # missing positions are non-relevant
    assert e.metrics_at(50)["section_recall"] == 1.0 and e.metrics_at(50)["mrr"] == 1.0


def test_same_section_in_two_chunks_counts_once_for_recall_twice_for_precision() -> None:
    e = QueryEvaluation.build("q", "direct", [S31, S32], [
        hit(1, 0.9, DOC3, "3.2 Processing Fee"),
        hit(2, 0.8, DOC3, "3.2 Processing Fee"),  # continuation chunk of the same section
        hit(3, 0.7, DOC1, "1.3 Credit Score Bands"),
    ])
    m = e.metrics_at(3)

    assert m["section_recall"] == 0.5  # 3.2 covered once; 3.1 missing
    assert m["chunk_precision"] == pytest.approx(2 / 3)  # both 3.2 chunks are relevant hits
    assert m["hit_rate"] == 1.0 and m["mrr"] == 1.0


def test_mrr_depends_on_k() -> None:
    e = QueryEvaluation.build("q", "direct", [S32], [
        hit(1, 0.9, DOC1, "x"), hit(2, 0.8, DOC1, "y"), hit(3, 0.7, DOC3, "3.2 Processing Fee"),
    ])
    assert e.metrics_at(2)["mrr"] == 0.0 and e.metrics_at(3)["mrr"] == pytest.approx(1 / 3)


def test_metrics_are_undefined_without_labels() -> None:
    with pytest.raises(ValueError):
        QueryEvaluation.build("q33", "out_of_corpus", [], [hit(1, 0.5, DOC1, "x")]).metrics_at(1)


# --- aggregation -------------------------------------------------------------------------------


def test_aggregate_by_type_and_overall_excludes_out_of_corpus() -> None:
    direct = QueryEvaluation.build("a", "direct", [S32], [hit(1, 0.9, DOC3, "3.2 Processing Fee")])
    ooc = QueryEvaluation.build("z", "out_of_corpus", [], [hit(1, 0.4, DOC1, "x")])
    agg = aggregate([direct, q25(), ooc], ks=(1, 5))

    assert set(agg) == {"direct", "multi_section", "all_in_corpus"}
    assert agg["all_in_corpus"]["queries"] == 2
    assert agg["all_in_corpus"]["at_k"]["1"]["hit_rate"] == 0.5  # (1 + 0) / 2
    assert agg["all_in_corpus"]["at_k"]["5"]["section_recall"] == 1.0
    assert agg["direct"]["at_k"]["5"]["chunk_precision"] == pytest.approx(0.2)


def test_out_of_corpus_score_summary() -> None:
    ooc = QueryEvaluation.build("z", "out_of_corpus", [], [hit(1, 0.57, DOC1, "x"), hit(2, 0.55, DOC1, "y")])
    assert score_summary([ooc]) == [{"query_id": "z", "query_type": "out_of_corpus", "top1_score": 0.57, "top5_min": 0.55, "top5_max": 0.57, "hits": 2}]


# --- threshold analysis ----------------------------------------------------------------------------


def test_threshold_views_are_derived_from_the_data_including_negative_and_exact_scores() -> None:
    # A: relevant top-1 at exactly 0.80. B: irrelevant top-1 at exactly 1.0, relevant hit at -0.2
    # (cosine can be negative). C: no relevant hit at all. OOC: scores 0.5 and -1.0.
    # Expected values below are counted from these numbers, not assumed from the threshold.
    a = QueryEvaluation.build("a", "direct", [S32], [hit(1, 0.80, DOC3, "3.2 Processing Fee"), hit(2, 0.30, DOC1, "x")])
    b = QueryEvaluation.build("b", "direct", [S31], [hit(1, 1.0, DOC1, "x"), hit(2, -0.2, DOC3, "3.1 Base Rate and Risk Premium Tiers")])
    c = QueryEvaluation.build("c", "direct", [S31], [hit(1, 0.6, DOC1, "x")])
    ooc = QueryEvaluation.build("z", "out_of_corpus", [], [hit(1, 0.5, DOC1, "x"), hit(2, -1.0, DOC1, "y")])
    th = threshold_analysis([a, b, c, ooc], thresholds=[-1.0, 0.0, 0.5, 0.8, 1.0, 1.01])
    rows = {r["threshold"]: r for r in th["rows"]}

    assert th["in_corpus_without_any_relevant_hit"] == 1
    # t = -1.0: every score is >= -1.0, so everything is accepted (derived, not assumed).
    r = rows[-1.0]
    assert r["query_level"] == {"in_corpus_accepted": 1.0, "out_of_corpus_accepted": 1.0}
    assert r["evidence"] == {"retained": 1.0, "lost": 0.0}
    assert r["irrelevant"]["out_of_corpus_top5_accepted"] == 1.0
    # t = 0.0: b's relevant hit (-0.2) and ooc's second hit (-1.0) fall below.
    r = rows[0.0]
    assert r["evidence"] == {"retained": 0.5, "lost": 0.5}
    assert r["irrelevant"]["out_of_corpus_top5_accepted"] == 0.5
    assert r["coverage"]["section_recall_at_5"] == pytest.approx((1 + 0 + 0) / 3)
    # t = 0.5: ooc top-1 is exactly 0.5 -> accepted (>=); a, b, c top-1 all >= 0.5.
    r = rows[0.5]
    assert r["query_level"] == {"in_corpus_accepted": 1.0, "out_of_corpus_accepted": 1.0}
    assert r["irrelevant"]["in_corpus_top5_accepted"] == pytest.approx(2 / 3)  # x@0.30 dropped; x@1.0 and x@0.6 kept
    # t = 0.8: a's best relevant is exactly 0.8 -> retained; ooc top-1 0.5 -> rejected.
    r = rows[0.8]
    assert r["evidence"] == {"retained": 0.5, "lost": 0.5}
    assert r["query_level"] == {"in_corpus_accepted": pytest.approx(2 / 3), "out_of_corpus_accepted": 0.0}
    # t = 1.0: only b's top-1 (exactly 1.0) survives; nothing relevant survives.
    r = rows[1.0]
    assert r["query_level"]["in_corpus_accepted"] == pytest.approx(1 / 3)
    assert r["evidence"] == {"retained": 0.0, "lost": 1.0}
    assert r["coverage"]["section_recall_at_5"] == 0.0
    # t above every possible score rejects everything.
    assert rows[1.01]["query_level"] == {"in_corpus_accepted": 0.0, "out_of_corpus_accepted": 0.0}


def test_threshold_grid_is_inclusive_and_rounded() -> None:
    grid = threshold_grid(0.0, 1.0, 0.01)
    assert len(grid) == 101 and grid[0] == 0.0 and grid[-1] == 1.0 and grid[37] == 0.37


def test_shares_are_none_when_there_is_nothing_to_count() -> None:
    th = threshold_analysis([QueryEvaluation.build("c", "direct", [S31], [])], thresholds=[0.5])
    row = th["rows"][0]
    assert row["query_level"]["in_corpus_accepted"] is None and row["evidence"]["retained"] is None


# --- latency, failures, report --------------------------------------------------------------------


def test_latency_stats_median_and_nearest_rank_p95() -> None:
    s = latency_stats([30, 31, 32, 33, 34, 35, 36, 37, 38, 70])
    assert s["median_ms"] == 34.5 and s["p95_ms"] == 70 and s["min_ms"] == 30 and s["max_ms"] == 70
    assert latency_stats([5])["p95_ms"] == 5 and latency_stats([])["count"] == 0


def test_failures_report_missing_sections_and_outranking_hits() -> None:
    perfect = QueryEvaluation.build("ok", "direct", [S32], [hit(1, 0.9, DOC3, "3.2 Processing Fee")])
    report = failures([perfect, q25()], k=5)

    assert [f["query_id"] for f in report] == ["q25"]
    f = report[0]
    assert f["first_relevant_rank"] == 3 and f["section_recall_at_5"] == 1.0
    assert [s["found_at_rank"] for s in f["sections"]] == [5, 3]
    assert [h["rank"] for h in f["outranking_hits"]] == [1, 2]
    assert f["best_relevant_score"] == 0.7159


def test_markdown_report_renders_every_section() -> None:
    evals = [q25(), QueryEvaluation.build("z", "out_of_corpus", [], [hit(1, 0.41, DOC1, "x")])]
    results = {
        "run": {"label": "unit", "timestamp": "2026-12-09T00:00:00+00:00", "query_count": 2},
        "config": {"base_url": "http://x", "top_k": 50, "k_values": [1, 5], "threshold_grid": {"start": 0, "stop": 1, "step": 0.01},
                   "queries_file": "q.json", "coverage_k": 5, "irrelevant_k": 5, "intended_chunking": {}},
        "provenance": {"git_commit": "abc", "uncommitted_files": ["app/x.py"],
                       "model": {"name": "m", "revision": "r", "fingerprint": "f", "dimension": 384}, "chunking": {"target_tokens": 400},
                       "queries_sha256": "q", "corpus": [{"filename": "a.pdf", "sha256": "s" * 64, "document_id": "d", "chunk_count": 7}], "corpus_sha256": "c"},
        "metrics": aggregate(evals, ks=(1, 5)),
        "out_of_corpus": score_summary([evals[1]]),
        "threshold_analysis": threshold_analysis(evals, threshold_grid()),
        "latency": {"top_k_request": latency_stats([30, 40]), "top_5_reference": latency_stats([20, 25])},
        "failures": failures(evals),
        "limitations": ["one"],
    }
    md = render_markdown(results)

    for heading in ("## Provenance", "with uncommitted changes", "Section-level Recall@K", "Chunk-level Precision@K",
                    "## Out-of-corpus", "## Threshold analysis", "## Latency", "### q25", "## Limitations"):
        assert heading in md, heading
    assert "| 0.50 |" in md and "| 0.51 |" not in md  # 0.05-step table in markdown, full grid in JSON
    assert not math.isnan(float(results["metrics"]["all_in_corpus"]["at_k"]["5"]["mrr"]))


# --- comparing two runs ----------------------------------------------------------------------------

TITLE3 = "Credence Lending Policy Manual, Part 3"


def raw_hit(rank: int, score: float, document: str, headings: list[str], matched: list[Label], idx: int = 0) -> dict:
    return {"rank": rank, "score": score, "chunk_id": f"{document}-{idx}", "document": document, "chunk_index": idx,
            "headings": headings, "matched_sections": [{"document": l.document, "section": l.section} for l in matched]}


def results_doc(label: str, queries: list[dict], chunk_counts=(7, 7), commit="abc", latency=(30.0, 40.0), **overrides) -> dict:
    """A results.json-shaped dict built from raw queries, the way the runner writes it."""
    evals = evaluations_from_results({"queries": queries})
    doc = {
        "run": {"label": label, "timestamp": "2026-12-09T00:00:00+00:00", "query_count": len(queries)},
        "config": {"base_url": "http://x", "top_k": 50, "k_values": [1, 5], "threshold_grid": {"start": 0, "stop": 1, "step": 0.01},
                   "queries_file": "q.json", "coverage_k": 5, "irrelevant_k": 5,
                   "intended_chunking": {"target_tokens": 400, "max_tokens": 480, "overlap_tokens": 50}},
        "provenance": {"git_commit": commit, "uncommitted_files": [],
                       "model": {"name": "m", "revision": "r", "fingerprint": "f", "dimension": 384},
                       "chunking": {"target_tokens": 400, "max_tokens": 480, "overlap_tokens": 50},
                       "queries_sha256": "q", "corpus_sha256": "c",
                       "corpus": [{"filename": "01.pdf", "chunk_count": chunk_counts[0]}, {"filename": "03.pdf", "chunk_count": chunk_counts[1]}]},
        "metrics": aggregate(evals, ks=(1, 5)),
        "latency": {"top_k_request": latency_stats(list(latency)), "top_5_reference": latency_stats([20, 25])},
        "failures": failures(evals),
        "queries": queries,
    }
    for dotted, value in overrides.items():
        target = doc
        *path, last = dotted.split(".")
        for p in path:
            target = target[p]
        target[last] = value
    return doc


def before_after() -> tuple[dict, dict]:
    before = [
        {"id": "q1", "type": "direct", "labels": [{"document": DOC3, "section": S32.section}],
         "hits": [raw_hit(1, 0.80, DOC3, [TITLE3], [], 1), raw_hit(2, 0.78, DOC3, [TITLE3, S32.section], [S32], 3), raw_hit(3, 0.5, DOC1, ["T1", "1.1 Age"], [], 2)]},
        {"id": "q2", "type": "direct", "labels": [{"document": DOC3, "section": S31.section}],
         "hits": [raw_hit(1, 0.85, DOC3, [TITLE3, S31.section], [S31], 2), raw_hit(2, 0.6, DOC3, [TITLE3], [], 1)]},
        {"id": "q3", "type": "multi_section", "labels": [{"document": DOC3, "section": S31.section}, {"document": DOC3, "section": S32.section}],
         "hits": [raw_hit(1, 0.8, DOC3, [TITLE3, S31.section], [S31], 2), raw_hit(2, 0.7, DOC3, [TITLE3, S32.section], [S32], 3)]},
        {"id": "q9", "type": "out_of_corpus", "labels": [], "hits": [raw_hit(1, 0.45, DOC1, ["T1"], [], 1)]},
    ]
    after = [
        {"id": "q1", "type": "direct", "labels": before[0]["labels"],
         "hits": [raw_hit(1, 0.79, DOC3, [TITLE3, S32.section], [S32], 1), raw_hit(2, 0.5, DOC1, ["T1", "1.1 Age"], [], 1)]},  # title chunk gone: improved
        {"id": "q2", "type": "direct", "labels": before[1]["labels"],
         "hits": [raw_hit(1, 0.86, DOC3, [TITLE3, S31.section], [S31], 1)]},  # unchanged rank/recall/precision
        {"id": "q3", "type": "multi_section", "labels": before[2]["labels"],
         "hits": [raw_hit(1, 0.8, DOC3, [TITLE3, S31.section], [S31], 1), raw_hit(2, 0.7, DOC1, ["T1", "1.1 Age"], [], 1)]},  # 3.2 lost: regressed
        {"id": "q9", "type": "out_of_corpus", "labels": [], "hits": [raw_hit(1, 0.44, DOC1, ["T1", "1.1 Age"], [], 1)]},
    ]
    return (results_doc("before", before, chunk_counts=(7, 7), commit="aaa"),
            results_doc("after", after, chunk_counts=(6, 6), commit="bbb", latency=(28.0, 35.0), **{"provenance.chunking": {"target_tokens": 400, "max_tokens": 480, "overlap_tokens": 50, "chunker_version": "2"}}))


@pytest.mark.parametrize("field,value", [
    ("provenance.corpus_sha256", "other"),
    ("provenance.queries_sha256", "other"),
    ("provenance.model.fingerprint", "other"),
    ("config.k_values", [1, 3, 5]),
    ("config.intended_chunking", {"target_tokens": 300, "max_tokens": 480, "overlap_tokens": 50}),
])
def test_runs_with_different_corpus_queries_model_or_config_are_not_comparable(field, value) -> None:
    before, after = before_after()
    target = after
    *path, last = field.split(".")
    for p in path:
        target = target[p]
    target[last] = value

    with pytest.raises(NotComparableError, match=field.split(".")[-1]):
        check_comparable(before, after)
    with pytest.raises(NotComparableError):
        compare_results(before, after)


def test_different_commit_and_chunker_version_are_comparable() -> None:
    before, after = before_after()
    check_comparable(before, after)  # no raise: that difference is the point of comparing
    assert compare_results(before, after)["after"]["chunking"]["chunker_version"] == "2"


def test_comparison_reports_deltas_verdicts_failures_and_title_only_hits() -> None:
    before, after = before_after()

    cmp = compare_results(before, after)

    by_id = {q["query_id"]: q for q in cmp["queries"]}
    assert by_id["q1"]["verdict"] == "improved" and by_id["q1"]["first_relevant_rank"] == {"before": 2, "after": 1}
    assert by_id["q2"]["verdict"] == "unchanged"
    assert by_id["q3"]["verdict"] == "regressed" and by_id["q3"]["section_recall_at_5"] == {"before": 1.0, "after": 0.5}
    assert by_id["q9"]["verdict"] == "out_of_corpus" and by_id["q9"]["top1_score"] == {"before": 0.45, "after": 0.44}
    assert cmp["verdict_counts"] == {"improved": 1, "regressed": 1, "mixed": 0, "unchanged": 1, "out_of_corpus": 1}

    k5 = cmp["metrics"]["all_in_corpus"]["at_k"]["5"]
    assert k5["section_recall"]["before"] == 1.0 and k5["section_recall"]["after"] == pytest.approx(0.8333, abs=1e-3)
    assert k5["section_recall"]["delta"] == pytest.approx(k5["section_recall"]["after"] - 1.0)
    assert cmp["metrics"]["all_in_corpus"]["at_k"]["1"]["hit_rate"] == {"before": pytest.approx(2 / 3), "after": 1.0, "delta": pytest.approx(1 / 3)}
    assert cmp["latency"]["top_k_request"]["median_ms"] == {"before": 35.0, "after": 31.5, "delta": -3.5}
    assert cmp["failures"] == {"before_only": ["q1"], "after_only": ["q3"], "both": []}
    assert cmp["chunk_counts"] == [{"filename": "01.pdf", "before": 7, "after": 6}, {"filename": "03.pdf", "before": 7, "after": 6}]
    assert cmp["before"]["total_chunks"] == 14 and cmp["after"]["total_chunks"] == 12
    # title-only artefact: before, DOC3's title chunk (index 1) and DOC1's title chunk (q9) appear; after, none
    assert cmp["title_only_hits"]["before"] == {"distinct_chunks_in_all_hits": 2, "distinct_chunks_in_top5": 2, "queries_with_one_in_top5": 3}
    assert cmp["title_only_hits"]["after"] == {"distinct_chunks_in_all_hits": 0, "distinct_chunks_in_top5": 0, "queries_with_one_in_top5": 0}


def test_comparison_markdown_renders_every_section() -> None:
    before, after = before_after()
    md = render_comparison(compare_results(before, after))

    for heading in ("# Retrieval comparison — before → after", "## Chunk counts per document", "## Title-only chunks among retrieved hits",
                    "### Section-level Recall@K", "### Chunk-level Precision@K", "## Latency", "## Per-query changes", "## Failure set",
                    "| q1 | direct | 2 → 1 |", "improved", "regressed", "fixed (before only): q1", "new (after only): q3"):
        assert heading in md, heading


# --- strategies in one run ---------------------------------------------------------------------------


def two_strategy_run() -> dict:
    """A results.json as the runner writes it with --strategies semantic,keyword:
    semantic at the top level (the old layout), keyword nested."""
    semantic, keyword = before_after()
    run = {**semantic, "run": {**semantic["run"], "strategy": "semantic", "strategies": ["semantic", "keyword"]}}
    run["provenance"]["elasticsearch"] = {
        "version": "9.6.0", "lucene_version": "10.5.2", "index": "credence_chunks", "analyzer": "english", "query_fields": ["text", "headings^2"],
        "settings": {"number_of_shards": "1", "number_of_replicas": "0"}, "mapping": {}, "mapping_fingerprint": "m" * 64, "stored_mapping_fingerprint": "m" * 64,
        "isolation": {"postgres_chunk_ids": 49, "index_chunk_ids": 49, "index_total": 49, "exact_match": True, "extra_in_index": 0, "missing_from_index": 0},
    }
    for d in run["provenance"]["corpus"]:  # the report table needs the full corpus rows
        d.update({"sha256": "s" * 64, "document_id": "d"})
    run["keyword"] = {k: keyword[k] for k in ("metrics", "latency", "failures", "queries")}
    run["keyword"]["threshold_analysis"] = None
    run["keyword"]["out_of_corpus"] = []
    run["keyword"]["limitations"] = ["bm25"]
    return run


def test_strategy_results_splits_a_run_without_touching_the_semantic_layout() -> None:
    run = two_strategy_run()

    semantic = strategy_results(run, "semantic")
    keyword = strategy_results(run, "keyword")

    assert "keyword" not in semantic and semantic["metrics"] == run["metrics"] and semantic["run"]["strategy"] == "semantic"
    assert keyword["run"]["strategy"] == "keyword" and keyword["metrics"] == run["keyword"]["metrics"] and keyword["threshold_analysis"] is None
    assert keyword["provenance"] == run["provenance"] and keyword["config"] == run["config"] and "keyword" not in keyword
    old_report = {k: v for k, v in run.items() if k not in ("keyword",)}
    old_report["run"] = {"label": "old", "timestamp": "t", "query_count": 4}  # a report written before strategies existed
    assert strategy_results(old_report, "semantic")["run"]["strategy"] == "semantic"
    with pytest.raises(ValueError, match="no 'keyword' results"):
        strategy_results(old_report, "keyword")


def test_two_strategies_of_one_run_compare_and_render_as_a_strategy_comparison() -> None:
    run = two_strategy_run()
    cmp = compare_results(strategy_results(run, "semantic"), strategy_results(run, "keyword"))

    assert (cmp["before"]["strategy"], cmp["after"]["strategy"]) == ("semantic", "keyword")
    assert cmp["before"]["elasticsearch"] is None and cmp["after"]["elasticsearch"]["analyzer"] == "english"
    assert cmp["verdict_counts"]["improved"] == 1 and cmp["verdict_counts"]["regressed"] == 1
    md = render_comparison(cmp)
    assert "# Retrieval strategy comparison — semantic → keyword" in md and "cosine similarity vs BM25" in md
    assert "| strategy | semantic | keyword |" in md and "elasticsearch (after)" in md


def test_hybrid_depth_blocks_are_strategy_keys_and_render_in_the_sweep_table() -> None:
    from app.retrieval_eval import hybrid_depth, is_strategy_key, render_strategy_sweep, strategy_keys

    assert is_strategy_key("hybrid_d20") and hybrid_depth("hybrid_d20") == 20 and hybrid_depth("keyword") is None
    assert not is_strategy_key("hybrid_20") and not is_strategy_key("rerank_d10") and not is_strategy_key("rerank_kw_d10")
    run = two_strategy_run()
    run["hybrid_d10"] = {**run["keyword"], "limitations": ["rrf"], "fusion": {
        "method": "rrf", "rrf_k": 60, "candidate_depth": 10, "allow_degraded": False, "model_fingerprint_filter": True,
        "mean_candidates": {"semantic": 10.0, "keyword": 7.5, "fused": 14.0, "both": 3.5}, "min_candidates": {"semantic": 10, "keyword": 2, "fused": 11},
        "mean_server_ms": {"semantic": 30.0, "keyword": 20.0}}}
    run["run"]["strategies"] = ["semantic", "keyword", "hybrid_d10"]

    assert strategy_keys(run) == ["semantic", "keyword", "hybrid_d10"]
    hybrid = strategy_results(run, "hybrid_d10")
    assert hybrid["run"]["strategy"] == "hybrid_d10" and hybrid["fusion"]["candidate_depth"] == 10 and "hybrid_d10" not in hybrid and "keyword" not in hybrid
    assert "hybrid_d10" not in strategy_results(run, "semantic")
    report = render_markdown(hybrid)
    assert "Fusion: Reciprocal Rank Fusion, k = 60, candidate depth 10 per strategy" in report and "fused RRF scores are sums" in report
    assert "Elasticsearch `9.6.0`" in report  # the index provenance applies to every strategy that ranks through it
    cmp = compare_results(strategy_results(run, "semantic"), hybrid)
    assert cmp["after"]["fusion"] == {"rrf_k": 60, "candidate_depth": 10} and cmp["before"]["fusion"] is None
    assert "| fusion | — | RRF k=60, depth 10 |" in render_comparison(cmp)

    sweep = render_strategy_sweep(run, focus_ids=["q1"])
    assert "| strategy | config | mean candidates (sem / kw / pool) | pool recall |" in sweep
    assert "| hybrid_d10 | RRF k=60, depth 10 | 10.0 / 7.5 / 14.0 | — |" in sweep and "| semantic | — | — | — |" in sweep
    assert "| q1* |" in sweep and "## First relevant rank per in-corpus query" in sweep
    assert "## Candidate pool per in-corpus query" not in sweep  # no rerank block in this run


def test_rerank_blocks_carry_pool_recall_independent_of_top_k_and_render() -> None:
    from app.retrieval_eval import pool_summary, render_strategy_sweep, rerank_key, rerank_spec, strategy_keys

    assert rerank_spec("rerank_sem_d10") == ("semantic", 10) and rerank_spec("rerank_hyb_d50") == ("hybrid", 50) and rerank_spec("hybrid_d10") is None
    assert rerank_key("semantic", 10) == "rerank_sem_d10" and rerank_key("hybrid", 20) == "rerank_hyb_d20"

    # The pool, ranked by first-stage pool rank: the labelled section sits at pool rank 7, far below any top-5 slice.
    labels = [Label("doc_a", "Fees"), Label("doc_a", "Refunds")]
    pool_hits = [Hit(rank=i, score=0.9 - i / 100, document="doc_b", headings=("Other",), chunk_index=i) for i in range(1, 7)]
    pool_hits.append(Hit(rank=7, score=0.5, document="doc_a", headings=("Fees",), chunk_index=1))
    summary = pool_summary(QueryEvaluation.build("q1", "direct", labels, pool_hits))
    assert summary["pool_size"] == 7 and summary["section_recall"] == 0.5 and summary["first_relevant_pool_rank"] == 7
    assert summary["relevant_chunks_in_pool"] == 1
    assert summary["sections_in_pool"] == [{"document": "doc_a", "section": "Fees", "pool_rank": 7}, {"document": "doc_a", "section": "Refunds", "pool_rank": None}]
    assert pool_summary(QueryEvaluation.build("q2", "direct", labels, []))["section_recall"] == 0.0

    run = two_strategy_run()
    model = {"name": "cross-encoder/x", "revision": "a" * 40, "fingerprint": "b" * 64, "output": "raw_logit", "max_tokens": 512}
    for key, pool, kw in (("rerank_sem_d10", "semantic", None), ("rerank_hyb_d10", "hybrid", 7.5)):
        block = {**run["keyword"], "limitations": ["ce"], "rerank": {
            "method": "cross_encoder", "model": model, "candidates": pool, "candidate_depth": 10, "rrf_k": 60 if kw else None, "allow_degraded": False, "top_k": 50,
            "mean_candidates": {"semantic": 10.0, "keyword": kw, "both": 3.0}, "mean_pool_size": 10.0 if kw is None else 14.0, "min_pool_size": 10, "max_pool_size": 16,
            "in_corpus_queries": 2, "mean_pool_section_recall": 0.75, "queries_with_full_pool_recall": 1, "queries_with_relevant_in_pool": 2,
            "pairs_scored_total": 28, "truncated_pairs_total": 1, "batch_size": 16,
            "mean_inference_ms": 900.0, "p95_inference_ms": 1200.0, "max_inference_ms": 1200.0, "mean_queue_wait_ms": 0.2, "max_queue_wait_ms": 0.5,
            "mean_server_ms": {"semantic": 30.0, "keyword": kw and 20.0}}}
        block["queries"] = [dict(q) for q in block["queries"]]
        for q in block["queries"]:
            q["pool_summary"] = {"pool_size": 10, "section_recall": 1.0, "first_relevant_pool_rank": 3, "relevant_chunks_in_pool": 1, "sections_in_pool": []}
        run[key] = block
    run["run"]["strategies"] = ["semantic", "keyword", "rerank_sem_d10", "rerank_hyb_d10"]

    assert strategy_keys(run) == ["semantic", "keyword", "rerank_sem_d10", "rerank_hyb_d10"]
    sem = strategy_results(run, "rerank_sem_d10")
    assert sem["rerank"]["candidates"] == "semantic" and "rerank_hyb_d10" not in sem
    report = render_markdown(sem)
    assert "Reranking: cross-encoder `cross-encoder/x`" in report and "raw logits, never a probability" in report
    assert "mean section recall of the pool before reranking 0.750" in report and "Pairs scored 28, truncated pairs 1" in report
    assert "cross-encoder's raw logits" in report and "| 0.50 |" not in report
    assert "Elasticsearch `9.6.0`" not in report  # a semantic pool never touches the index
    assert "Elasticsearch `9.6.0`" in render_markdown(strategy_results(run, "rerank_hyb_d10"))
    cmp = compare_results(strategy_results(run, "semantic"), sem)
    assert cmp["after"]["rerank"]["candidates"] == "semantic" and cmp["before"]["rerank"] is None
    assert "| rerank | — | `cross-encoder/x` (raw_logit) over the semantic pool, depth 10; pool recall 0.750, mean inference 900.0 ms |" in render_comparison(cmp)

    sweep = render_strategy_sweep(run, focus_ids=["q1"])
    assert "| rerank_sem_d10 | cross-encoder over the semantic pool, depth 10 | 10.0 / — / 10.0 | 0.750 |" in sweep
    assert "| rerank_hyb_d10 | cross-encoder over the hybrid pool, depth 10 | 10.0 / 7.5 / 14.0 | 0.750 |" in sweep
    assert "## Candidate pool per in-corpus query (rerank blocks)" in sweep and "| query | type | rerank_sem_d10 | rerank_hyb_d10 |" in sweep
    assert "| 10 · 1.00 · 3 → " in sweep


def test_keyword_report_renders_without_a_threshold_grid_and_with_the_index_provenance() -> None:
    run = two_strategy_run()
    md = render_markdown(strategy_results(run, "keyword"))

    assert "# Retrieval evaluation — before — keyword strategy" in md
    assert "Not computed for this strategy: BM25 scores are unbounded" in md and "| 0.50 |" not in md
    assert "Elasticsearch `9.6.0` (Lucene `10.5.2`), index `credence_chunks`, analyzer `english`" in md
    assert "49 indexed ids = 49 PostgreSQL ids" in md
    assert "## Limitations" in md and "- bm25" in md
    assert "compatible_documents asserted" not in md  # that line describes the semantic isolation check
