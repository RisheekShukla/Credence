"""Bank-statement extraction accuracy against the synthetic ground truth. Pure.

Three questions, reported separately and never merged:

* extraction correctness: does the set of parsed `ok` transactions (date,
  debit, credit, balance) equal what the statement PRINTS (an inconsistent
  statement prints a wrong balance on purpose, and that printed value is the
  transcription truth)? Precision / recall over transactions, plus
  description and date accuracy on the matched ones.
* coverage and reconciliation: do completeness, unparsed/ambiguous counts,
  running failures / not-checked steps and the global result equal the
  outcome the spec plants (`expect`)? A planted fault that the pipeline
  reports as the spec expects is a success; a clean statement reported as
  inconsistent is a failure.
* classification (only when the run asked for it): category accuracy over
  classified transactions against the spec's category per row, with
  uncertain / unclassified counted apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from statistics import mean, median
from typing import Any

from app.findoc.normalize import normalize_text


def _key(date: str | None, debit: str | None, credit: str | None, balance: str | None) -> tuple:
    return (date, debit and f"{Decimal(debit):.2f}", credit and f"{Decimal(credit):.2f}", balance and f"{Decimal(balance):.2f}")


def expected_keys(spec: dict, rows: Sequence[Any]) -> dict[tuple, Any]:
    """Transactions the parser is expected to produce: every row the statement
    prints with a date (a row whose date was dropped is a lost row by design;
    a corrupted cell makes the row ambiguous, so it is not expected either)."""
    dates_null = bool(spec["expect"].get("dates_null"))
    ambiguous = set(spec["expect"].get("ambiguous_indexes", []))
    out = {}
    for row in rows:
        if row.date_dropped or row.index in ambiguous:
            continue
        key = _key(None if dates_null else row.date.isoformat(), row.debit and str(row.debit), row.credit and str(row.credit), str(row.printed_balance))
        out[key] = row
    return out


def _description_ok(spec: dict, got: dict, row: Any) -> bool:
    """The whole printed narration; or, when the spec says the row's extra line
    is left unparsed without the fallback (`fallback_can_complete`) and the
    transaction was not completed by the fallback, the first line alone."""
    actual = normalize_text(got["description"])
    if actual == normalize_text(row.description):
        return True
    return bool(spec["expect"].get("fallback_can_complete")) and not got.get("extended_by_fallback") and actual == normalize_text(row.lines[0])


def evaluate_statement(spec: dict, rows: Sequence[Any], response: dict | None, *, variant: str, http_status: int = 200, error_code: str | None = None) -> dict[str, Any]:
    base = {"id": spec["id"], "variant": variant, "kind": "statement", "http_status": http_status, "error_code": error_code}
    if response is None or http_status != 200:
        return {**base, "status": None, "status_ok": False, "transactions": None, "coverage": None, "reconciliation": None, "classification": None, "complete": False}
    expect = spec["expect"]
    exp = expected_keys(spec, rows)
    ok_txns = [t for t in response["transactions"] if t["status"] == "ok"]
    got = {_key(t["date"], t["debit"], t["credit"], t["balance"]): t for t in ok_txns}
    matched = set(exp) & set(got)
    desc_ok = sum(1 for k in matched if _description_ok(spec, got[k], exp[k]))
    date_ok = sum(1 for k in matched if got[k]["date"] == (None if expect.get("dates_null") else exp[k].date.isoformat()))
    transactions = {
        "expected": len(exp), "extracted_ok": len(got), "matched": len(matched),
        "precision": (len(matched) / len(got)) if got else (1.0 if not exp else 0.0), "recall": (len(matched) / len(exp)) if exp else 1.0,
        "description_accuracy": (desc_ok / len(matched)) if matched else None, "date_accuracy": (date_ok / len(matched)) if matched else None,
        "missed": [f"{k[0]} {k[1] or ''} {k[2] or ''} bal {k[3]}" for k in sorted(set(exp) - set(got), key=str)][:10],
        "spurious": [f"{k[0]} {k[1] or ''} {k[2] or ''} bal {k[3]}" for k in sorted(set(got) - set(exp), key=str)][:10],
        "fallback_accepted": sum(1 for t in ok_txns if t["source"] == "fallback"),
        "fallback_extended": sum(1 for t in ok_txns if t.get("extended_by_fallback")),
    }
    cov = response["coverage"] or {}
    ambiguous_idx = sorted(t["index"] for t in response["transactions"] if t["status"] != "ok")
    coverage = {
        "completeness": cov.get("completeness"), "expected_completeness": expect["coverage"], "completeness_ok": cov.get("completeness") == expect["coverage"],
        "unparsed_rows": len(cov.get("unparsed_rows", [])), "expected_unparsed_rows": expect.get("unparsed_rows", 0),
        "suspected_skipped_rows": cov.get("suspected_skipped_rows"), "expected_suspected_skipped_rows": expect.get("suspected_skipped_rows", 0),
        "ambiguous": cov.get("transactions_ambiguous"), "expected_ambiguous": expect.get("ambiguous", 0), "ambiguous_indexes": ambiguous_idx,
        "pages": response["document"]["pages"], "expected_pages": expect.get("pages"),
        "inherited_pages": [p["page_number"] for p in response["pages"] if p["column_map"] == "inherited"], "expected_inherited_pages": expect.get("inherited_pages"),
        "date_format": response["date_format"], "expected_date_format": expect["date_format"],
    }
    coverage["agrees"] = (coverage["completeness_ok"] and coverage["unparsed_rows"] == coverage["expected_unparsed_rows"]
                          and coverage["suspected_skipped_rows"] == coverage["expected_suspected_skipped_rows"] and coverage["ambiguous"] == coverage["expected_ambiguous"]
                          and (expect.get("ambiguous_indexes") is None or ambiguous_idx == expect["ambiguous_indexes"])
                          and (expect.get("pages") is None or coverage["pages"] == expect["pages"])
                          and (expect.get("inherited_pages") is None or coverage["inherited_pages"] == expect["inherited_pages"])
                          and coverage["date_format"] == expect["date_format"])
    rec = response["reconciliation"] or {}
    running = rec.get("running", {})
    failed_idx = sorted(s["transaction"] for s in running.get("failed", []))
    reconciliation = {
        "running_failures": len(running.get("failed", [])), "expected_running_failures": expect["running_failures"],
        "running_failed_indexes": failed_idx, "expected_running_failed_indexes": expect.get("running_failed_indexes"),
        "running_not_checked": len(running.get("not_checked", [])), "expected_running_not_checked": expect.get("running_not_checked", 0),
        "running_passed": running.get("passed"), "page_transition_failures": len(rec.get("page_transitions", {}).get("failed", [])),
        "global": rec.get("global_check", {}).get("result"), "expected_global": expect["global"], "consistent": rec.get("consistent"),
    }
    reconciliation["agrees"] = (reconciliation["running_failures"] == expect["running_failures"]
                                and (expect.get("running_failed_indexes") is None or failed_idx == expect["running_failed_indexes"])
                                and reconciliation["running_not_checked"] == reconciliation["expected_running_not_checked"]
                                and reconciliation["page_transition_failures"] == 0 and reconciliation["global"] == expect["global"])
    classification = None
    cls = response.get("classification") or {}
    if cls.get("requested"):
        by_index = {t["index"]: t for t in response["transactions"]}
        correct = total = 0
        for k in matched:
            t = by_index[got[k]["index"]]
            if t["category_status"] == "classified":
                total += 1
                correct += int(t["category"] == exp[k].category)
        classification = {"eligible": cls["eligible"], "classified": cls["classified"], "uncertain": cls["uncertain"], "unclassified": cls["unclassified"],
                          "budget_exhausted": cls["budget_exhausted"], "accuracy_over_classified": (correct / total) if total else None, "graded": total}
    status_ok = response["status"] in ("extracted", "extracted_with_issues", "partial")
    complete = (status_ok and transactions["precision"] == 1.0 and transactions["recall"] == 1.0 and transactions["description_accuracy"] in (None, 1.0)
                and coverage["agrees"] and reconciliation["agrees"] and not response["unfinished"])
    return {**base, "status": response["status"], "status_ok": status_ok, "unfinished": response["unfinished"], "transactions": transactions, "coverage": coverage,
            "reconciliation": reconciliation, "classification": classification, "complete": complete,
            "document": {k: response["document"].get(k) for k in ("pages", "pages_native", "pages_ocr", "ocr_ms_total")},
            "provider_calls": len(response.get("provider_calls", [])), "timings_ms": response["timings_ms"]}


def evaluate_other(spec: dict, response: dict | None, *, variant: str, http_status: int = 200, error_code: str | None = None) -> dict[str, Any]:
    ok = bool(response) and http_status == 200 and response["status"] == "not_a_bank_statement"
    return {"id": spec["id"], "variant": variant, "kind": "other", "http_status": http_status, "error_code": error_code, "status": response["status"] if response else None,
            "status_ok": ok, "complete": ok, "transactions": None, "coverage": None, "reconciliation": None, "classification": None,
            "timings_ms": response["timings_ms"] if response else None, "provider_calls": len(response.get("provider_calls", [])) if response else 0}


def aggregate(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    stm = [r for r in results if r["kind"] == "statement" and r["http_status"] == 200]
    others = [r for r in results if r["kind"] == "other"]
    graded = [r for r in stm if r["classification"] and r["classification"]["graded"]]
    totals = [r["timings_ms"]["total"] for r in results if r.get("timings_ms")]
    ocr = [r["document"]["ocr_ms_total"] for r in stm if r["document"]["pages_ocr"]]
    return {
        "cases": len(results), "statements": len(stm), "others": len(others), "requests_failed": sum(1 for r in results if r["http_status"] != 200),
        "cases_passed": sum(1 for r in results if r["complete"]),
        "complete_rate": (sum(1 for r in results if r["complete"]) / len(results)) if results else None,
        "transactions": {"expected": sum(r["transactions"]["expected"] for r in stm), "matched": sum(r["transactions"]["matched"] for r in stm),
                         "extracted_ok": sum(r["transactions"]["extracted_ok"] for r in stm),
                         "spurious": sum(r["transactions"]["extracted_ok"] - r["transactions"]["matched"] for r in stm),
                         "missed": sum(r["transactions"]["expected"] - r["transactions"]["matched"] for r in stm),
                         "precision_mean": mean(r["transactions"]["precision"] for r in stm) if stm else None,
                         "recall_mean": mean(r["transactions"]["recall"] for r in stm) if stm else None,
                         "description_accuracy_mean": mean(r["transactions"]["description_accuracy"] for r in stm if r["transactions"]["description_accuracy"] is not None) if stm else None,
                         "date_accuracy_mean": mean(r["transactions"]["date_accuracy"] for r in stm if r["transactions"]["date_accuracy"] is not None) if stm else None,
                         "fallback_accepted": sum(r["transactions"]["fallback_accepted"] for r in stm),
                         "fallback_extended": sum(r["transactions"].get("fallback_extended", 0) for r in stm)},
        "coverage_agrees": sum(1 for r in stm if r["coverage"]["agrees"]),
        "reconciliation_agrees": sum(1 for r in stm if r["reconciliation"]["agrees"]),
        "other_rejected": sum(1 for r in others if r["status_ok"]),
        "classification": {"graded": sum(r["classification"]["graded"] for r in graded),
                           "accuracy_over_classified": mean(r["classification"]["accuracy_over_classified"] for r in graded) if graded else None,
                           "uncertain": sum(r["classification"]["uncertain"] for r in stm if r["classification"]),
                           "unclassified": sum(r["classification"]["unclassified"] for r in stm if r["classification"]),
                           "budget_exhausted": sum(1 for r in stm if r["classification"] and r["classification"]["budget_exhausted"])} if any(r["classification"] for r in stm) else None,
        "provider_calls": sum(r.get("provider_calls", 0) for r in results),
        "total_ms": {"median": median(totals), "max": max(totals)} if totals else None,
        "ocr_ms_median": median(ocr) if ocr else None,
    }


def aggregate_by_variant(results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {v: aggregate([r for r in results if r["variant"] == v]) for v in sorted({r["variant"] for r in results})}


LIMITATIONS = (
    "Synthetic statements rendered by one script (one bank layout family, two column layouts, clean 200 DPI scans); real statements vary far more in layout, fonts, noise and skew.",
    "Transactions are matched on (date, debit, credit, printed balance); a correct row with a wrongly read description still counts as matched and is reported through description accuracy.",
    "The truth for a planted fault is the outcome the spec expects (an unparsed row, an ambiguous transaction, a running failure); agreement means the pipeline reported the fault, not that it recovered the value.",
    "Coverage `complete` is agreement about the rows inside the detected tables; nothing here can prove that a statement lists every transaction of the account.",
    "Classification accuracy is measured over classified transactions only, against categories assigned by the fixture author; uncertain and unclassified are counted apart.",
    "One run on one machine; latencies include OCR and, with fallback or classification, the provider's network time.",
)


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _f(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def render_report(label: str, provenance: dict[str, Any], results: Sequence[dict[str, Any]], summary: dict[str, Any], by_variant: dict[str, dict[str, Any]]) -> str:
    cols = ["all", *by_variant]
    aggs = [summary, *by_variant.values()]
    out = [f"# Bank statement extraction: {label}", "", " · ".join(f"{k} `{v}`" for k, v in provenance.items()), "", "## Deterministic metrics", "",
           "| metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]

    def row(name: str, f) -> None:
        out.append(f"| {name} | " + " | ".join(f(a) for a in aggs) + " |")

    row("cases (statements + others)", lambda a: f"{a['cases']} ({a['statements']} + {a['others']})")
    row("requests failed", lambda a: str(a["requests_failed"]))
    row("cases passed (every expectation met: transactions, coverage, reconciliation, no unfinished stage)", lambda a: f"{_pct(a['complete_rate'])} ({a['cases_passed']} / {a['cases']})")
    row("transactions expected / extracted ok / matched / spurious", lambda a: f"{a['transactions']['expected']} / {a['transactions']['extracted_ok']} / {a['transactions']['matched']} / {a['transactions']['spurious']}")
    row("transaction precision / recall (mean over statements)", lambda a: f"{_f(a['transactions']['precision_mean'])} / {_f(a['transactions']['recall_mean'])}")
    row("description accuracy (matched, mean)", lambda a: _pct(a["transactions"]["description_accuracy_mean"]))
    row("date accuracy (matched, mean)", lambda a: _pct(a["transactions"]["date_accuracy_mean"]))
    row("fallback: new transactions accepted / parsed transactions extended", lambda a: f"{a['transactions']['fallback_accepted']} / {a['transactions']['fallback_extended']}")
    row("coverage agrees with the planted outcome", lambda a: f"{a['coverage_agrees']} / {a['statements']}")
    row("reconciliation agrees with the planted outcome", lambda a: f"{a['reconciliation_agrees']} / {a['statements']}")
    row("other documents rejected", lambda a: f"{a['other_rejected']} / {a['others']}")
    row("classification accuracy over classified (graded)", lambda a: f"{_pct(a['classification']['accuracy_over_classified'])} ({a['classification']['graded']})" if a["classification"] else "not requested")
    row("provider calls", lambda a: str(a["provider_calls"]))
    row("total ms median / max", lambda a: f"{a['total_ms']['median']:.0f} / {a['total_ms']['max']:.0f}" if a["total_ms"] else "—")
    row("OCR ms per document (median)", lambda a: _f(a["ocr_ms_median"], 0))
    out += ["", "Terminology. *Case passed* is about the evaluation: the response met every expectation of its spec. *Coverage completeness* is the API's own "
            "statement about the rows inside the detected tables (`complete`/`partial`) and is compared with the completeness the spec expects (a planted fault is EXPECTED to make it partial). "
            "*Matched* transactions equal a printed row on (date, debit, credit, printed balance); *spurious* = extracted ok but not printed as such (precision); *missed* = printed but not extracted (recall). "
            "A planted fault that OCR happens to repair (an unreadable glyph read as a digit) shows up as a spurious transaction plus a coverage/reconciliation disagreement on the scanned variant: "
            "the pipeline is right about the scan it was given, the scan no longer carries the fault.",
            "", "## Per case", "", "| case | variant | API status | passed | txns matched / expected (spurious) | P / R | desc | coverage (API vs expected) | reconciliation | unfinished |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["http_status"] != 200:
            out.append(f"| {r['id']} | {r['variant']} | HTTP {r['http_status']} {r['error_code']} | ✗ | — | — | — | — | — | — |")
            continue
        if r["kind"] == "other":
            out.append(f"| {r['id']} | {r['variant']} | {r['status']} | {'✓' if r['status_ok'] else '✗'} | — | — | — | — | — | — |")
            continue
        tx, cv, rc = r["transactions"], r["coverage"], r["reconciliation"]
        spurious = tx["extracted_ok"] - tx["matched"]
        cov = f"{cv['completeness']} vs {cv['expected_completeness']}; unparsed {cv['unparsed_rows']}, ambiguous {cv['ambiguous']} {'✓' if cv['agrees'] else '✗'}"
        rec = f"running fail {rc['running_failures']} nc {rc['running_not_checked']}, global {rc['global']} vs {rc['expected_global']} {'✓' if rc['agrees'] else '✗'}"
        out.append(f"| {r['id']} | {r['variant']} | {r['status']} | {'✓' if r['complete'] else '✗'} | {tx['matched']} / {tx['expected']} ({spurious}) | {tx['precision']:.2f} / {tx['recall']:.2f} | "
                   f"{_pct(tx['description_accuracy'])} | {cov} | {rec} | {'; '.join(u['detail'] for u in r['unfinished']) or '—'} |")
        if spurious:
            out.append(f"| | | | | spurious: {'; '.join(tx['spurious'])} | | | | | |")
    out += ["", "## Limitations", ""] + [f"- {l}" for l in LIMITATIONS] + [""]
    return "\n".join(out)
