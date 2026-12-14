"""Extraction accuracy scoring (app/findoc/eval.py) against spec ground truth,
offline: correctness vs text verification kept apart, line-item matching,
reconciliation agreement, inconsistent and incomplete slips, aggregation and
the report. Also: the committed fixtures match the specs byte for byte."""

import sys
from pathlib import Path

from app.findoc import eval as fe

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from synthetic_salary_slips import PDF_DIR, build_all, fmt, load_specs  # noqa: E402

SPECS = load_specs()
S01 = next(s for s in SPECS["slips"] if s["id"] == "s01")
S07 = next(s for s in SPECS["slips"] if s["id"] == "s07")  # printed net is wrong on purpose
S08 = next(s for s in SPECS["slips"] if s["id"] == "s08")  # gross not printed


def field(value, normalized, verified=True, issue=None):
    return {"value": value, "normalized": normalized, "source": None, "verified": verified, "issue": issue, "missing": value is None}


def item(kind, label, amount, ok=True):
    return {"kind": kind, "label": label, "amount": amount, "normalized": amount, "source": None, "label_verified": ok, "amount_verified": ok, "issue": None}


def response_for(spec, **over):
    r = {"status": "extracted", "document_type": "salary_slip",
         "fields": {"employer_name": field(spec["employer"], spec["employer"]), "employee_name": field(spec["employee"], spec["employee"]),
                    "employee_id": field(spec.get("employee_id"), spec.get("employee_id")) if "employee_id" not in spec.get("omit", []) else field(None, None, None),
                    "pay_period": field(spec["period"]["printed"], spec["period"]["normalized"]), "currency": field(spec["currency"]["printed"], spec["currency"]["code"]),
                    "gross_salary": field(spec["gross"], spec["gross"]), "total_deductions": field(spec["total_deductions"], spec["total_deductions"]),
                    "net_salary": field(spec.get("print", {}).get("net", spec["net"]), spec.get("print", {}).get("net", spec["net"]))},
         "earnings": [item("earning", l, a) for l, a in spec["earnings"]], "deductions": [item("deduction", l, a) for l, a in spec["deductions"]],
         "reconciliation": {"reconciled": spec.get("totals_consistent", True), "checks": [], "note": ""}, "issues": [],
         "document": {"pages": 1, "pages_native": 1, "pages_ocr": 0, "ocr_ms_total": 0.0},
         "generation": {"usage": {"prompt_tokens": 900}, "latency_ms": 800.0}, "timings_ms": {}}
    r.update(over)
    return r


def test_correct_and_verified_slip_is_complete() -> None:
    r = fe.evaluate_slip(S01, response_for(S01), variant="native")
    assert r["complete"] and r["status_ok"] and all(f["correct"] for f in r["fields"].values())
    assert r["amounts"] == {"gross_salary": "correct_verified", "total_deductions": "correct_verified", "net_salary": "correct_verified"}
    assert r["line_items"] == {**r["line_items"], "expected": 6, "extracted": 6, "matched": 6, "precision": 1.0, "recall": 1.0, "missed": [], "spurious": []}
    assert r["reconciliation"]["agrees"] and r["reconciliation"]["expected_consistent"]


def test_verification_and_correctness_are_separate_signals() -> None:
    resp = response_for(S01)
    resp["fields"]["net_salary"] = field("72,300.00", "72300.00", verified=True)  # OCR misread, on the line: the API cannot see it
    resp["fields"]["gross_salary"] = field("85,000.00", "85000.00", verified=False, issue="not_on_line")  # right value, strict verifier
    resp["fields"]["total_deductions"] = field(None, None, None)
    r = fe.evaluate_slip(S01, resp, variant="scanned")
    assert r["amounts"] == {"gross_salary": "correct_unverified", "net_salary": "wrong_verified", "total_deductions": "missing"}
    assert not r["fields"]["net_salary"]["correct"] and r["fields"]["gross_salary"]["correct"] and not r["complete"]


def test_truth_is_what_the_slip_prints_and_missing_fields_must_stay_missing() -> None:
    inconsistent = fe.evaluate_slip(S07, response_for(S07, reconciliation={"reconciled": False, "checks": [{"name": "gross_minus_deductions_equals_net", "result": "fail"}], "note": ""}), variant="native")
    assert inconsistent["fields"]["net_salary"]["expected"] == "39940.00" and inconsistent["fields"]["net_salary"]["correct"]
    assert inconsistent["reconciliation"] == {**inconsistent["reconciliation"], "expected_consistent": False, "reconciled": False, "agrees": True} and inconsistent["complete"]
    corrected = response_for(S07, reconciliation={"reconciled": True, "checks": [], "note": ""})
    corrected["fields"]["net_salary"] = field("38,940.00", "38940.00")  # the model "fixed" the net: wrong transcription
    r = fe.evaluate_slip(S07, corrected, variant="native")
    assert not r["fields"]["net_salary"]["correct"] and r["amounts"]["net_salary"] == "wrong_verified" and not r["reconciliation"]["agrees"]

    no_gross = response_for(S08, reconciliation={"reconciled": False, "checks": [], "note": ""})
    no_gross["fields"]["gross_salary"] = field(None, None, None)
    r = fe.evaluate_slip(S08, no_gross, variant="native")
    assert r["amounts"]["gross_salary"] == "expected_missing_ok" and r["reconciliation"]["expected_consistent"] is False and r["complete"]
    derived = response_for(S08, reconciliation={"reconciled": True, "checks": [], "note": ""})
    derived["fields"]["gross_salary"] = field("28,350.00", "28350.00", verified=False, issue="no_source_line")
    r = fe.evaluate_slip(S08, derived, variant="native")
    assert r["amounts"]["gross_salary"] == "expected_missing_filled" and not r["complete"]


def test_line_items_other_documents_aggregation_and_report() -> None:
    resp = response_for(S01)
    resp["earnings"] = resp["earnings"][:2] + [item("earning", "Bonus", "1000.00")]  # one missed, one spurious
    r = fe.evaluate_slip(S01, resp, variant="native")
    li = r["line_items"]
    assert (li["matched"], li["precision"], li["recall"]) == (5, 5 / 6, 5 / 6) and li["missed"] == ["earning:special allowance:10000.00"] and li["spurious"] == ["earning:bonus:1000.00"]
    other_ok = fe.evaluate_other(SPECS["other_documents"][0], {"status": "not_a_salary_slip", "document_type_reason": "invoice", "generation": {"usage": {"prompt_tokens": 300}, "latency_ms": 500.0}}, variant="native")
    other_bad = fe.evaluate_other(SPECS["other_documents"][0], {"status": "extracted", "generation": None}, variant="scanned")
    failed = fe.evaluate_slip(S01, None, variant="scanned", http_status=503, error_code="ocr_unavailable")
    results = [fe.evaluate_slip(S01, response_for(S01), variant="native"), r, other_ok, other_bad, failed]
    agg = fe.aggregate(results)
    assert (agg["cases"], agg["slips"], agg["others"], agg["requests_failed"]) == (5, 2, 2, 1)
    assert agg["status_accuracy"] == 3 / 5 and agg["complete_rate"] == 2 / 5 and agg["other_rejected"] == 1
    assert agg["amount_outcomes"]["correct_verified"] == 6 and agg["line_items"]["all_matched"] == 1 and agg["field_accuracy"]["net_salary"] == 1.0
    by_variant = fe.aggregate_by_variant(results)
    assert set(by_variant) == {"native", "scanned"} and by_variant["scanned"]["requests_failed"] == 1
    md = fe.render_report("unit", {"commit": "abc"}, results, agg, by_variant)
    assert "| cases (slips + others) | 5 (2 + 2) | 3 (2 + 1) | 2 (0 + 1) |" in md and "| s01 | native | extracted ✗ |" in md
    assert "HTTP 503 ocr_unavailable" in md and "wrong verified" in md and "## Limitations" in md


def test_committed_fixtures_match_the_specs_byte_for_byte() -> None:
    for name, data in build_all().items():
        assert (PDF_DIR / name).read_bytes() == data, f"{name} differs: run scripts/synthetic_salary_slips.py build"
    assert fmt("123456.00", "indian") == "1,23,456.00" and fmt("123456.00", "western") == "123,456.00" and fmt("500.5", "indian") == "500.50"
    assert fmt("-1000", "western") == "-1,000.00"
