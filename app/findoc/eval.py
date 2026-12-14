"""Salary-slip extraction accuracy against the synthetic ground truth. Pure.

Two different questions, reported separately and never merged:

* `verified` (from the API): is the value on the line the model cited? This
  is text verification: it catches invented or misplaced values but NOT a
  value the OCR itself misread, because the misread digits ARE on the line.
* `correct` (this module): does the normalized value equal the spec's truth?
  This is extraction accuracy, and only the ground truth can tell it.

Every amount therefore lands in one of: correct & verified (the good case),
correct & unverified (verification too strict: a format it does not accept),
wrong & verified (OCR misread or the model copied the wrong value from a real
line: the dangerous case, invisible to the API's own checks), wrong &
unverified (caught), missing. Line items are matched on (normalized label,
amount). Reconciliation is compared with the spec's `totals_consistent`.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from statistics import mean, median
from typing import Any

from app.findoc.normalize import normalize_text, parse_amount

FIELD_TRUTH = {
    "employer_name": lambda s: s["employer"],
    "employee_name": lambda s: s["employee"],
    "employee_id": lambda s: None if "employee_id" in s.get("omit", []) else s["employee_id"],
    "pay_period": lambda s: s["period"]["normalized"],
    "currency": lambda s: s["currency"]["code"],
    "gross_salary": lambda s: _printed(s, "gross"),
    "total_deductions": lambda s: _printed(s, "total_deductions"),
    "net_salary": lambda s: _printed(s, "net"),
}
AMOUNTS = ("gross_salary", "total_deductions", "net_salary")
AMOUNT_OUTCOMES = ("correct_verified", "correct_unverified", "wrong_verified", "wrong_unverified", "missing", "expected_missing_ok", "expected_missing_filled")


def _printed(spec: dict, key: str) -> str | None:
    """What the slip PRINTS is the truth for transcription (an inconsistent slip prints a wrong net on purpose)."""
    if key in spec.get("omit", []):
        return None
    override = spec.get("print", {}).get(key)
    return f"{Decimal(override if override is not None else spec[key]):.2f}"


def _same(expected: str | None, actual: str | None, amount: bool) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if amount:
        return parse_amount(expected) == parse_amount(actual)
    return normalize_text(expected) == normalize_text(actual)


def _amount_outcome(expected: str | None, field: dict | None) -> str:
    actual = field.get("normalized") if field else None
    verified = bool(field.get("verified")) if field else False
    if expected is None:
        return "expected_missing_ok" if actual is None and not (field and field.get("value")) else "expected_missing_filled"
    if actual is None:
        return "missing"
    correct = parse_amount(expected) == parse_amount(actual)
    return ("correct_" if correct else "wrong_") + ("verified" if verified else "unverified")


def evaluate_slip(spec: dict, response: dict | None, *, variant: str, http_status: int = 200, error_code: str | None = None) -> dict[str, Any]:
    base = {"id": spec["id"], "variant": variant, "http_status": http_status, "error_code": error_code, "kind": "slip"}
    if response is None or http_status != 200:
        return {**base, "status": None, "status_ok": False, "fields": {}, "amounts": {}, "line_items": None, "reconciliation": None, "complete": False}

    fields: dict[str, dict] = {}
    amounts: dict[str, str] = {}
    for name, truth in FIELD_TRUTH.items():
        expected = truth(spec)
        got = response["fields"].get(name)
        actual = got.get("normalized") if got else None
        is_amount = name in AMOUNTS
        fields[name] = {"expected": expected, "actual": actual, "value": got.get("value") if got else None, "correct": _same(expected, actual, is_amount),
                        "verified": got.get("verified") if got else None, "issue": got.get("issue") if got else None}
        if is_amount:
            amounts[name] = _amount_outcome(expected, got)

    items = _line_items(spec, response)
    recon = response.get("reconciliation") or {}
    expected_consistent = bool(spec.get("totals_consistent", True)) and "gross" not in spec.get("omit", [])
    recon_eval = {"expected_consistent": expected_consistent, "reconciled": recon.get("reconciled"),
                  "checks": {c["name"]: c["result"] for c in recon.get("checks", [])},
                  "agrees": (recon.get("reconciled") is expected_consistent) if recon else False}
    status_ok = response["status"] in ("extracted", "extracted_with_issues") and response.get("document_type") == "salary_slip"
    complete = status_ok and all(f["correct"] for f in fields.values()) and items["precision"] == 1.0 and items["recall"] == 1.0 and recon_eval["agrees"]
    gen = response.get("generation") or {}
    return {**base, "status": response["status"], "status_ok": status_ok, "fields": fields, "amounts": amounts, "line_items": items,
            "reconciliation": recon_eval, "issues": response.get("issues", []), "complete": complete,
            "document": {k: response["document"].get(k) for k in ("pages", "pages_native", "pages_ocr", "ocr_ms_total")},
            "usage": gen.get("usage"), "generation_latency_ms": gen.get("latency_ms"), "timings_ms": response.get("timings_ms")}


def _line_items(spec: dict, response: dict) -> dict[str, Any]:
    expected = {(kind, normalize_text(label), f"{Decimal(amount):.2f}") for kind, key in (("earning", "earnings"), ("deduction", "deductions")) for label, amount in spec[key]}
    extracted = {(i["kind"], normalize_text(i["label"]), i["normalized"]) for i in response["earnings"] + response["deductions"]}
    matched = expected & extracted
    unverified = sum(1 for i in response["earnings"] + response["deductions"] if not (i["label_verified"] and i["amount_verified"]))
    return {"expected": len(expected), "extracted": len(extracted), "matched": len(matched),
            "precision": (len(matched) / len(extracted)) if extracted else (1.0 if not expected else 0.0),
            "recall": (len(matched) / len(expected)) if expected else 1.0,
            "missed": sorted(f"{k}:{l}:{a}" for k, l, a in expected - extracted), "spurious": sorted(f"{k}:{l}:{a}" for k, l, a in extracted - expected),
            "unverified_items": unverified}


def evaluate_other(spec: dict, response: dict | None, *, variant: str, http_status: int = 200, error_code: str | None = None) -> dict[str, Any]:
    ok = bool(response) and http_status == 200 and response["status"] == "not_a_salary_slip"
    return {"id": spec["id"], "variant": variant, "kind": "other", "http_status": http_status, "error_code": error_code,
            "status": response["status"] if response else None, "status_ok": ok, "complete": ok, "fields": {}, "amounts": {}, "line_items": None, "reconciliation": None,
            "document_type_reason": response.get("document_type_reason") if response else None, "usage": (response or {}).get("generation", {}) and response["generation"].get("usage"),
            "generation_latency_ms": (response or {}).get("generation", {}) and response["generation"].get("latency_ms")}


def aggregate(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    slips = [r for r in results if r["kind"] == "slip" and r["http_status"] == 200]
    others = [r for r in results if r["kind"] == "other"]
    field_acc = {name: (sum(1 for r in slips if r["fields"][name]["correct"]) / len(slips)) if slips else None for name in FIELD_TRUTH}
    outcomes = {k: sum(1 for r in slips for v in r["amounts"].values() if v == k) for k in AMOUNT_OUTCOMES}
    lat = [r["generation_latency_ms"] for r in results if r.get("generation_latency_ms")]
    prompt = [r["usage"]["prompt_tokens"] for r in results if r.get("usage") and r["usage"].get("prompt_tokens")]
    ocr = [r["document"]["ocr_ms_total"] for r in slips if r.get("document") and r["document"]["pages_ocr"]]
    return {
        "cases": len(results), "slips": len(slips), "others": len(others),
        "requests_failed": sum(1 for r in results if r["http_status"] != 200),
        "status_accuracy": (sum(1 for r in results if r["status_ok"]) / len(results)) if results else None,
        "complete_rate": (sum(1 for r in results if r["complete"]) / len(results)) if results else None,
        "field_accuracy": field_acc,
        "amount_outcomes": outcomes,
        "line_items": {"precision_mean": mean(r["line_items"]["precision"] for r in slips) if slips else None,
                       "recall_mean": mean(r["line_items"]["recall"] for r in slips) if slips else None,
                       "all_matched": sum(1 for r in slips if r["line_items"]["precision"] == 1.0 and r["line_items"]["recall"] == 1.0),
                       "unverified_items": sum(r["line_items"]["unverified_items"] for r in slips)},
        "reconciliation_agrees": sum(1 for r in slips if r["reconciliation"]["agrees"]),
        "other_rejected": sum(1 for r in others if r["status_ok"]),
        "generation_ms": {"median": median(lat), "max": max(lat)} if lat else None,
        "prompt_tokens_mean": mean(prompt) if prompt else None,
        "ocr_ms_median": median(ocr) if ocr else None,
    }


def aggregate_by_variant(results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {v: aggregate([r for r in results if r["variant"] == v]) for v in sorted({r["variant"] for r in results})}


LIMITATIONS = (
    "Synthetic slips rendered by one script with two layouts and clean 200 DPI scans; real slips have more layouts, noise and skew.",
    "`verified` is text verification (the value is on the cited line); `correct` is agreement with the spec. A wrong & verified amount is an OCR misread or a copy from the wrong real line, and the API cannot see it.",
    "Line items are matched on normalized label and amount; a correct amount under a shortened label counts as missed.",
    "The truth for an inconsistent slip is what it PRINTS; the reconciliation check, not the extraction, is expected to flag it.",
    "One run on one machine with one provider model version; latencies include the provider's network time.",
)


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def _f(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def render_report(label: str, provenance: dict[str, Any], results: Sequence[dict[str, Any]], summary: dict[str, Any], by_variant: dict[str, dict[str, Any]]) -> str:
    cols = ["all", *by_variant]
    aggs = [summary, *by_variant.values()]
    out = [f"# Salary slip extraction: {label}", "",
           " · ".join(f"{k} `{v}`" for k, v in provenance.items()), "", "## Deterministic metrics", "",
           "| metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]

    def row(name: str, f) -> None:
        out.append(f"| {name} | " + " | ".join(f(a) for a in aggs) + " |")

    row("cases (slips + others)", lambda a: f"{a['cases']} ({a['slips']} + {a['others']})")
    row("requests failed", lambda a: str(a["requests_failed"]))
    row("status accuracy", lambda a: _pct(a["status_accuracy"]))
    row("complete (all fields, items, reconciliation)", lambda a: _pct(a["complete_rate"]))
    for name in FIELD_TRUTH:
        row(f"field accuracy: {name}", lambda a, n=name: _pct(a["field_accuracy"][n]))
    for k in AMOUNT_OUTCOMES:
        row(f"amounts {k.replace('_', ' ')}", lambda a, k=k: str(a["amount_outcomes"][k]))
    row("line items precision / recall (mean)", lambda a: f"{_f(a['line_items']['precision_mean'])} / {_f(a['line_items']['recall_mean'])}")
    row("line items all matched (slips)", lambda a: f"{a['line_items']['all_matched']} / {a['slips']}")
    row("line items unverified", lambda a: str(a["line_items"]["unverified_items"]))
    row("reconciliation agrees with truth (slips)", lambda a: f"{a['reconciliation_agrees']} / {a['slips']}")
    row("other documents rejected", lambda a: f"{a['other_rejected']} / {a['others']}")
    row("generation ms median / max", lambda a: f"{a['generation_ms']['median']:.0f} / {a['generation_ms']['max']:.0f}" if a["generation_ms"] else "—")
    row("prompt tokens (mean)", lambda a: _f(a["prompt_tokens_mean"], 0))
    row("OCR ms per document (median)", lambda a: _f(a["ocr_ms_median"], 0))
    out += ["", "Amount outcomes count the three totals of every slip: *verified* = on the cited line (text verification), *correct* = equals the spec (accuracy). "
            "`wrong verified` is the case the API cannot detect by itself.", "", "## Per case", "",
            "| case | variant | status | fields wrong | amounts | items P / R | reconciliation | issues |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["http_status"] != 200:
            out.append(f"| {r['id']} | {r['variant']} | HTTP {r['http_status']} {r['error_code']} | — | — | — | — | — |")
            continue
        if r["kind"] == "other":
            out.append(f"| {r['id']} | {r['variant']} | {r['status']} {'✓' if r['status_ok'] else '✗'} | — | — | — | — | {r.get('document_type_reason') or ''} |")
            continue
        wrong = [n for n, f in r["fields"].items() if not f["correct"]]
        amounts = ", ".join(f"{n.split('_')[0]}={v.replace('_', ' ')}" for n, v in r["amounts"].items())
        li = r["line_items"]
        rec = r["reconciliation"]
        rec_txt = f"{'reconciled' if rec['reconciled'] else 'not reconciled'} ({'agrees' if rec['agrees'] else 'DISAGREES'})"
        out.append(f"| {r['id']} | {r['variant']} | {r['status']}{'' if r['complete'] else ' ✗'} | {', '.join(wrong) or '—'} | {amounts} | "
                   f"{li['precision']:.2f} / {li['recall']:.2f} | {rec_txt} | {'; '.join(r['issues'])[:160] or '—'} |")
    out += ["", "## Limitations", ""] + [f"- {l}" for l in LIMITATIONS] + [""]
    return "\n".join(out)
