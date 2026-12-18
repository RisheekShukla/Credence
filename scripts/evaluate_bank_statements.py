"""Evaluate POST /financial/bank-statement/extract against the synthetic ground truth.

    python scripts/evaluate_bank_statements.py run --label NAME [--ids b01,b06] [--variants native,scanned] [--classify] [--fallback] [--max-calls 15] [--pause 2]
    python scripts/evaluate_bank_statements.py render benchmarks/bank_statements/NAME

Without --classify / --fallback the run is fully deterministic and makes ZERO
provider calls (the server needs no LLM; OCR only for the scanned variant).
With either flag every request is given `max_provider_calls` = what is left of
the hard `--max-calls` cap, and the calls the server reports are charged to
the cap afterwards, so the cap is never exceeded. Responses are saved raw
(without the reconstructed text) so the report can be re-rendered offline.
Writes benchmarks/bank_statements/<label>/{results.json,report.md}.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import BANKSTMT_MAX_PROVIDER_CALLS  # noqa: E402
from app.findoc import bank_eval as be  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from synthetic_bank_statements import PDF_DIR, build_all, expected, load_specs, specs_hash  # noqa: E402

OUT_DIR = ROOT / "benchmarks" / "bank_statements"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def _provenance(client: httpx.Client, llm_used: bool) -> dict:
    status = client.get("/financial/status").json()
    return {"commit": _git("rev-parse", "--short=10", "HEAD"), "dirty": _git("status", "--porcelain") != "", "specs": specs_hash()[:12],
            "model": f"{status['llm_provider']}/{status['llm_model']}" if llm_used and status["llm_configured"] else "none (deterministic run)",
            "ocr": f"{status['ocr']['language']}@{status['ocr']['dpi']}dpi" if status["ocr"]["available"] else "unavailable",
            "limits": json.dumps(status["bank_statement"], separators=(",", ":"))}


def run(args: argparse.Namespace) -> int:
    specs = load_specs()
    files = build_all()
    for name, data in files.items():
        if not (PDF_DIR / name).is_file() or (PDF_DIR / name).read_bytes() != data:
            print(f"fixture {name} is missing or differs from specs.json: run scripts/synthetic_bank_statements.py build", file=sys.stderr)
            return 1
    ids = set(args.ids.split(",")) if args.ids else None
    variants = args.variants.split(",")
    llm_used = args.classify or args.fallback
    cases = [(s, "statement") for s in specs["statements"]] + [(s, "other") for s in specs.get("other_documents", [])]
    cases = [(s, k) for s, k in cases if ids is None or s["id"] in ids]
    calls_used, calls_log = 0, []
    results, responses = [], {}
    out_dir = OUT_DIR / args.label
    with httpx.Client(base_url=args.base_url, timeout=300.0) as client:
        status = client.get("/financial/status").json()
        if llm_used and not status["llm_configured"]:
            print("server has no LLM configured but --classify/--fallback was requested", file=sys.stderr)
            return 1
        if "scanned" in variants and not status["ocr"]["available"]:
            print("server has no OCR configured; drop the scanned variant or set OCR_TESSDATA_PATH", file=sys.stderr)
            return 1
        provenance = _provenance(client, llm_used)
        aborted = None
        for spec, kind in cases:
            for variant in variants:
                key = f"{spec['id']}_{variant}"
                if f"{key}.pdf" not in files:
                    continue  # no scanned variant for long statements
                params: dict[str, str] = {}
                if llm_used:
                    remaining = args.max_calls - calls_used
                    if remaining <= 0:
                        aborted = f"call budget of {args.max_calls} exhausted before {key}"
                        break
                    params["max_provider_calls"] = str(min(remaining, BANKSTMT_MAX_PROVIDER_CALLS))
                    params["classify"] = str(args.classify).lower()
                    params["allow_fallback"] = str(args.fallback).lower()
                if args.pause and results:
                    time.sleep(args.pause)
                started = time.perf_counter()
                r = client.post("/financial/bank-statement/extract", files={"file": (f"{key}.pdf", files[f"{key}.pdf"], "application/pdf")}, params=params)
                latency = (time.perf_counter() - started) * 1000
                body = r.json()
                made = len(body.get("provider_calls", [])) if r.status_code == 200 else 0
                calls_used += made
                calls_log.append({"case": key, "calls": made})
                responses[key] = {"http_status": r.status_code, "body": body, "client_latency_ms": latency}
                error = body.get("error", {}).get("code") if r.status_code != 200 else None
                if kind == "statement":
                    res = be.evaluate_statement(spec, expected(spec), body if r.status_code == 200 else None, variant=variant, http_status=r.status_code, error_code=error)
                else:
                    res = be.evaluate_other(spec, body if r.status_code == 200 else None, variant=variant, http_status=r.status_code, error_code=error)
                results.append(res)
                print(f"{key:14s} {r.status_code} {res.get('status')} {'complete' if res['complete'] else 'INCOMPLETE'} calls {made} {latency:.0f} ms")
            if aborted:
                print(f"stopped: {aborted}")
                break
    summary, by_variant = be.aggregate(results), be.aggregate_by_variant(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {"run": {"label": args.label, "at_utc": datetime.now(timezone.utc).isoformat(), "base_url": args.base_url, "variants": variants, "ids": sorted(ids) if ids else None,
                   "classify": args.classify, "fallback": args.fallback, "calls": {"max": args.max_calls, "used": calls_used, "log": calls_log}, "aborted": aborted, "pause_seconds": args.pause},
           "provenance": provenance, "results": results, "responses": responses, "summary": summary, "summary_by_variant": by_variant, "limitations": list(be.LIMITATIONS)}
    (out_dir / "results.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(be.render_report(args.label, provenance, results, summary, by_variant), encoding="utf-8")
    print(f"complete {summary['complete_rate'] is not None and round(summary['complete_rate'] * 100, 1)}% of {summary['cases']}; provider calls {calls_used}/{args.max_calls}; written {out_dir.relative_to(ROOT)}")
    return 0


def render(args: argparse.Namespace) -> int:
    folder = Path(args.folder).resolve()
    doc = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    (folder / "report.md").write_text(be.render_report(doc["run"]["label"], doc["provenance"], doc["results"], doc["summary"], doc["summary_by_variant"]), encoding="utf-8")
    print(f"re-rendered {folder / 'report.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--label", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8016")
    p.add_argument("--ids", default=None)
    p.add_argument("--variants", default="native,scanned")
    p.add_argument("--classify", action="store_true")
    p.add_argument("--fallback", action="store_true")
    p.add_argument("--max-calls", type=int, default=BANKSTMT_MAX_PROVIDER_CALLS)
    p.add_argument("--pause", type=float, default=0.0)
    p.set_defaults(func=run)
    r = sub.add_parser("render")
    r.add_argument("folder")
    r.set_defaults(func=render)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
