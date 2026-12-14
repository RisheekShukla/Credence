"""Evaluate POST /financial/salary-slip/extract against the synthetic ground truth.

    python scripts/evaluate_salary_slips.py run --label NAME [--ids s01,s07] [--variants native,scanned] [--max-calls 30] [--pause 2]

Every document posted costs ONE provider call (the endpoint makes exactly one
generation call per document with text); the hard cap `--max-calls` refuses to
start a request it cannot afford. Responses are saved raw so the report can be
re-rendered offline (`render FOLDER`). The server (default port 8016) must have
the model configured and, for the scanned variant, OCR (OCR_TESSDATA_PATH).
Writes benchmarks/salary_slips/<label>/{results.json,report.md}.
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

from app.answer_eval import BudgetExceeded, CallBudget  # noqa: E402
from app.findoc import eval as fe  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from synthetic_salary_slips import PDF_DIR, build_all, load_specs, specs_hash  # noqa: E402

OUT_DIR = ROOT / "benchmarks" / "salary_slips"
DEFAULT_MAX_CALLS = 30


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def _provenance(client: httpx.Client) -> dict:
    status = client.get("/financial/status").json()
    return {"commit": _git("rev-parse", "--short=10", "HEAD"), "dirty": _git("status", "--porcelain") != "", "specs": specs_hash()[:12],
            "model": f"{status['llm_provider']}/{status['llm_model']}", "ocr": f"{status['ocr']['language']}@{status['ocr']['dpi']}dpi" if status["ocr"]["available"] else "unavailable"}


def run(args: argparse.Namespace) -> int:
    specs = load_specs()
    expected = build_all()
    for name, data in expected.items():
        if not (PDF_DIR / name).is_file() or (PDF_DIR / name).read_bytes() != data:
            print(f"fixture {name} is missing or differs from specs.json: run scripts/synthetic_salary_slips.py build", file=sys.stderr)
            return 1
    ids = set(args.ids.split(",")) if args.ids else None
    variants = args.variants.split(",")
    cases = [(spec, "slip") for spec in specs["slips"]] + [(spec, "other") for spec in specs.get("other_documents", [])]
    cases = [(s, k) for s, k in cases if ids is None or s["id"] in ids]
    budget = CallBudget(args.max_calls)
    results, responses = [], {}
    out_dir = OUT_DIR / args.label
    with httpx.Client(base_url=args.base_url, timeout=180.0) as client:
        status = client.get("/financial/status").json()
        if not status["llm_configured"]:
            print("server has no LLM configured", file=sys.stderr)
            return 1
        if "scanned" in variants and not status["ocr"]["available"]:
            print("server has no OCR configured; drop the scanned variant or set OCR_TESSDATA_PATH", file=sys.stderr)
            return 1
        provenance = _provenance(client)
        aborted = None
        for spec, kind in cases:
            for variant in variants:
                key = f"{spec['id']}_{variant}"
                try:
                    budget.reserve(f"extract:{key}")
                except BudgetExceeded as exc:
                    aborted = str(exc)
                    break
                if args.pause and (results):
                    time.sleep(args.pause)
                started = time.perf_counter()
                r = client.post("/financial/salary-slip/extract", files={"file": (f"{key}.pdf", expected[f"{key}.pdf"], "application/pdf")}, params={"include_text": "true"})
                latency = (time.perf_counter() - started) * 1000
                body = r.json()
                if r.status_code == 200 and body.get("generation") is None:
                    budget.refund(f"extract:{key}")  # no provider call was made (no text)
                responses[key] = {"http_status": r.status_code, "body": body, "client_latency_ms": latency}
                error = body.get("error", {}).get("code") if r.status_code != 200 else None
                fn = fe.evaluate_slip if kind == "slip" else fe.evaluate_other
                res = fn(spec, body if r.status_code == 200 else None, variant=variant, http_status=r.status_code, error_code=error)
                results.append(res)
                print(f"{key:14s} {r.status_code} {res.get('status')} {'complete' if res['complete'] else 'INCOMPLETE'} {latency:.0f} ms")
            if aborted:
                print(f"stopped: {aborted}")
                break
    summary, by_variant = fe.aggregate(results), fe.aggregate_by_variant(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {"run": {"label": args.label, "at_utc": datetime.now(timezone.utc).isoformat(), "base_url": args.base_url, "variants": variants, "ids": sorted(ids) if ids else None,
                   "calls": {"max": budget.max_calls, "used": budget.reserved, "log": budget.log}, "aborted": aborted, "pause_seconds": args.pause},
           "provenance": provenance, "results": results, "responses": responses, "summary": summary, "summary_by_variant": by_variant, "limitations": list(fe.LIMITATIONS)}
    (out_dir / "results.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(fe.render_report(args.label, provenance, results, summary, by_variant), encoding="utf-8")
    print(f"complete {summary['complete_rate'] and round(summary['complete_rate'] * 100, 1)}% of {summary['cases']}; provider calls {budget.reserved}/{budget.max_calls}; written {out_dir.relative_to(ROOT)}")
    return 0


def render(args: argparse.Namespace) -> int:
    folder = Path(args.folder).resolve()
    doc = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    (folder / "report.md").write_text(fe.render_report(doc["run"]["label"], doc["provenance"], doc["results"], doc["summary"], doc["summary_by_variant"]), encoding="utf-8")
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
    p.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    p.add_argument("--pause", type=float, default=0.0)
    p.set_defaults(func=run)
    r = sub.add_parser("render")
    r.add_argument("folder")
    r.set_defaults(func=render)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
