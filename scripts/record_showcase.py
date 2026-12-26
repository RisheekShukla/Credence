"""Records real API responses for the hosted, static showcase build of the frontend.

The hosted copy has no backend, so every step it shows is a response this script saved from the
running service (port 8016), on the six synthetic demo cases:

    statements   POST /financial/bank-statement/extract   deterministic, no provider call
    matches      POST /financial/salary-credit-match      deterministic, no provider call
    assessments  POST /agent/assessments, then polled     UP TO 6 provider calls each (opt-in)

The salary slips are not recorded here: the match and the assessment use the slip response the
committed salary-slip benchmark already recorded (the same one the frontend shows).

    python scripts/record_showcase.py deterministic --label NAME
    python scripts/record_showcase.py assessments --label NAME --max-calls 20 [--ids c02,c03]
    python scripts/record_showcase.py adopt --label NAME --case c01 --assessment UUID

`adopt` saves an assessment that already exists on the server (no provider call). Output:
benchmarks/showcase/<label>/{manifest.json, statements/, matches/, assessments/}.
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
CASES = ROOT / "data/synthetic/salary_verification/cases.json"
SLIP_RUNS = ROOT / "benchmarks/salary_slips"
OUT = ROOT / "benchmarks/showcase"
# The question the frontend sends by default (frontend/src/demo/session.ts: DEFAULT_QUESTION).
QUESTION = "Does the declared salary reach this account, and what does the lending policy require for salaried income?"
DEFAULT_WINDOW = (5, 15)
CALLS_PER_ASSESSMENT = 6  # AGENT_MAX_TURNS: the most one first report can cost
OPEN = {"queued", "running", "resuming"}


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def statement_pdf(statement_id: str) -> Path:
    folder = "salary_verification" if statement_id.startswith("v") else "bank_statements"
    return ROOT / "data/synthetic" / folder / "pdf" / f"{statement_id}_native.pdf"


def recorded_slip(slip_id: str) -> tuple[dict, str]:
    """The first HTTP-200 response for this slip in the committed benchmark runs, main run first:
    the same choice frontend/scripts/prepare.mjs makes."""
    runs = sorted((p for p in SLIP_RUNS.iterdir() if (p / "results.json").exists()), key=lambda p: (len(p.name), p.name))
    loaded = [(p / "results.json", json.loads((p / "results.json").read_text(encoding="utf-8"))) for p in runs]
    for variant in ("native", "scanned"):
        for file, data in loaded:
            r = (data.get("responses") or {}).get(f"{slip_id}_{variant}")
            if r and r.get("http_status") == 200 and r.get("body"):
                return r["body"], f"{rel(file)}#{slip_id}_{variant}"
    raise SystemExit(f"no recorded salary-slip response for {slip_id}")


def load_manifest(folder: Path, base_url: str) -> dict:
    file = folder / "manifest.json"
    if file.exists():
        return json.loads(file.read_text(encoding="utf-8"))
    return {"label": folder.name, "base_url": base_url, "cases_source": rel(CASES), "question": QUESTION,
            "provider_calls": 0, "runs": [], "cases": {}}


def save(folder: Path, name: str, data: object) -> str:
    file = folder / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return name


def stamp(manifest: dict, step: str, **extra: object) -> None:
    manifest["runs"].append({
        "step": step, "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")), **extra,
    })


def cases(ids: str | None) -> list[dict]:
    all_cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    if not ids:
        return all_cases
    wanted = ids.split(",")
    unknown = set(wanted) - {c["id"] for c in all_cases}
    if unknown:
        raise SystemExit(f"unknown case ids: {sorted(unknown)}")
    return [c for c in all_cases if c["id"] in wanted]


def window(case: dict) -> tuple[int, int]:
    return case.get("days_before", DEFAULT_WINDOW[0]), case.get("days_after", DEFAULT_WINDOW[1])


def need_ok(r: httpx.Response, what: str) -> dict:
    if r.status_code not in (200, 202):
        raise SystemExit(f"{what}: HTTP {r.status_code} {r.text[:300]}")
    return r.json()


def deterministic(args: argparse.Namespace) -> None:
    folder = OUT / args.label
    manifest = load_manifest(folder, args.base_url)
    with httpx.Client(base_url=args.base_url, timeout=120) as http:
        statements: dict[str, dict] = {}
        for case in cases(args.ids):
            sid = case["statement"]
            if sid not in statements:
                pdf = statement_pdf(sid)
                body = need_ok(http.post("/financial/bank-statement/extract", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}), f"statement {sid}")
                if body.get("provider_calls"):
                    raise SystemExit(f"statement {sid}: the service reported provider calls, expected none")
                statements[sid] = body
                save(folder, f"statements/{sid}.json", body)
            slip, slip_source = recorded_slip(case["slip"])
            before, after = window(case)
            match = need_ok(http.post("/financial/salary-credit-match", json={
                "salary_slip": slip, "bank_statement": statements[sid], "days_before": before, "days_after": after}), f"match {case['id']}")
            entry = manifest["cases"].setdefault(case["id"], {})
            entry.update({
                "slip": case["slip"], "slip_source": slip_source, "statement": sid, "statement_pdf": rel(statement_pdf(sid)),
                "statement_file": f"statements/{sid}.json", "match_file": save(folder, f"matches/{case['id']}.json", match),
                "days_before": before, "days_after": after, "outcome": match["outcome"], "expected_outcome": case["expect"]["outcome"],
            })
            print(f"{case['id']}: statement {sid} ({len(statements[sid]['transactions'])} transactions), match {match['outcome']} (fixture expects {case['expect']['outcome']})")
    stamp(manifest, "deterministic", cases=[c["id"] for c in cases(args.ids)], provider_calls=0)
    save(folder, "manifest.json", manifest)


def record_assessment(manifest: dict, folder: Path, case_id: str, body: dict, how: str) -> int:
    report = body.get("report") or {}
    calls = int((report.get("limits") or {}).get("turns_used") or 0)
    manifest["cases"].setdefault(case_id, {}).update({
        "assessment_file": save(folder, f"assessments/{case_id}.json", body), "assessment_id": body["assessment_id"],
        "assessment_status": body["status"], "assessment_model": report.get("model"), "assessment_turns": calls, "assessment_origin": how,
    })
    return calls


def assessments(args: argparse.Namespace) -> None:
    folder = OUT / args.label
    manifest = load_manifest(folder, args.base_url)
    remaining = args.max_calls
    used_now = 0
    done: list[str] = []
    skipped: list[str] = []
    with httpx.Client(base_url=args.base_url, timeout=60) as http:
        for case in cases(args.ids):
            cid = case["id"]
            entry = manifest["cases"].get(cid) or {}
            if "statement_file" not in entry:
                raise SystemExit(f"{cid}: run `deterministic` first")
            if entry.get("assessment_file") and not args.again:
                print(f"{cid}: already recorded, skipped")
                continue
            if remaining < CALLS_PER_ASSESSMENT:  # never start a run the cap cannot cover in the worst case
                skipped.append(cid)
                print(f"{cid}: not started, {remaining} calls left under the cap (one run may need {CALLS_PER_ASSESSMENT})")
                continue
            slip, _ = recorded_slip(case["slip"])
            statement = json.loads((folder / entry["statement_file"]).read_text(encoding="utf-8"))
            before, after = window(case)
            started = need_ok(http.post("/agent/assessments", json={
                "question": QUESTION, "salary_slip": slip, "bank_statement": statement,
                "days_before": before, "days_after": after, "synthetic_data": True}), f"assessment {cid}")
            aid = started["assessment_id"]
            deadline = time.monotonic() + 300
            body = need_ok(http.get(f"/agent/assessments/{aid}"), f"assessment {cid}")
            while body["status"] in OPEN and time.monotonic() < deadline:
                time.sleep(2)
                body = need_ok(http.get(f"/agent/assessments/{aid}"), f"assessment {cid}")
            report = body.get("report")
            if body["status"] in OPEN or not report:
                # Unknown cost: charge the worst case so the cap stays a hard limit.
                remaining -= CALLS_PER_ASSESSMENT
                used_now += CALLS_PER_ASSESSMENT
                skipped.append(cid)
                print(f"{cid}: no report (status {body['status']}, error {body.get('error_code')}); charged {CALLS_PER_ASSESSMENT} calls, nothing saved")
                continue
            calls = record_assessment(manifest, folder, cid, body, "recorded by scripts/record_showcase.py")
            remaining -= calls
            used_now += calls
            done.append(cid)
            v = report.get("verification") or {}
            print(f"{cid}: {body['status']}, report {report['status']} ({report['stopped_reason']}), {calls} provider calls, "
                  f"{len(report['findings'])} findings kept, {len(report['dropped_findings'])} dropped, requirements {v.get('requirements_kept')}")
            if args.pause:
                time.sleep(args.pause)
    manifest["provider_calls"] += used_now
    stamp(manifest, "assessments", recorded=done, not_recorded=skipped, provider_calls=used_now, max_calls=args.max_calls)
    save(folder, "manifest.json", manifest)
    print(f"provider calls this run: {used_now} of {args.max_calls}; recorded {done}; not recorded {skipped}")


def adopt(args: argparse.Namespace) -> None:
    folder = OUT / args.label
    manifest = load_manifest(folder, args.base_url)
    with httpx.Client(base_url=args.base_url, timeout=60) as http:
        body = need_ok(http.get(f"/agent/assessments/{args.assessment}"), "assessment")
    if not body.get("report"):
        raise SystemExit("that assessment has no report")
    calls = record_assessment(manifest, folder, args.case, body, "existing saved assessment, adopted (no provider call at recording time)")
    stamp(manifest, "adopt", case=args.case, assessment_id=args.assessment, provider_calls=0, turns_in_report=calls)
    save(folder, "manifest.json", manifest)
    print(f"{args.case}: adopted {args.assessment} ({body['status']}, report v{body['report_version']}, {calls} turns when it was made)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("deterministic", "assessments", "adopt"):
        p = sub.add_parser(name)
        p.add_argument("--label", required=True)
        p.add_argument("--base-url", default="http://127.0.0.1:8016")
        if name != "adopt":
            p.add_argument("--ids")
    a = sub.choices["assessments"]
    a.add_argument("--max-calls", type=int, required=True, help="hard cap on provider calls (each run reserves 6)")
    a.add_argument("--pause", type=float, default=0.0)
    a.add_argument("--again", action="store_true", help="record again cases that already have an assessment")
    d = sub.choices["adopt"]
    d.add_argument("--case", required=True)
    d.add_argument("--assessment", required=True)
    args = parser.parse_args()
    {"deterministic": deterministic, "assessments": assessments, "adopt": adopt}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
