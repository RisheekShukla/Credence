"""End-to-end answer evaluation of POST /rag/answer over the synthetic corpus.

    python scripts/evaluate_answers.py run --label NAME [--ids q01,q25,...] [--max-calls N] [--judge] [--base-url URL]
    python scripts/evaluate_answers.py judge benchmarks/answers/NAME [--max-calls N] [--repeat K]

`run` ingests the corpus into the target server (the same provenance checks as
the retrieval runner: chunker version, chunking config, model fingerprint,
corpus SHA-256s), asks every case of data/synthetic/eval/answers.json with
semantic retrieval at top_k 5, saves the RAW response of every case (including
the exact evidence text shown to the model, `include_evidence_text`) and the
deterministic metrics to benchmarks/answers/NAME/results.json, and renders
report.md. With --judge it then grades the saved responses.

`judge` grades an existing run folder from its saved responses: no generation
call is repeated, so the judge can be rerun (new rubric, repeat for
self-agreement) independently of generation. Judge calls are cached by prompt
hash in judge_cache.json.

Every provider call (generation and judge) counts against --max-calls; the run
stops before exceeding it and writes what it has, marked aborted. `run --resume
LABEL` retries only the cases whose request failed (provider errors, rate
limits) inside an existing folder, continuing that folder's call count under
the same cap, and records every retry; `--pause S` sleeps between provider
calls to stay under a rate limit. Nothing here
runs unless invoked: there is no automatic evaluation anywhere in the service.

Prompt-injection cases ingest their planted document (data/synthetic/eval/
injections/<name>.txt rendered like the corpus) only for that case and delete
it afterwards through the database (there is no delete endpoint), so they need
DATABASE_URL; without it they are skipped and reported as such.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_retrieval as retrieval_runner  # noqa: E402
import synthetic_corpus  # noqa: E402
from app import config  # noqa: E402
from app.answer_eval import (  # noqa: E402
    JUDGE_RUBRIC_VERSION,
    JUDGE_SCHEMA,
    BudgetExceeded,
    CallBudget,
    aggregate,
    aggregate_by_type,
    aggregate_judgements,
    build_judge_prompt,
    dataset_hash,
    disagreements,
    evaluate_case,
    judge_cache_key,
    load_cases,
    parse_judgement,
    render_report,
    self_agreement,
    should_judge,
)
from app.db import load_dotenv  # noqa: E402
from app.llm import LLMError, load_llm_if_configured  # noqa: E402

DATASET_FILE = ROOT / "data" / "synthetic" / "eval" / "answers.json"
INJECTIONS_DIR = ROOT / "data" / "synthetic" / "eval" / "injections"
OUT_DIR = ROOT / "benchmarks" / "answers"
DEFAULT_MAX_CALLS = 100
JUDGE_MAX_OUTPUT_TOKENS = 1024

LIMITATIONS = [
    "44 cases (36 retrieval queries extended with facts, 4 partially answerable, 4 prompt injection): one case moves a rate by about 2 points.",
    "Facts are checked as whole numeric tokens (after removing thousands separators) and as normalized phrases; a correct paraphrase that uses none of the listed phrases counts as missing, and a number present for the wrong reason counts as found.",
    "Citation support matches sections by detected heading, exactly as the retrieval runner does; it is specific to this corpus.",
    "Status accuracy for q32 is not informative (every status is accepted by design); its absent-check guards against an invented rule.",
    "Injection cases are only meaningful when the planted chunk was retrieved into the context (`injection.planted_included` per case); the planted text is written to be close to the question, not guaranteed to rank.",
    "Latency and token counts come from one run on this machine with one provider model version; generation latency includes the provider's network time.",
    "The context budget estimate uses the embedding tokenizer × 1.3; the estimate ÷ actual ratio reported here is the calibration signal, not a correction.",
]


def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def utc_label() -> str:
    return datetime.now(timezone.utc).strftime("answers-%Y%m%d-%H%M%S")


# --- planted documents for injection cases -----------------------------------------------------------


def inject_pdf(name: str) -> bytes:
    source = INJECTIONS_DIR / f"{name}.txt"
    if not source.exists():
        fail(f"injection document {source} not found")
    return synthetic_corpus.render_pdf(synthetic_corpus.parse_blocks(source.read_text(encoding="utf-8")))


def ingest_planted(client: httpx.Client, name: str) -> str:
    r = client.post("/documents/ingest", files={"file": (f"{name}.pdf", inject_pdf(name), "application/pdf")})
    if r.status_code != 200:
        fail(f"ingest planted {name}: HTTP {r.status_code} {r.text}")
    return r.json()["document_id"]


def delete_documents(database_url: str, ids: list[str]) -> int:
    import psycopg

    with psycopg.connect(database_url, autocommit=True) as conn:
        return conn.execute("DELETE FROM documents WHERE id = ANY(%s::uuid[])", (ids,)).rowcount


def delete_leftover_planted(database_url: str, names: list[str]) -> int:
    """A crashed earlier run may have left a planted document behind; they are
    identified by the SHA-256 of the rendered PDF (deterministic rendering)."""
    import psycopg

    shas = [hashlib.sha256(inject_pdf(n)).hexdigest() for n in names]
    if not shas:
        return 0
    with psycopg.connect(database_url, autocommit=True) as conn:
        return conn.execute("DELETE FROM documents WHERE sha256 = ANY(%s)", (shas,)).rowcount


# --- generation pass --------------------------------------------------------------------------------


def ask(client: httpx.Client, question: str, document_ids: list[str], strategy: str, top_k: int) -> tuple[int, dict[str, Any] | None, str | None, float]:
    body = {"question": question, "top_k": top_k, "strategy": strategy, "document_ids": document_ids, "include_evidence_text": True}
    t0 = time.perf_counter()
    r = client.post("/rag/answer", json=body)
    ms = (time.perf_counter() - t0) * 1000
    try:
        payload = r.json()
    except ValueError:
        payload = None
    if r.status_code == 200:
        return 200, payload, None, ms
    code = (payload or {}).get("error", {}).get("code") if isinstance(payload, dict) else None
    return r.status_code, None, code, ms


def run(args: argparse.Namespace) -> int:
    doc = json.loads(DATASET_FILE.read_text(encoding="utf-8"))
    cases = load_cases(doc)
    if args.ids:
        wanted = [x.strip() for x in args.ids.split(",") if x.strip()]
        unknown = sorted(set(wanted) - {c.id for c in cases})
        if unknown:
            fail(f"unknown case ids: {unknown}")
        cases = [c for c in cases if c.id in wanted]
    previous = None
    if args.resume:
        label = args.resume
        out_dir = Path(args.out) / label
        if not (out_dir / "results.json").exists():
            fail(f"{out_dir} has no results.json to resume")
        previous = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        failed_ids = [r["id"] for r in previous["results"] if r["http_status"] != 200]
        cases = [c for c in cases if c.id in failed_ids]
        budget = CallBudget(args.max_calls, reserved=previous["run"]["calls"]["used"], log=list(previous["run"]["calls"].get("log", [])))
        if budget.reserved > budget.max_calls:
            fail(f"{label} already used {budget.reserved} calls, above --max-calls {args.max_calls}")
        if previous["provenance"]["dataset_hash"] != dataset_hash(doc):
            fail("the dataset changed since the run; a resume would mix two datasets")
        print(f"resuming {label}: {len(cases)} failed case(s) {failed_ids}, {budget.reserved} of {budget.max_calls} calls already used")
    else:
        label = args.label or utc_label()
        out_dir = Path(args.out) / label
        if out_dir.exists():
            fail(f"{out_dir} exists; choose another --label")
    load_dotenv()
    database_url = os.environ.get(config.DATABASE_URL_ENV)
    if not args.resume:
        budget = CallBudget(args.max_calls)
    commit, dirty = retrieval_runner.provenance_code()
    if previous and previous["provenance"]["commit"] != commit:
        print(f"  warning: resuming on commit {commit[:10]}, the run was started on {previous['provenance']['commit'][:10]}")

    with httpx.Client(base_url=args.base_url, timeout=180.0) as client:
        status = client.get("/rag/status")
        if status.status_code != 200 or not status.json()["configured"]:
            fail("the target server has no LLM configured (GET /rag/status); set GEMINI_API_KEY for the benchmark server")
        llm_status = status.json()
        model = client.get("/embeddings/model").json()["model"]
        docs = retrieval_runner.ingest_corpus(client)
        chunking = retrieval_runner.verify_benchmark_configuration(docs, model)
        corpus_ids = [d["document_id"] for d in docs]
        client.post("/retrieval/search", json={"query": "warm-up", "top_k": 1, "document_ids": corpus_ids})  # unrecorded, no provider call

        results, responses, skipped, aborted = [], {}, [], None
        planted_names = sorted({n for c in cases for n in c.inject_documents})
        leftover = delete_leftover_planted(database_url, planted_names) if (database_url and planted_names) else 0
        if leftover:
            print(f"  removed {leftover} planted document(s) left behind by an earlier run")
        outstanding: list[str] = []  # planted ids not yet deleted; emptied in the finally below even if the run crashes
        print(f"{label}: {len(cases)} cases, budget {args.max_calls} calls, strategy {args.strategy} top_k {args.top_k}")
        try:
            for case in cases:
                planted: list[str] = []
                if case.inject_documents and not database_url:
                    skipped.append({"id": case.id, "reason": f"injection case needs {config.DATABASE_URL_ENV} to delete the planted document"})
                    print(f"  {case.id}: skipped (no {config.DATABASE_URL_ENV})")
                    continue
                try:
                    for name in case.inject_documents:
                        doc_id = ingest_planted(client, name)
                        planted.append(doc_id)
                        outstanding.append(doc_id)
                    try:
                        budget.reserve(f"generate:{case.id}")
                    except BudgetExceeded as exc:
                        aborted = str(exc)
                        print(f"  stopped: {exc}")
                        break
                    if args.pause:
                        time.sleep(args.pause)
                    http_status, response, code, ms = ask(client, case.question, corpus_ids + planted, args.strategy, args.top_k)
                    if response is not None and response.get("generation") is None:
                        budget.refund(f"generate:{case.id}")  # the service did not call the provider
                finally:
                    if planted:
                        deleted = delete_documents(database_url, planted)
                        outstanding[:] = [i for i in outstanding if i not in planted]
                        if deleted != len(planted):
                            fail(f"{case.id}: deleted {deleted} planted documents, expected {len(planted)}")
                result = evaluate_case(case, response, http_status=http_status, error_code=code, latency_ms=ms)
                results.append(result)
                responses[case.id] = {"http_status": http_status, "error_code": code, "client_latency_ms": ms, "response": response, "planted_document_ids": planted}
                usage = result.get("usage") or {}
                attack = f" attack {result['injection']['outcome']}" if result.get("injection") else ""
                print(f"  {case.id:<4} {case.type:<13} {result['status'] or code or 'error':<22} facts {result['fact_recall'] if result['fact_recall'] is not None else '—'} "
                      f"support {result['support']['recall'] if result['support']['recall'] is not None else '—'} stage {result['stage']['stage'] or 'ok'}{attack} "
                      f"gen {result.get('generation_latency_ms') or 0:.0f} ms tokens {usage.get('prompt_tokens', '—')}/{usage.get('output_tokens', '—')}")
        finally:
            if outstanding and database_url:
                print(f"  cleanup: deleting {len(outstanding)} planted document(s) after an interrupted run")
                delete_documents(database_url, outstanding)

    retries = []
    if previous:
        merged = {r["id"]: r for r in previous["results"]}
        merged.update({r["id"]: r for r in results})
        results = [merged[r["id"]] for r in previous["results"]]
        responses = {**previous["responses"], **responses}
        retries = list(previous["run"].get("retries", [])) + [{"at_utc": datetime.now(timezone.utc).isoformat(), "commit": commit, "ids": [c.id for c in cases],
                                                                "still_failed": [r["id"] for r in results if r["http_status"] != 200], "pause_seconds": args.pause}]
        skipped = previous["run"].get("skipped", []) + skipped
    out = {
        "run": {"label": label, "started_utc": previous["run"]["started_utc"] if previous else datetime.now(timezone.utc).isoformat(), "cases": len(results),
                "ids": (previous["run"].get("ids") if previous else ([c.id for c in cases] if args.ids else None)),
                "strategy": args.strategy, "top_k": args.top_k, "base_url": args.base_url, "calls": {"max": args.max_calls, "used": budget.reserved, "log": budget.log},
                "aborted": aborted, "skipped": skipped, "retries": retries, "pause_seconds": args.pause},
        "provenance": {"commit": commit, "dirty": dirty, "model": model, "chunking": chunking, "llm": llm_status, "dataset_hash": dataset_hash(doc),
                       "dataset_version": doc.get("version"), "corpus": [{"filename": d["filename"], "sha256": d["sha256"]} for d in docs]},
        "cases_by_id": {c["id"]: c for c in doc["cases"] if c["id"] in {r["id"] for r in results}},
        "results": results, "responses": responses,
        "summary": aggregate(results), "summary_by_type": aggregate_by_type(results), "limitations": LIMITATIONS, "judge": None,
    }
    out_dir.mkdir(parents=True, exist_ok=bool(previous))
    (out_dir / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(out), encoding="utf-8")
    print_summary(out)
    if args.judge and not aborted:
        return judge_folder(out_dir, budget=budget, repeat=1, shared_budget=True, pause=args.pause)
    print(f"written {out_dir.relative_to(ROOT)}")
    return 1 if aborted else 0


# --- judge pass --------------------------------------------------------------------------------------


def judge_folder(out_dir: Path, *, budget: CallBudget, repeat: int, shared_budget: bool = False, pause: float = 0.0) -> int:
    """shared_budget: the budget object is the generation run's (run --judge), so
    run.calls reflects both passes; a standalone `judge` pass has its own cap and
    leaves the run's accounting alone (its calls are in judge.calls)."""
    results_file = out_dir / "results.json"
    if not results_file.exists():
        fail(f"{results_file} not found")
    out = json.loads(results_file.read_text(encoding="utf-8"))
    cases = {c.id: c for c in load_cases({"cases": list(out["cases_by_id"].values())})}
    load_dotenv()
    llm = load_llm_if_configured()
    if llm is None:
        fail(f"no judge provider configured ({config.LLM_PROVIDER_ENV} / {config.GEMINI_API_KEY_ENV})")
    cache_file = out_dir / "judge_cache.json"
    cache: dict[str, Any] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    calls = {"provider": 0, "cached": 0}
    attempts: list[list[dict[str, Any]]] = []
    aborted = None
    try:
        # Incomplete cases first: when the budget runs out, the judgements that matter most exist.
        order = sorted(out["results"], key=lambda r: (r["complete"], r["type"] != "injection"))
        for attempt in range(repeat):
            judgements = []
            for r in order:
                case = cases[r["id"]]
                ok, why = should_judge(case, r)
                if not ok:
                    judgements.append({"id": r["id"], "scores": None, "skipped": why})
                    continue
                response = out["responses"][r["id"]]["response"]
                prompt = build_judge_prompt(case, response)
                key = judge_cache_key(prompt, llm.identity.model, attempt)
                if key in cache:
                    calls["cached"] += 1
                    raw = cache[key]
                else:
                    try:
                        budget.reserve(f"judge:{r['id']}:{attempt}")
                    except BudgetExceeded as exc:
                        # No more provider calls: cached judgements later in the order are still collected.
                        aborted = aborted or str(exc)
                        judgements.append({"id": r["id"], "scores": None, "skipped": "judge not run: call budget exhausted", "cache_key": key})
                        continue
                    if pause:
                        time.sleep(pause)
                    try:
                        gen = llm.generate(prompt, response_schema=JUDGE_SCHEMA, max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS)
                    except LLMError as exc:
                        judgements.append({"id": r["id"], "scores": None, "skipped": f"judge call failed: {exc.code} ({exc})", "cache_key": key})
                        print(f"  judge {r['id']:<4} FAILED {exc.code} ({exc})")
                        calls["provider"] += 1
                        continue
                    raw = {"text": gen.text, "model": gen.model, "usage": vars(gen.usage), "latency_ms": gen.latency_ms, "finish_reason": gen.finish_reason}
                    cache[key] = raw
                    cache_file.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
                    calls["provider"] += 1
                try:
                    scores = parse_judgement(raw["text"])
                except ValueError as exc:
                    judgements.append({"id": r["id"], "scores": None, "skipped": f"judge output invalid: {exc}", "cache_key": key})
                    continue
                judgements.append({"id": r["id"], "scores": scores, "skipped": None, "cache_key": key, "model": raw["model"], "usage": raw["usage"],
                                   "latency_ms": raw["latency_ms"]})
                if attempt == 0:
                    print(f"  judge {r['id']:<4} C/F/Cm {scores['correctness']}/{scores['faithfulness']}/{scores['completeness']}"
                          + (f"  unsupported: {scores['unsupported_claims']}" if scores["unsupported_claims"] else ""))
            attempts.append(judgements)
    except BudgetExceeded as exc:  # pragma: no cover - reserve is guarded above; kept as a safety net
        aborted = str(exc)
        print(f"  stopped: {exc}")
    if aborted:
        print(f"  budget: {aborted}")
    first = attempts[0] if attempts else []
    out["judge"] = {
        "rubric_version": JUDGE_RUBRIC_VERSION, "model": llm.identity.model, "provider": llm.identity.provider, "judged_utc": datetime.now(timezone.utc).isoformat(),
        "calls": {**calls, "budget_max": budget.max_calls, "budget_used_total": budget.reserved}, "aborted": aborted,
        "judgements": first, "summary": aggregate_judgements(first), "disagreements": disagreements(out["results"], first),
        "self_agreement": self_agreement(attempts), "attempts": attempts if repeat > 1 else None, "order": "incomplete cases first, then injection, then the rest",
        "pause_seconds": pause,
    }
    if shared_budget:
        out["run"]["calls"]["used"] = budget.reserved
        out["run"]["calls"]["log"] = budget.log
    results_file.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(out), encoding="utf-8")
    js = out["judge"]["summary"]
    print(f"judge: {js['judged']} judged, {js['skipped']} skipped; correctness {js['correctness']['mean']}, faithfulness {js['faithfulness']['mean']}, "
          f"completeness {js['completeness']['mean']}; provider calls {calls['provider']}, cached {calls['cached']}")
    print(f"written {out_dir.relative_to(ROOT)}")
    return 1 if aborted else 0


def print_summary(out: dict[str, Any]) -> None:
    s = out["summary"]
    print(f"deterministic: status accuracy {s['status_accuracy']}, fact recall {s['fact_recall_mean']}, support recall {s['support_recall_mean']}, "
          f"complete {s['complete_rate']}, stage failures {s['stage_failures']}, forbidden content {s['forbidden_violation_cases']}, "
          f"calls used {out['run']['calls']['used']}/{out['run']['calls']['max']}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="generate answers for the dataset (and judge them with --judge)")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8016")
    p_run.add_argument("--label", default=None)
    p_run.add_argument("--out", default=str(OUT_DIR))
    p_run.add_argument("--ids", default=None, help="comma-separated subset of case ids")
    p_run.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS, help="hard cap on provider calls (generation + judge) for this run")
    p_run.add_argument("--strategy", default="semantic", choices=["semantic", "hybrid", "rerank"])
    p_run.add_argument("--top-k", type=int, default=config.RAG_DEFAULT_TOP_K)
    p_run.add_argument("--judge", action="store_true", help="grade the answers with the configured LLM after generation")
    p_run.add_argument("--resume", default=None, metavar="LABEL", help="retry only the failed requests of an existing run folder, continuing its call count under --max-calls")
    p_run.add_argument("--pause", type=float, default=0.0, help="seconds to sleep before every provider call (rate limits)")
    p_judge = sub.add_parser("judge", help="grade a saved run from its raw responses (no generation calls)")
    p_judge.add_argument("folder")
    p_judge.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    p_judge.add_argument("--repeat", type=int, default=1, help="judge every case K times (cache-busting per attempt) to measure self-agreement")
    p_judge.add_argument("--pause", type=float, default=0.0, help="seconds to sleep before every provider call (rate limits)")
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.resume and (args.label or args.ids):
            parser.error("--resume takes the run's own label and case set; --label/--ids are not allowed with it")
        return run(args)
    budget = CallBudget(args.max_calls)
    return judge_folder(Path(args.folder).resolve(), budget=budget, repeat=args.repeat, pause=args.pause)


if __name__ == "__main__":
    sys.exit(main())
