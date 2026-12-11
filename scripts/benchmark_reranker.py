"""Measure the cross-encoder reranker on this machine. Nothing here is estimated.

    python scripts/benchmark_reranker.py                 # cold load, memory, latency per pool size
    python scripts/benchmark_reranker.py --batch 8,16,32 # compare mini-batch sizes

Writes benchmarks/reranker_threads-<n>.json and .md.

* Cold load is timed in a fresh child process: imports, file fingerprinting,
  model construction + verification (one probe forward pass included) and the
  first real inference are reported separately, with RSS at each point.
* Latency is measured in this process through RerankerModel.score (the same
  path the endpoint uses: pair tokenization, passage-only truncation, parity
  checks, bounded mini-batches, output validation), after warm-up runs; median
  and p95 are over the timed runs only. Pool sizes mirror the candidate depths
  of the retrieval benchmark (10 / 20 / 50) plus the 100-pair cap of the
  hybrid pool at depth 50.
* Passages are real English text at ~400 model tokens (the chunker's target),
  so the numbers describe the corpus's typical pair, not a best case.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import psutil  # noqa: E402

MB = 1024 * 1024
QUERY = "Can I pay off part of my loan early without a penalty?"
SENTENCES = (
    "Borrowers may prepay part of the outstanding principal at any time after the sixth instalment.",
    "No prepayment penalty applies to floating-rate personal loans; fixed-rate loans attract a charge of two percent.",
    "The lender may charge a processing fee of up to two percent of the sanctioned amount, subject to a minimum.",
    "A utility bill not older than three months or a rental agreement is accepted as proof of current address.",
    "Applicants must submit the last three salary slips and six months of bank statements for income verification.",
    "Section 4.2(b) applies notwithstanding any conflicting provision in clause 7 of the general conditions.",
)
PASSAGE_TOKENS = 400
POOL_SIZES = (1, 10, 20, 50, 100)
RUNS = {1: 20, 10: 8, 20: 6, 50: 4, 100: 3}
WARMUP = 2


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / MB


def peak_mb() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / MB  # peak_wset exists on Windows


def passage_with_tokens(count_fn, target: int, variant: int) -> str:
    words = " ".join(SENTENCES[variant % len(SENTENCES):] + SENTENCES * 30).split()
    lo, hi = 1, len(words)
    while lo < hi:  # largest prefix that fits
        mid = (lo + hi + 1) // 2
        if count_fn(" ".join(words[:mid])) <= target:
            lo = mid
        else:
            hi = mid - 1
    text = " ".join(words[:lo])
    while count_fn(text) < target:
        text += " the"
    return text


def timed(fn, runs: int) -> list[float]:
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return times


def summary(times: list[float]) -> dict:
    return {
        "runs": len(times),
        "median_ms": round(statistics.median(times), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
    }


COLD_LOAD_CHILD = """
import json, time, psutil
proc = psutil.Process()
def rss(): return round(proc.memory_info().rss / 1048576, 1)
out = {"rss_start_mb": rss()}
t = time.perf_counter()
import torch, transformers
out["import_s"] = round(time.perf_counter() - t, 2); out["rss_after_import_mb"] = rss()
from app import config
from app.embedding import file_manifest, resolve_model_dir
from app.reranker import RerankerModel
t = time.perf_counter()
resolved = resolve_model_dir(repo_id=config.RERANKER_MODEL_NAME, revision=config.RERANKER_MODEL_REVISION, files=config.RERANKER_MODEL_FILES, path_env=config.RERANKER_MODEL_PATH_ENV)
out["resolve_s"] = round(time.perf_counter() - t, 2)
t = time.perf_counter(); file_manifest(resolved.path, config.RERANKER_MODEL_FILES); out["fingerprint_s"] = round(time.perf_counter() - t, 2)
t = time.perf_counter()
model = RerankerModel.from_dir(resolved.path, resolved.source)
out["from_dir_s"] = round(time.perf_counter() - t, 2)
out["rss_after_load_mb"] = rss()
t = time.perf_counter(); r = model.score("warm up", ["a short passage"]); out["first_inference_ms"] = round((time.perf_counter() - t) * 1000, 1)
out["first_score"] = float(r.scores[0])
info = proc.memory_info(); out["peak_mb"] = round(getattr(info, "peak_wset", info.rss) / 1048576, 1)
out["torch_threads"] = torch.get_num_threads()
print(json.dumps(out))
"""


def run_child(code: str, env: dict | None = None) -> dict:
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        cwd=ROOT, capture_output=True, text=True, env={**os.environ, **(env or {})},
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    return json.loads(result.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default=None, help="comma-separated mini-batch sizes to compare (default: the configured RERANKER_BATCH_SIZE only)")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks")
    args = parser.parse_args()

    from app import config

    batch_sizes = [int(b) for b in args.batch.split(",")] if args.batch else [config.RERANKER_BATCH_SIZE]
    report: dict = {
        "machine": {
            "cpu": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": psutil.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 1),
            "ram_available_gb_at_start": round(psutil.virtual_memory().available / 1024**3, 1),
            "os": platform.platform(),
        },
        "method": {"warmup_runs": WARMUP, "timed_runs_by_pool": RUNS, "passage_tokens": PASSAGE_TOKENS, "batch_sizes": batch_sizes,
                   "path": "RerankerModel.score (tokenize + parity checks + mini-batched forward + validation)"},
    }

    print("timing cold load in a fresh process...", flush=True)
    report["cold_load"] = run_child(COLD_LOAD_CHILD)

    from app.reranker import RerankerModel

    rss_before = rss_mb()
    start = time.perf_counter()
    model = RerankerModel.load()
    report["second_process_import_and_load_s"] = round(time.perf_counter() - start, 2)
    report["rss_model_delta_mb"] = round(rss_mb() - rss_before, 1)

    import torch

    report["torch_threads"] = torch.get_num_threads()
    ident = model.identity
    report["identity"] = {
        "name": ident.name, "revision": ident.revision, "revision_verified": ident.revision_verified, "fingerprint": ident.fingerprint,
        "output": ident.output, "max_tokens": ident.max_tokens, "special_tokens_per_pair": ident.special_tokens_per_pair,
        "query_budget": model.query_budget, "library_versions": dict(ident.library_versions),
    }

    passages = [passage_with_tokens(model.tokenizer.count_content, PASSAGE_TOKENS, v) for v in range(max(POOL_SIZES))]
    query_tokens = model.count_query_tokens(QUERY)
    rows = []
    for batch in batch_sizes:
        model.batch_size = batch
        for n in POOL_SIZES:
            pool = passages[:n]
            print(f"timing pool {n} x batch {batch}...", flush=True)
            probe = model.score(QUERY, pool)
            stats = summary(timed(lambda: model.score(QUERY, pool), RUNS[n]))
            rows.append({
                "pool_size": n, "batch_size": batch, "batches": probe.batches,
                "pair_tokens": sorted(set(probe.pair_tokens)), "truncated_pairs": probe.truncated_pairs,
                **stats,
                "ms_per_pair": round(stats["median_ms"] / n, 1),
                "pairs_per_s": round(n / (stats["median_ms"] / 1000), 1),
            })
    model.batch_size = config.RERANKER_BATCH_SIZE
    report["query_tokens"] = query_tokens
    report["pools"] = rows
    report["peak_mb_benchmark_process"] = round(peak_mb(), 1)
    report["ram_available_gb_at_end"] = round(psutil.virtual_memory().available / 1024**3, 1)

    args.out.mkdir(exist_ok=True)
    name = f"reranker_threads-{report['torch_threads']}"
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / f"{name}.md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))


def to_markdown(r: dict) -> str:
    c, i = r["cold_load"], r["identity"]
    lines = [
        f"# Reranker benchmark (torch threads = {r['torch_threads']})",
        "",
        f"Machine: {r['machine']['cpu']}, {r['machine']['physical_cores']} cores / "
        f"{r['machine']['logical_cpus']} threads, {r['machine']['ram_total_gb']} GB RAM "
        f"({r['machine']['ram_available_gb_at_start']} GB free at start). {r['machine']['os']}",
        "",
        f"Model: `{i['name']}` revision `{i['revision']}` (verified: {i['revision_verified']}), fingerprint `{i['fingerprint']}`, "
        f"output `{i['output']}`, {i['max_tokens']} tokens per pair ({i['special_tokens_per_pair']} special), query budget {i['query_budget']}. "
        "Libraries: " + ", ".join(f"{k} {v}" for k, v in i["library_versions"].items()) + ".",
        "",
        "## Load (cold process)",
        "",
        "| Step | Value |",
        "|---|---|",
        f"| Import torch + transformers | {c['import_s']} s |",
        f"| Resolve cached snapshot | {c['resolve_s']} s |",
        f"| Fingerprint model files (SHA-256) | {c['fingerprint_s']} s |",
        f"| Load + verify model (`from_dir`, incl. probe forward pass) | {c['from_dir_s']} s |",
        f"| First `score` after load (1 short pair) | {c['first_inference_ms']} ms |",
        f"| Import + load again in the benchmark process | {r['second_process_import_and_load_s']} s |",
        "",
        "## Memory",
        "",
        "| Point | RSS |",
        "|---|---|",
        f"| Python start (cold process) | {c['rss_start_mb']} MB |",
        f"| After imports | {c['rss_after_import_mb']} MB |",
        f"| After model load | {c['rss_after_load_mb']} MB |",
        f"| Peak (working set, cold process) | {c['peak_mb']} MB |",
        f"| Model delta in the benchmark process (torch already imported) | {r['rss_model_delta_mb']} MB |",
        f"| Peak of the full benchmark process | {r['peak_mb_benchmark_process']} MB |",
        "",
        f"## Latency per pool size ({r['method']['passage_tokens']}-token passages, query {r['query_tokens']} tokens)",
        "",
        "| Pool | Batch | Batches | Pair tokens | Truncated | Runs | Median ms | p95 ms | ms / pair | Pairs/s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in r["pools"]:
        lines.append(f"| {p['pool_size']} | {p['batch_size']} | {p['batches']} | {'/'.join(map(str, p['pair_tokens']))} | {p['truncated_pairs']} | {p['runs']} | "
                     f"{p['median_ms']} | {p['p95_ms']} | {p['ms_per_pair']} | {p['pairs_per_s']} |")
    lines += [
        "",
        f"Method: {r['method']['warmup_runs']} warm-up runs, then the timed runs above through `{r['method']['path']}`; "
        "median/p95 over the timed runs only. The embedding model is not loaded here, so the memory figures are the reranker's alone; "
        "in the service both models share one process and one inference gate (one forward pass at a time).",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
