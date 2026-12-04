"""Measure the embedding model on this machine. Nothing here is estimated.

    python scripts/benchmark_embedding.py                    # load + latency
    python scripts/benchmark_embedding.py --measure-download # also time a fresh download
    python scripts/benchmark_embedding.py --threads 4        # torch intra-op threads

Writes benchmarks/embedding_<threads>.json and .md.

* Download is timed in a child process against a throwaway HF cache, so the
  real cache is untouched and the time is network + disk only.
* Cold load is timed in a fresh child process: imports, file fingerprinting,
  model construction and verification are reported separately.
* Latency is measured in this process after warm-up runs; median and p95 are
  over the timed runs only.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import psutil  # noqa: E402

MB = 1024 * 1024

SENTENCES = (
    "Refunds are allowed within thirty days of purchase when the original receipt is provided.",
    "Sale items, gift cards and personalised products are excluded from this policy.",
    "Customers must contact support before returning goods so that a return label can be issued.",
    "Damaged items reported within forty-eight hours are replaced at no additional cost.",
    "The warranty covers manufacturing defects but not wear and tear or accidental damage.",
    "Section 4.2(b) applies notwithstanding any conflicting provision in clause 7.",
)

SIZES = {"short": 16, "medium": 128, "near_limit": 500}
BATCHES = (1, 8, 32)
RUNS = {1: 30, 8: 15, 32: 8}
WARMUP = 3
QUERY = "How many days do I have to return an item for a refund?"


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / MB


def peak_mb() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / MB  # peak_wset exists on Windows


def text_with_tokens(model, target: int, variant: int) -> str:
    """Real English text whose full model input is exactly `target` tokens."""
    words = " ".join(SENTENCES[variant % len(SENTENCES):] + SENTENCES * 20).split()
    lo, hi = 1, len(words)
    while lo < hi:  # largest prefix that fits
        mid = (lo + hi + 1) // 2
        if model.count_document_tokens(" ".join(words[:mid])) <= target:
            lo = mid
        else:
            hi = mid - 1
    text = " ".join(words[:lo])
    while model.count_document_tokens(text) < target:  # pad with single-token words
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


# --- Child processes ------------------------------------------------------------------

DOWNLOAD_CHILD = """
import json, sys, time
from huggingface_hub import snapshot_download
from app import config
start = time.perf_counter()
snapshot_download(config.EMBEDDING_MODEL_NAME, revision=config.EMBEDDING_MODEL_REVISION,
                  allow_patterns=list(config.EMBEDDING_MODEL_FILES))
print(json.dumps({"download_s": round(time.perf_counter() - start, 2)}))
"""

COLD_LOAD_CHILD = """
import json, time, psutil
proc = psutil.Process()
def rss(): return round(proc.memory_info().rss / 1048576, 1)
out = {"rss_start_mb": rss()}
t = time.perf_counter()
import torch, sentence_transformers
out["import_s"] = round(time.perf_counter() - t, 2); out["rss_after_import_mb"] = rss()
from app.embedding import EmbeddingModel, file_manifest, resolve_model_dir
t = time.perf_counter(); resolved = resolve_model_dir(); out["resolve_s"] = round(time.perf_counter() - t, 2)
t = time.perf_counter(); file_manifest(resolved.path); out["fingerprint_s"] = round(time.perf_counter() - t, 2)
t = time.perf_counter()
model = EmbeddingModel.from_dir(resolved.path, resolved.source, torch_threads=THREADS)
out["from_dir_s"] = round(time.perf_counter() - t, 2)
out["rss_after_load_mb"] = rss()
t = time.perf_counter(); model.embed_query("warm up"); out["first_inference_ms"] = round((time.perf_counter() - t) * 1000, 1)
info = proc.memory_info(); out["peak_mb"] = round(getattr(info, "peak_wset", info.rss) / 1048576, 1)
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


def measure_download() -> dict:
    with tempfile.TemporaryDirectory(prefix="hf-bench-") as cache:
        return run_child(DOWNLOAD_CHILD, {"HF_HUB_CACHE": cache, "HF_HUB_DISABLE_PROGRESS_BARS": "1"})


# --- Main -------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--measure-download", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks")
    args = parser.parse_args()

    report: dict = {
        "machine": {
            "cpu": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cpus": psutil.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 1),
            "ram_available_gb_at_start": round(psutil.virtual_memory().available / 1024**3, 1),
            "os": platform.platform(),
        },
        "method": {"warmup_runs": WARMUP, "timed_runs_by_batch": RUNS},
    }
    if args.measure_download:
        print("timing download into a throwaway cache...", flush=True)
        report["download"] = measure_download()

    print("timing cold load in a fresh process...", flush=True)
    report["cold_load"] = run_child(COLD_LOAD_CHILD.replace("THREADS", repr(args.threads)))

    from app.embedding import EmbeddingModel

    rss_before = rss_mb()
    start = time.perf_counter()
    model = EmbeddingModel.load(torch_threads=args.threads)
    report["second_process_import_and_load_s"] = round(time.perf_counter() - start, 2)
    report["rss_model_delta_mb"] = round(rss_mb() - rss_before, 1)

    import torch

    report["torch_threads"] = torch.get_num_threads()
    report["identity"] = {
        "revision": model.identity.revision,
        "revision_verified": model.identity.revision_verified,
        "fingerprint": model.identity.fingerprint,
        "library_versions": dict(model.identity.library_versions),
    }

    print("timing single query...", flush=True)
    report["single_query"] = {
        "tokens": model.count_query_tokens(QUERY),
        **summary(timed(lambda: model.embed_query(QUERY), 50)),
    }

    rows = []
    for size, target in SIZES.items():
        texts = [text_with_tokens(model, target, v) for v in range(max(BATCHES))]
        for batch in BATCHES:
            print(f"timing {size} x batch {batch}...", flush=True)
            inputs = texts[:batch]
            counts = model.embed_documents(inputs).token_counts
            stats = summary(timed(lambda: model.embed_documents(inputs), RUNS[batch]))
            rows.append({
                "input": size,
                "tokens_per_text": sorted(set(counts)),
                "batch": batch,
                **stats,
                "texts_per_s": round(batch / (stats["median_ms"] / 1000), 1),
                "tokens_per_s": round(sum(counts) / (stats["median_ms"] / 1000)),
            })
    report["documents"] = rows
    report["peak_mb_benchmark_process"] = round(peak_mb(), 1)
    report["ram_available_gb_at_end"] = round(psutil.virtual_memory().available / 1024**3, 1)

    args.out.mkdir(exist_ok=True)
    name = f"embedding_threads-{report['torch_threads']}"
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / f"{name}.md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))


def to_markdown(r: dict) -> str:
    c = r["cold_load"]
    lines = [
        f"# Embedding benchmark (torch threads = {r['torch_threads']})",
        "",
        f"Machine: {r['machine']['cpu']}, {r['machine']['physical_cores']} cores / "
        f"{r['machine']['logical_cpus']} threads, {r['machine']['ram_total_gb']} GB RAM "
        f"({r['machine']['ram_available_gb_at_start']} GB free at start). {r['machine']['os']}",
        "",
        "## Load",
        "",
        "| Step | Value |",
        "|---|---|",
    ]
    if "download" in r:
        lines.append(f"| Download (fresh cache, required files only) | {r['download']['download_s']} s |")
    lines += [
        f"| Import torch + sentence-transformers (cold process) | {c['import_s']} s |",
        f"| Resolve cached snapshot | {c['resolve_s']} s |",
        f"| Fingerprint model files (SHA-256) | {c['fingerprint_s']} s |",
        f"| Load + verify model (`from_dir`, incl. fingerprint) | {c['from_dir_s']} s |",
        f"| First inference after load | {c['first_inference_ms']} ms |",
        f"| Import + load again in the benchmark process (2nd cold import) | {r['second_process_import_and_load_s']} s |",
        "",
        "## Memory (cold process)",
        "",
        "| Point | RSS |",
        "|---|---|",
        f"| Python start | {c['rss_start_mb']} MB |",
        f"| After imports | {c['rss_after_import_mb']} MB |",
        f"| After model load | {c['rss_after_load_mb']} MB |",
        f"| Peak (working set) | {c['peak_mb']} MB |",
        f"| Peak of the full benchmark process | {r['peak_mb_benchmark_process']} MB |",
        "",
        "## Single query",
        "",
        f"{r['single_query']['tokens']} tokens incl. instruction: median "
        f"{r['single_query']['median_ms']} ms, p95 {r['single_query']['p95_ms']} ms "
        f"({r['single_query']['runs']} runs after {r['method']['warmup_runs']} warm-up).",
        "",
        "## Documents",
        "",
        "| Input | Tokens/text | Batch | Runs | Median ms | p95 ms | Texts/s | Tokens/s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in r["documents"]:
        lines.append(
            f"| {row['input']} | {row['tokens_per_text'][0]} | {row['batch']} | {row['runs']} | "
            f"{row['median_ms']} | {row['p95_ms']} | {row['texts_per_s']} | {row['tokens_per_s']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
