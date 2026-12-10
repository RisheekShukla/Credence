"""Compare two retrieval evaluation runs (benchmarks/retrieval/<label>/results.json).

    python scripts/compare_retrieval.py BEFORE_LABEL AFTER_LABEL [--out PATH]
    python scripts/compare_retrieval.py LABEL LABEL --before-strategy semantic --after-strategy keyword
    python scripts/compare_retrieval.py OLD NEW --strategy keyword

Refuses unless both runs share the corpus hash, queries hash, model
fingerprint and evaluation configuration (app/retrieval_eval.py:
check_comparable); only the code commit, the chunking algorithm and the
retrieval strategy may differ. A run that evaluated several strategies keeps
the semantic results at the top level and the others under
results[<strategy>]; --strategy / --before-strategy / --after-strategy pick
which to read (default semantic, so every earlier report still compares).
Writes comparison-vs-<BEFORE_LABEL>[-<strategy>].{json,md} into the AFTER
run's folder by default, or strategies-<before>-vs-<after>.{json,md} when both
sides are the same run. The BEFORE run's files are never modified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.retrieval_eval import (  # noqa: E402
    STRATEGIES,
    NotComparableError,
    compare_results,
    render_comparison,
    strategy_results,
)

BENCH_DIR = ROOT / "benchmarks" / "retrieval"


def load(label_or_path: str) -> tuple[dict, Path]:
    path = Path(label_or_path)
    if not path.suffix:  # a label under benchmarks/retrieval
        path = BENCH_DIR / label_or_path / "results.json"
    if not path.is_file():
        raise SystemExit(f"error: {path} not found")
    return json.loads(path.read_text(encoding="utf-8")), path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("before", help="label under benchmarks/retrieval, or a results.json path")
    parser.add_argument("after", help="label under benchmarks/retrieval, or a results.json path")
    parser.add_argument("--out", default=None, help="output path without extension (default: <after dir>/comparison-vs-<before label>)")
    parser.add_argument("--strategy", choices=STRATEGIES, default="semantic", help="strategy to read from both runs (default semantic)")
    parser.add_argument("--before-strategy", choices=STRATEGIES, default=None, help="overrides --strategy for the BEFORE run")
    parser.add_argument("--after-strategy", choices=STRATEGIES, default=None, help="overrides --strategy for the AFTER run")
    args = parser.parse_args(argv)
    before_strategy = args.before_strategy or args.strategy
    after_strategy = args.after_strategy or args.strategy

    before_run, before_path = load(args.before)
    after_run, after_path = load(args.after)
    try:
        before = strategy_results(before_run, before_strategy)
        after = strategy_results(after_run, after_strategy)
        cmp = compare_results(before, after)
    except (NotComparableError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out:
        out = Path(args.out)
    elif before_path.resolve() == after_path.resolve():
        out = after_path.parent / f"strategies-{before_strategy}-vs-{after_strategy}"
    else:
        out = after_path.parent / (f"comparison-vs-{before['run']['label']}" + ("" if after_strategy == "semantic" else f"-{after_strategy}"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(cmp, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(render_comparison(cmp), encoding="utf-8")

    vc = cmp["verdict_counts"]
    all_k5 = cmp["metrics"]["all_in_corpus"]["at_k"]["5"]
    print(f"{cmp['before']['strategy']} ({cmp['before']['label']}) -> {cmp['after']['strategy']} ({cmp['after']['label']})")
    print(f"chunks {cmp['before']['total_chunks']} -> {cmp['after']['total_chunks']}; "
          f"all in-corpus @5: recall {all_k5['section_recall']['before']:.3f} -> {all_k5['section_recall']['after']:.3f}, "
          f"precision {all_k5['chunk_precision']['before']:.3f} -> {all_k5['chunk_precision']['after']:.3f}, "
          f"MRR {all_k5['mrr']['before']:.3f} -> {all_k5['mrr']['after']:.3f}")
    print(f"queries improved {vc['improved']}, regressed {vc['regressed']}, mixed {vc['mixed']}, unchanged {vc['unchanged']}")
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
