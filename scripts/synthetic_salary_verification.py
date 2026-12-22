"""Build the bank statements used by the salary-credit matching fixtures (Phase 16).

    python scripts/synthetic_salary_verification.py build    # statements.json -> pdf/<id>_native.pdf
    python scripts/synthetic_salary_verification.py check    # verify the PDFs on disk match the specs (byte-exact)

The statements are rendered by the Phase 15 builder (scripts/synthetic_bank_statements.py:
render_statement, finalize) unchanged, so they share its layout family and its
determinism. Native variants only: OCR behaviour is covered by the Phase 15 fixtures.
The expected matching outcome of each slip/statement pair is in cases.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from synthetic_bank_statements import finalize, render_statement  # noqa: E402

FOLDER = ROOT / "data" / "synthetic" / "salary_verification"
SPECS_FILE = FOLDER / "statements.json"
PDF_DIR = FOLDER / "pdf"


def build_all() -> dict[str, bytes]:
    specs = json.loads(SPECS_FILE.read_text(encoding="utf-8"))
    return {f"{spec['id']}_native.pdf": finalize(render_statement(spec)) for spec in specs["statements"]}


def build() -> int:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in build_all().items():
        (PDF_DIR / name).write_bytes(data)
        print(f"wrote {name} ({len(data)} bytes)")
    return 0


def check() -> int:
    bad = [name for name, data in build_all().items() if not (PDF_DIR / name).is_file() or (PDF_DIR / name).read_bytes() != data]
    for name in bad:
        print(f"MISMATCH {name}")
    print("all PDFs match the specs" if not bad else f"{len(bad)} file(s) differ: run build")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "check"])
    args = parser.parse_args(argv)
    return build() if args.command == "build" else check()


if __name__ == "__main__":
    raise SystemExit(main())
