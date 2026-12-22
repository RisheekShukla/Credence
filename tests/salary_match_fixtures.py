"""Shared helpers for the salary-credit matching tests: run the REAL extraction
endpoints on the committed synthetic PDFs (offline). The salary slip needs a
model answer; the fake LLM returns a correct transcription built from the slip's
spec, citing the reconstructed lines by content, so the endpoint's own line
verification and reconciliation run unchanged. The bank statement uses the
deterministic parser only (no provider call)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from tests.fake_llm import FakeLLM

ROOT = Path(__file__).resolve().parent.parent
SLIPS = ROOT / "data" / "synthetic" / "salary_slips"
BANK = ROOT / "data" / "synthetic" / "bank_statements" / "pdf"
MATCH = ROOT / "data" / "synthetic" / "salary_verification"
SLIP_SPECS = {s["id"]: s for s in json.loads((SLIPS / "specs.json").read_text(encoding="utf-8"))["slips"]}
CASES = json.loads((MATCH / "cases.json").read_text(encoding="utf-8"))["cases"]


def _fmt(amount: str, style: str) -> str:
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from synthetic_salary_slips import fmt
    return fmt(amount, style)


def slip_output(spec: dict, lines: dict[str, str]) -> dict:
    """A correct transcription of a slip spec, citing lines by content."""

    def line_with(*parts: str) -> str:
        return next(r for r, text in lines.items() if all(p in text for p in parts))

    style, omit = spec["number_format"], set(spec.get("omit", []))

    def field(value: str | None, *parts: str) -> dict:
        return {"value": value, "line": line_with(*parts) if value is not None else None}

    def total(key: str, label: str) -> dict:
        printed = None if key in omit else spec.get("print", {}).get(key, spec[key])
        return field(_fmt(printed, style) if printed is not None else None, label)

    return {"document_type": "salary_slip", "document_type_reason": None,
            "employer_name": field(spec["employer"], spec["employer"]),
            "employee_name": field(spec["employee"], "Employee Name"),
            "employee_id": field(None if "employee_id" in omit else spec["employee_id"], "Employee ID"),
            "pay_period": field(spec["period"]["printed"], "Pay Period"),
            "currency": field(spec["currency"]["printed"], "Currency"),
            "gross_salary": total("gross", "Gross Salary"), "total_deductions": total("total_deductions", "Total Deductions"),
            "net_salary": total("net", "NET SALARY"),
            "earnings": [{"label": label, "amount": _fmt(amount, style), "line": line_with(label)} for label, amount in spec["earnings"]],
            "deductions": [{"label": label, "amount": _fmt(amount, style), "line": line_with(label)} for label, amount in spec["deductions"]]}


def extract_slip(client: TestClient, sid: str) -> dict:
    llm: FakeLLM = client.app.state.llm

    def respond(prompt):
        lines = {}
        for raw in prompt.evidence.splitlines():
            if raw.startswith("p") and ":L" in raw.split(" ", 1)[0]:
                ref, text = raw.split(": ", 1)
                lines[ref] = text
        return slip_output(SLIP_SPECS[sid], lines)

    llm.responses.append(respond)
    pdf = (SLIPS / "pdf" / f"{sid}_native.pdf").read_bytes()
    r = client.post("/financial/salary-slip/extract", files={"file": (f"{sid}.pdf", pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    return r.json()


def extract_statement(client: TestClient, pid: str) -> dict:
    folder = MATCH / "pdf" if pid.startswith("v") else BANK
    pdf = (folder / f"{pid}_native.pdf").read_bytes()
    r = client.post("/financial/bank-statement/extract", files={"file": (f"{pid}.pdf", pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    return r.json()


def post_match(client: TestClient, slip: dict, statement: dict, **window) -> dict:
    r = client.post("/financial/salary-credit-match", json={"salary_slip": slip, "bank_statement": statement, **window})
    assert r.status_code == 200, r.text
    return r.json()
