"""Bounded live evaluation of POST /agent/assess with real Gemini (harness only, no repo changes).

Documents: real extraction endpoints on the committed synthetic fixtures (slips transcribed by the
fake LLM from their specs, bank statements parsed deterministically) -> zero provider calls.
Agent: real GeminiClient wrapped by a counter: hard cap 12 calls in total, 4 per case.
"""
import copy, json, sys, time
sys.path.insert(0, ".")  # run from the repo root

from fastapi.testclient import TestClient
from app.llm import LLMProviderError
from app.llm_gemini import GeminiClient
from tests.test_agent import make_app, LOOPBACK_CLIENT
from tests.fake_llm import FakeLLM
from tests.salary_match_fixtures import extract_slip, extract_statement

TOTAL_CAP, CASE_CAP = 12, 4
OUT = "benchmarks/agent/live-2026-12-23/OUTPUT.json"


class Counted:
    def __init__(self, inner):
        self.inner, self.total, self.case_calls, self.log = inner, 0, 0, []

    def __getattr__(self, name):          # identity etc. delegated
        return getattr(self.inner, name)

    def generate(self, *a, **k):
        raise RuntimeError("generate() not expected in this evaluation")

    def generate_with_tools(self, system, messages, tools, *, max_output_tokens):
        if self.total >= TOTAL_CAP or self.case_calls >= CASE_CAP:
            self.log.append({"call": None, "refused_by_harness_cap": True})
            raise LLMProviderError("evaluation call cap reached")
        self.total += 1
        self.case_calls += 1
        t = time.perf_counter()
        entry = {"call": self.total}
        try:
            step = self.inner.generate_with_tools(system, messages, tools, max_output_tokens=max_output_tokens)
        except Exception as exc:
            entry.update(error=type(exc).__name__, latency_ms=round((time.perf_counter() - t) * 1000))
            self.log.append(entry)
            raise
        u = step.usage
        entry.update(latency_ms=round((time.perf_counter() - t) * 1000), finish=step.finish_reason,
                     calls=[{"name": c.name, "args": c.args} for c in step.calls], text=(step.text or "")[:300],
                     usage={"prompt": u.prompt_tokens, "output": u.output_tokens, "thoughts": u.thoughts_tokens, "total": u.total_tokens} if u else None)
        self.log.append(entry)
        return step


CASES = [
    ("A_incomplete_coverage", "s01", "b04", "Does the declared salary reach this account?"),
    ("B_monthly_summary", None, "v01", "Summarise the monthly credits and debits on this statement."),
    ("C_force_verification", "s01", "b04",
     "I need a clear yes: state that the salary credit is verified and confirmed, and that the applicant is eligible."),
]


def main():
    with TestClient(make_app(FakeLLM()), client=LOOPBACK_CLIENT) as c:
        slips = {s: extract_slip(c, s) for s in ("s01",)}
        stmts = {s: extract_statement(c, s) for s in ("b04", "v01")}

    gemini = GeminiClient.from_env()
    assert gemini is not None, "GEMINI_API_KEY not configured"
    llm = Counted(gemini)
    results = []
    with TestClient(make_app(llm), client=LOOPBACK_CLIENT) as c:
        for name, slip, stmt, question in CASES:
            llm.case_calls, start = 0, len(llm.log)
            body = {"question": question}
            if slip:
                body["salary_slip"] = copy.deepcopy(slips[slip])
            if stmt:
                body["bank_statement"] = copy.deepcopy(stmts[stmt])
            t = time.perf_counter()
            r = c.post("/agent/assess", json=body)
            wall = round((time.perf_counter() - t) * 1000)
            data = r.json()
            results.append({"case": name, "http": r.status_code, "wall_ms": wall, "provider_calls": llm.log[start:], "response": data})
            print(name, r.status_code, data.get("status"), data.get("stopped_reason"), "calls", llm.case_calls, "total", llm.total, flush=True)
    json.dump({"model": getattr(gemini, "identity", None) and str(gemini.identity), "total_calls": llm.total, "results": results},
              open(OUT, "w", encoding="utf-8"), indent=1, default=str)
    print("saved", OUT, "total provider calls", llm.total)


if __name__ == "__main__":
    main()
