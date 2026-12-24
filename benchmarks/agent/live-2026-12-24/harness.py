"""One live LangGraph run of POST /agent/assess, case A (s01 + b04), with a hard harness cap on Gemini calls.

Usage (repo root, LLM_PROVIDER=gemini, GEMINI_API_KEY in .env): python harness.py OUT.json CAP
Documents come from the real extraction endpoints with the fake LLM (zero provider calls).
The harness records per call: tools offered, calls proposed, finish reason, usage, latency, error class.
It never records the system prompt, the messages sent, or the API key. The `credence.llm` WARNING
lines (failed provider calls, structured fields only) are captured into `server_log`.
"""
import copy, json, logging, os, sys, time
sys.path.insert(0, os.getcwd())

from fastapi.testclient import TestClient
from app.llm import LLMProviderError
from app.llm_gemini import GeminiClient
from tests.test_agent import make_app, LOOPBACK_CLIENT
from tests.fake_llm import FakeLLM
from tests.salary_match_fixtures import extract_slip, extract_statement

OUT = sys.argv[1]
CAP = int(sys.argv[2])


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class Counted:
    def __init__(self, inner):
        self.inner, self.total, self.log = inner, 0, []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def generate(self, *a, **k):
        raise RuntimeError("generate() not expected in this evaluation")

    def generate_with_tools(self, system, messages, tools, *, max_output_tokens):
        if self.total >= CAP:
            self.log.append({"call": None, "refused_by_harness_cap": True})
            raise LLMProviderError("evaluation call cap reached")
        self.total += 1
        t = time.perf_counter()
        entry = {"call": self.total, "tools_offered": [d.name for d in tools]}
        try:
            step = self.inner.generate_with_tools(system, messages, tools, max_output_tokens=max_output_tokens)
        except Exception as exc:
            entry.update(error=type(exc).__name__, latency_ms=round((time.perf_counter() - t) * 1000))
            self.log.append(entry)
            raise
        u = step.usage
        entry.update(latency_ms=round((time.perf_counter() - t) * 1000), finish=step.finish_reason,
                     calls=[{"name": c.name, "args": c.args} for c in step.calls], text=(step.text or "")[:300],
                     usage={"prompt": u.prompt_tokens, "output": u.output_tokens, "thoughts": u.thoughts_tokens,
                            "total": u.total_tokens} if u else None)
        self.log.append(entry)
        return step


def main():
    capture = Capture()
    logging.getLogger("credence.llm").addHandler(capture)
    with TestClient(make_app(FakeLLM()), client=LOOPBACK_CLIENT) as c:
        slip = extract_slip(c, "s01")
        stmt = extract_statement(c, "b04")

    gemini = GeminiClient.from_env()
    assert gemini is not None, "GEMINI_API_KEY not configured"
    llm = Counted(gemini)
    app = make_app(llm, orchestrator="langgraph")
    with TestClient(app, client=LOOPBACK_CLIENT) as c:
        assert app.state.agent_orchestrator == "langgraph", app.state.agent_orchestrator
        body = {"question": "Does the declared salary reach this account?",
                "salary_slip": copy.deepcopy(slip), "bank_statement": copy.deepcopy(stmt)}
        t = time.perf_counter()
        r = c.post("/agent/assess", json=body)
        wall = round((time.perf_counter() - t) * 1000)
    data = r.json()
    json.dump({"orchestrator": "langgraph", "model": str(getattr(gemini, "identity", None)), "cap": CAP,
               "total_calls": llm.total, "http": r.status_code, "wall_ms": wall,
               "provider_calls": llm.log, "server_log": capture.lines, "response": data},
              open(OUT, "w", encoding="utf-8"), indent=1, default=str)
    print("http", r.status_code, data.get("status"), data.get("stopped_reason"), "calls", llm.total, "wall_ms", wall)


if __name__ == "__main__":
    main()
