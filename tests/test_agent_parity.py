"""The LangGraph orchestrator (app/agent/graph.py) against the manual loop (app/agent/loop.py), offline.

Each scenario is one scripted list of model turns, given unchanged to both orchestrators. Parity means:
* the HTTP response is identical except for measured times (latency_ms, queue_ms, elapsed_ms),
* the model saw the identical conversation on every turn (system instruction, messages, tool declarations,
  output budget), so the two sequenced the steps the same way, not merely ended in the same place.
Also covered: cancellation safety of the provider slot, exception propagation, the recursion-limit
derivation, the graph's shape and that external tracing stays off."""

import asyncio
import copy
import json
import os
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config
from app.agent import graph
from app.agent.api import runner_for
from app.agent.tools import DocumentContext, Registry
from app.llm import LLMProviderError, LLMTimeoutError
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_llm import FakeLLM
from tests.test_agent import (BAD_TOPIC, CASE_A_FACTS, LIVE_RERUN_SUBMISSION, BankStatement, body, docs, finding,  # noqa: F401 (docs is a fixture)
                              make_app, submit)

TIMING_KEYS = {"latency_ms", "queue_ms", "elapsed_ms"}
ROOT = Path(__file__).resolve().parents[1]


def bad_submit(i):
    """A rejected submission that differs every time (so it is never "no progress")."""
    return {"calls": [{"name": "submit_findings", "args": {"findings": [{"claim": f"attempt {i}"}]}}]}


SCENARIOS = {
    "complete": ("s10", "v01", lambda: [
        {"calls": [{"name": "salary_credit_match", "args": {}}, {"name": "bank_summary", "args": {"month": "2026-03"}}]},
        submit(finding("The February net salary of 35930.00 was credited on 2026-03-02 by the named employer.", ["T1"], outcome="matched",
                       values=[("T1", "match.credit"), ("T1", "match.date")]),
               finding("March 2026 shows credits of 36242.00 and debits of 19399.00.", ["T2"], topic="cashflow",
                       values=[("T2", "months.0.credits_total"), ("T2", "months.0.debits_total")]),
               questions=["Confirm with the employer whether salary is always paid by NEFT.", "Is the applicant eligible?"])]),
    "provisional_upgrade_refused": ("s01", "b04", lambda: [
        {"calls": [{"name": "salary_credit_match"}]},
        submit(finding("The salary was credited.", ["T1"], outcome="matched"),
               finding("The salary credit is verified.", ["T1"], outcome="provisional_match"),
               finding("A credit of 85000.00 equals the gross salary, not the net.", ["T1"], outcome="provisional_match", values=[("T1", "match.credit")]))]),
    "ambiguous": ("s05", "v02", lambda: [
        {"calls": [{"name": "salary_credit_match"}]},
        submit(finding("The March salary was matched to the 31 March credit.", ["T1"], outcome="matched"))]),
    "invalid_calls": ("s10", "v01", lambda: [
        {"calls": [{"name": "salary_credit_match", "args": {"net_salary": "85000.00"}}, {"name": "bank_transactions", "args": {"limit": 50}},
                   {"name": "transfer_money", "args": {}}, {"name": "bank_transactions", "args": {"direction": "credit", "limit": 2}}]},
        submit(finding("Three credits are listed.", ["T1"], topic="transactions"))]),
    "ninth_call_refused": (None, "v01", lambda: [
        {"calls": [{"name": "bank_summary"}] * 9},
        submit(finding("Two months are covered.", ["T8"], topic="cashflow"))]),
    "turn_limit": (None, "v01", lambda: [{"calls": [{"name": "bank_summary"}]}] * config.AGENT_MAX_TURNS),
    "longest_path_every_turn": (None, "v01", lambda: [bad_submit(i) for i in range(config.AGENT_MAX_TURNS)]),
    "text_nudged": ("s10", "v01", lambda: [{"text": "The salary looks fine."}, submit()]),
    "text_until_turn_limit": ("s10", "v01", lambda: [{"text": f"answer {i}"} for i in range(config.AGENT_MAX_TURNS)]),  # nudge → limits, not → model
    "submit_not_alone_then_malformed": ("s10", "v01", lambda: [
        {"calls": [{"name": "salary_credit_match"}, {"name": "submit_findings", "args": {"findings": []}}]},
        {"calls": [{"name": "submit_findings", "args": {"findings": [{"claim": "x"}]}}]},
        submit(finding("The net salary was matched.", ["T1"], outcome="matched"))]),
    "provider_error_mid_run": ("s10", "v01", lambda: [{"calls": [{"name": "salary_credit_match"}]}, LLMProviderError("HTTP 503")]),
    "provider_timeout_first_turn": ("s10", "v01", lambda: [LLMTimeoutError("timeout")]),
    "no_progress": ("s01", "b04", lambda: [{"calls": [{"name": "salary_credit_match"}]}] + [copy.deepcopy(BAD_TOPIC) for _ in range(3)]),
    "corrected_after_repeat": ("s01", "b04", lambda: [{"calls": [{"name": "salary_credit_match"}]}, copy.deepcopy(BAD_TOPIC),
                                                       copy.deepcopy(BAD_TOPIC), submit(CASE_A_FACTS[0])]),
    "live_case_a_facts": ("s01", "b04", lambda: [
        {"calls": [{"name": "salary_credit_match"}, {"name": "bank_summary"}, {"name": "bank_transactions", "args": {"limit": 10}}]},
        submit(*CASE_A_FACTS)]),
    "live_rerun_replay": ("s01", "b04", lambda: [
        {"calls": [{"name": "salary_credit_match", "args": {}}]}, {"calls": [{"name": "bank_summary", "args": {}}]},
        {"calls": [{"name": "submit_findings", "args": copy.deepcopy(LIVE_RERUN_SUBMISSION)}]}]),
    "slip_only": ("s10", None, lambda: [{"calls": [{"name": "salary_credit_match"}]}, submit()]),
}


def without_timings(value):
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if k not in TIMING_KEYS}
    if isinstance(value, list):
        return [without_timings(v) for v in value]
    return value


def assess_with(orchestrator, docs, slip, statement, steps):
    llm = FakeLLM()
    llm.tool_steps += steps
    with TestClient(make_app(llm, orchestrator), client=LOOPBACK_CLIENT) as c:
        r = c.post("/agent/assess", json=body(docs, slip, statement))
        state = c.app.state
        slot_free = state.llm_in_flight == 0 and state.llm_slots._value == config.LLM_MAX_CONCURRENT_REQUESTS
    assert r.status_code == 200, r.text
    assert llm.tool_steps == [], "unused scripted turns"
    assert slot_free, "every provider slot released"
    return r.json(), llm.tool_calls_log


@pytest.mark.parametrize("name", SCENARIOS)
def test_same_script_same_response_and_same_conversation(name, docs) -> None:
    slip, statement, script = SCENARIOS[name]
    manual, manual_log = assess_with("manual", docs, slip, statement, script())
    lg, lg_log = assess_with("langgraph", docs, slip, statement, script())
    assert without_timings(lg) == without_timings(manual)
    assert len(lg_log) == len(manual_log) == manual["limits"]["turns_used"]
    for turn, (a, b) in enumerate(zip(manual_log, lg_log), start=1):
        assert b == a, f"turn {turn}: the model was sent something different"


def test_the_scenarios_reach_every_stop_reason_and_both_submission_outcomes(docs) -> None:
    """Guards the scenario list itself: parity over scenarios that never stop a certain way proves nothing about it."""
    reasons, submits = set(), set()
    for slip, statement, script in SCENARIOS.values():
        r, _ = assess_with("manual", docs, slip, statement, script())
        reasons.add(r["stopped_reason"])
        submits |= {t["detail"]["status"] for t in r["trace"] if t["kind"] == "submit"}
    assert reasons == {"completed", "turn_limit", "provider_error", "no_progress"}, "deadline: see the direct-run tests below"
    assert submits == {"accepted", "rejected"}


# --- direct runs (deadline, exceptions, cancellation) --------------------------------------------------


def slots_state(n=config.LLM_MAX_CONCURRENT_REQUESTS):
    return types.SimpleNamespace(llm_slots=asyncio.Semaphore(n), llm_in_flight=0)


def ctx_of(docs, statement="v01"):
    return DocumentContext(None, BankStatement(docs[1][statement]), 5, 15)


def comparable(run):
    out = without_timings(json.loads(json.dumps(
        {k: (v if k != "validated" else (vars(v) if v else None)) for k, v in vars(run).items() if k != "salary_match"}, default=lambda o: vars(o))))
    out["salary_match"] = run.salary_match.model_dump() if run.salary_match else None
    return out


@pytest.mark.parametrize("deadline", [-1, 0.05])
def test_soft_deadline_parity(deadline, docs) -> None:
    """-1: before the first model call; 0.05: after a turn that took longer than the deadline (never interrupted)."""
    def slow(system, messages, tools):
        threading.Event().wait(0.1)
        return {"calls": [{"name": "bank_summary"}]}

    runs, logs = {}, {}
    for name in config.AGENT_ORCHESTRATORS:
        llm = FakeLLM()
        llm.tool_steps += [slow] if deadline > 0 else []
        runs[name] = asyncio.run(runner_for(name)(slots_state(), llm, Registry(), ctx_of(docs), "q", deadline_seconds=deadline))
        logs[name] = llm.tool_calls_log
    assert comparable(runs["langgraph"]) == comparable(runs["manual"])
    assert logs["langgraph"] == logs["manual"]
    assert (runs["manual"].stopped_reason, runs["manual"].turns_used) == ("deadline", 0 if deadline < 0 else 1)


@pytest.mark.parametrize("orchestrator", config.AGENT_ORCHESTRATORS)
def test_unexpected_provider_exception_propagates_unchanged(orchestrator, docs) -> None:
    """Only LLMError is a stop reason; anything else is a bug and reaches the error handler as itself."""
    llm = FakeLLM()
    llm.tool_steps.append(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(runner_for(orchestrator)(slots_state(), llm, Registry(), ctx_of(docs), "q"))


@pytest.mark.parametrize("orchestrator", config.AGENT_ORCHESTRATORS)
def test_cancelled_request_keeps_the_slot_until_the_provider_thread_returns(orchestrator, docs) -> None:
    entered, release = threading.Event(), threading.Event()

    def blocking(system, messages, tools):
        entered.set()
        release.wait(5)
        return submit()

    async def scenario():
        state = slots_state(1)
        llm = FakeLLM()
        llm.tool_steps.append(blocking)
        task = asyncio.create_task(runner_for(orchestrator)(state, llm, Registry(), ctx_of(docs), "q"))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        held = (state.llm_in_flight, state.llm_slots.locked())
        release.set()
        for _ in range(500):
            if state.llm_in_flight == 0:
                break
            await asyncio.sleep(0.01)
        return held, (state.llm_in_flight, state.llm_slots.locked())

    held, after = asyncio.run(scenario())
    assert held == (1, True), "cancelling the request must not free the slot while the provider call still runs"
    assert after == (0, False), "released by the provider future's done-callback"


# --- the graph itself ----------------------------------------------------------------------------------


def test_graph_shape() -> None:
    g = graph.GRAPH.get_graph()
    assert set(g.nodes) == {"__start__", "limits", "model", "nudge", "tools", "submission", "feedback", "__end__"}
    assert {(e.source, e.target, e.conditional) for e in g.edges} == {
        ("__start__", "limits", False),
        ("limits", "model", True), ("limits", "__end__", True),
        ("model", "tools", True), ("model", "nudge", True), ("model", "__end__", True),
        ("nudge", "limits", False),
        ("tools", "submission", True), ("tools", "feedback", True),
        ("submission", "feedback", True), ("submission", "__end__", True),
        ("feedback", "limits", False),
    }
    assert graph.GRAPH.checkpointer is None, "no persistent (or in-memory) checkpointing"


def test_recursion_limit_is_derived_from_the_longest_legal_run(docs, monkeypatch) -> None:
    """The longest legal run (a rejected submission on every turn, then the final limits check) fits the derived
    limit exactly; one less and LangGraph refuses, so the derivation is right and the turn budget, not the
    recursion limit, ends every legal run."""
    from langgraph.errors import GraphRecursionError

    def run_longest():
        llm = FakeLLM()
        llm.tool_steps += [bad_submit(i) for i in range(config.AGENT_MAX_TURNS)]
        return asyncio.run(graph.run(slots_state(), llm, Registry(), ctx_of(docs), "q"))

    r = run_longest()
    assert (r.stopped_reason, r.turns_used, len(r.submit_rejections)) == ("turn_limit", config.AGENT_MAX_TURNS, config.AGENT_MAX_TURNS)
    derived = graph.recursion_limit
    monkeypatch.setattr(graph, "recursion_limit", lambda n: derived(n) - 1)
    with pytest.raises(GraphRecursionError):
        run_longest()


TRACING_PROBE = r"""
import asyncio, json, sys, types
from langchain_core.tracers import langchain as lct
created = []
original = lct.LangChainTracer.__init__
def spy(self, *a, **k):
    created.append(1)
    original(self, *a, **k)
lct.LangChainTracer.__init__ = spy

from app.agent import graph
from app.agent.tools import DocumentContext, Registry
from tests.fake_llm import FakeLLM

state = types.SimpleNamespace(llm_slots=asyncio.Semaphore(1), llm_in_flight=0)
llm = FakeLLM()
llm.tool_steps.append({"calls": [{"name": "submit_findings", "args": {"findings": []}}]})
r = asyncio.run(graph.run(state, llm, Registry(), DocumentContext(None, None, 5, 15), "q"))
guarded = len(created)

# control: a plain graph without the guard does attach a tracer, so the probe can see one
from langgraph.config import get_config
async def peek():
    cfg = get_config()
    return [type(h).__name__ for h in (getattr(cfg.get("callbacks"), "handlers", None) or [])]
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
class S(TypedDict):
    names: list
async def node(s):
    return {"names": await peek()}
g = StateGraph(S); g.add_node("n", node); g.add_edge(START, "n"); g.add_edge("n", END)
control = asyncio.run(g.compile().ainvoke({"names": []}))["names"]
print(json.dumps({"status": r.status, "guarded_tracers": guarded, "control_handlers": control}))
sys.stdout.flush()
import os
os._exit(0)  # skip the control tracer's exit-time upload retries (to a closed local port)
"""


def test_external_tracing_stays_off_even_when_the_environment_enables_it() -> None:
    """LangSmith reads its environment once per process, hence a subprocess. The endpoint is a closed local port,
    so nothing can leave the machine even if the guard failed."""
    env = {**os.environ, "LANGSMITH_TRACING": "true", "LANGCHAIN_TRACING_V2": "true", "LANGSMITH_API_KEY": "test-not-a-key",
           "LANGSMITH_ENDPOINT": "http://127.0.0.1:9", "LANGCHAIN_ENDPOINT": "http://127.0.0.1:9", "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-c", TRACING_PROBE], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["status"] == "completed"
    assert result["control_handlers"] == ["LangChainTracer"], "control: without the guard the environment does attach a tracer"
    assert result["guarded_tracers"] == 0, "the agent graph never creates a LangSmith tracer"


# --- choosing the orchestrator -------------------------------------------------------------------------


@pytest.mark.parametrize("env, expected", [("", "langgraph"), ("manual", "manual"), (" LangGraph ", "langgraph")])
def test_orchestrator_is_chosen_at_startup(env, expected, monkeypatch) -> None:
    from app.agent import loop
    from app.main import create_app
    from tests.fake_embedding import fake_model
    from tests.fake_reranker import fake_reranker
    monkeypatch.setenv(config.AGENT_ORCHESTRATOR_ENV, env)
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                     reranker_loader=lambda: fake_reranker()[0], llm_loader=FakeLLM, ocr_loader=lambda: None)
    with TestClient(app, client=LOOPBACK_CLIENT) as c:
        assert c.app.state.agent_orchestrator == expected
        assert c.app.state.agent_runner is {"manual": loop.run, "langgraph": graph.run}[expected]


def test_unknown_orchestrator_stops_the_startup() -> None:
    app = make_app(FakeLLM(), "crewai")
    with pytest.raises(ValueError, match="AGENT_ORCHESTRATOR='crewai' is not supported"):
        with TestClient(app, client=LOOPBACK_CLIENT):
            pass
