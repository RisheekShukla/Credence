"""Persistent assessments (Phase 20), offline parts: availability rules, request validation, the review pause
of the graph and the checkpoint serializer. Everything that needs PostgreSQL is in tests/test_assessments_db.py."""

import asyncio
import dataclasses
import types as pytypes

import pytest
from fastapi.testclient import TestClient
from google.genai import types
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app import config
from app.agent import checkpoint, graph
from app.agent.schemas import AssessmentCreateRequest, AssessmentReviewRequest
from app.agent.tools import DocumentContext, Registry
from app.db import local_database
from app.llm import ModelMessage, ToolResultMessage, UserMessage
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_llm import FakeLLM
from tests.test_agent import BankStatement, Slip, body, docs, finding, make_app, submit  # noqa: F401 (docs is a fixture)


def test_routes_answer_503_without_a_database(docs) -> None:
    with TestClient(make_app(FakeLLM(), "langgraph"), client=LOOPBACK_CLIENT) as c:
        r = c.post("/agent/assessments", json={**body(docs, "s10", "v01"), "synthetic_data": True})
        assert r.status_code == 503 and r.json()["error"]["code"] == "assessments_unavailable"
        assert "no database" in r.json()["error"]["message"]
        assert c.get("/agent/assessments").status_code == 503
        paths = c.get("/openapi.json").json()["paths"]
        assert "/agent/assess" in paths and "/agent/assessments/{assessment_id}/review" in paths, "the stateless endpoint is still there"


def test_routes_are_loopback_only(docs) -> None:
    with TestClient(make_app(FakeLLM(), "langgraph"), client=("203.0.113.9", 5000)) as c:
        assert c.get("/agent/assessments").status_code == 404
        assert c.post("/agent/assessments/00000000-0000-0000-0000-000000000000/review", json={}).status_code == 404


@pytest.mark.parametrize("url, local", [
    ("postgresql://u:p@127.0.0.1:5432/credence", True), ("postgresql://u:p@localhost/credence", True),
    ("postgresql://u:p@[::1]:5432/credence", True), ("postgresql:///credence", True),
    ("postgresql://u:p@db.example.com:5432/credence", False), ("postgresql://u:p@10.0.0.5/credence", False),
    ("host=127.0.0.1,db.example.com dbname=credence", False),
])
def test_only_a_loopback_database_enables_assessments(url, local) -> None:
    assert local_database(url) is local


def test_create_requires_the_synthetic_attestation(docs) -> None:
    payload = body(docs, "s10", "v01")
    with pytest.raises(ValueError):
        AssessmentCreateRequest.model_validate(payload)
    with pytest.raises(ValueError):
        AssessmentCreateRequest.model_validate({**payload, "synthetic_data": False})
    assert AssessmentCreateRequest.model_validate({**payload, "synthetic_data": True}).synthetic_data is True


@pytest.mark.parametrize("payload", [
    {"decision": "revise", "reviewer": "r", "expected_version": 2},
    {"decision": "revise", "comment": "   ", "reviewer": "r", "expected_version": 2},
    {"decision": "approve", "reviewer": "r", "expected_version": 2},
    {"decision": "reject", "reviewer": "r", "expected_version": 2},
    {"decision": "release", "reviewer": "", "expected_version": 2},
    {"decision": "release", "reviewer": "r", "expected_version": 0},
    {"decision": "release", "reviewer": "r", "expected_version": 2, "comment": "x" * (config.ASSESSMENT_COMMENT_MAX_CHARS + 1)},
])
def test_review_accepts_only_release_or_revise(payload) -> None:
    with pytest.raises(ValueError):
        AssessmentReviewRequest.model_validate(payload)


# --- the review pause, in memory ----------------------------------------------------------------------


def run_until_pause(docs, steps, saver):
    llm = FakeLLM()
    llm.tool_steps += steps
    g = graph.compile_persistent(saver)
    ctx = DocumentContext(Slip(docs[0]["s10"]), BankStatement(docs[1]["v01"]), 5, 15)
    state = pytypes.SimpleNamespace(llm_slots=asyncio.Semaphore(2), llm_in_flight=0)
    registry = Registry()

    def deps():
        return graph.AgentDeps(state, llm, registry, ctx, graph.loop.declarations_for(registry, ctx), 6, 8, 90.0, __import__("time").perf_counter())

    cfg = {"configurable": {"thread_id": "t1"}, "recursion_limit": 40, "callbacks": []}

    async def go(inp):
        await g.ainvoke(inp, cfg, context=deps())
        return await g.aget_state(cfg)

    return llm, cfg, go, g


def test_every_stop_pauses_at_review_and_a_revision_answers_the_submit_call(docs) -> None:
    steps = [{"calls": [{"name": "salary_credit_match"}]},
             submit(finding("The net salary was matched.", ["T1"], outcome="matched"))]
    llm, cfg, go, g = run_until_pause(docs, steps, InMemorySaver(serde=checkpoint.serializer()))
    snap = asyncio.run(go(graph.initial_state("q", DocumentContext(None, None, 5, 15), 6, 8)))
    assert snap.next == ("review",) and snap.interrupts and snap.values["stopped"] == "completed"
    assert snap.interrupts[0].value == {"report_version": 1, "stopped": "completed"}

    def revised(system, messages, tools):
        answer = messages[-1]
        assert isinstance(answer, ToolResultMessage), "the pending submit_findings call is answered, not left open"
        assert answer.results[0].name == "submit_findings" and answer.results[0].response["status"] == "revision_requested"
        assert "Please name the transaction date." in answer.results[0].response["reviewer_comment"]
        return submit(finding("The net salary was matched.", ["T1"], outcome="matched"))

    llm.tool_steps.append(revised)
    snap = asyncio.run(go(Command(resume={"review_id": "r1", "comment": "Please name the transaction date."})))
    v = snap.values
    assert snap.next == ("review",) and snap.interrupts[0].value["report_version"] == 2
    assert v["applied_reviews"] == ["r1"] and (v["turn_cap"], v["tool_cap"]) == (2 + config.ASSESSMENT_REVISION_TURNS, 1 + config.ASSESSMENT_REVISION_TOOL_CALLS)
    assert [t.detail.get("review_id") for t in v["trace"] if t.kind == "notice"] == ["r1"]
    assert v["stopped"] == "completed" and len(llm.tool_calls_log) == 3

    with pytest.raises(ValueError, match="already applied"):
        asyncio.run(go(Command(resume={"review_id": "r1", "comment": "again"})))


def test_a_turn_limit_stop_is_revised_with_a_user_message(docs) -> None:
    steps = [{"calls": [{"name": "bank_summary"}]}] * config.AGENT_MAX_TURNS
    llm, cfg, go, g = run_until_pause(docs, steps, InMemorySaver(serde=checkpoint.serializer()))
    snap = asyncio.run(go(graph.initial_state("q", DocumentContext(None, None, 5, 15), 6, 8)))
    assert snap.values["stopped"] == "turn_limit" and snap.interrupts

    def revised(system, messages, tools):
        assert isinstance(messages[-2], ToolResultMessage) and isinstance(messages[-1], UserMessage)
        assert messages[-1].text.endswith("Submit what you have.")
        return submit()

    llm.tool_steps.append(revised)
    snap = asyncio.run(go(Command(resume={"review_id": "r1", "comment": "Submit what you have."})))
    assert snap.values["stopped"] == "completed" and snap.values["tool_cap"] == config.AGENT_MAX_TURNS + config.ASSESSMENT_REVISION_TOOL_CALLS  # 6 calls used + 4


# --- the serializer ------------------------------------------------------------------------------------


def lists(value):
    """msgpack has no tuple: compare with tuples as lists."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"__class__": type(value).__name__, **{f.name: lists(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    if isinstance(value, dict):
        return {k: lists(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [lists(v) for v in value]
    return value


def test_a_real_state_round_trips_through_the_allowlist(docs) -> None:
    steps = [{"calls": [{"name": "salary_credit_match"}, {"name": "bank_summary"}]},
             submit(finding("The net salary was matched.", ["T1"], outcome="matched"), finding("Not a fact: it was matched.", ["T2"]))]
    _, _, go, _ = run_until_pause(docs, steps, InMemorySaver(serde=checkpoint.serializer()))
    values = asyncio.run(go(graph.initial_state("q", DocumentContext(None, None, 5, 15), 6, 8))).values
    content = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(id="c1", name="bank_summary", args={}),
                                                            thought_signature=b"\x00\xffsignature")])
    values = {**values, "messages": [*values["messages"], ModelMessage(None, (), content)]}
    s = checkpoint.serializer()
    back = s.loads_typed(s.dumps_typed(values))
    assert lists(back) == lists(values)
    assert back["salary_match"].outcome == "matched" and type(back["validated"]).__name__ == "Validated"
    assert back["messages"][-1].provider_content == content and back["messages"][-1].provider_content.parts[0].thought_signature == b"\x00\xffsignature"


@dataclasses.dataclass
class NotAllowed:
    x: int


def test_types_outside_the_allowlist_are_not_reconstructed() -> None:
    s = checkpoint.serializer()
    back = s.loads_typed(s.dumps_typed({"v": NotAllowed(1)}))
    assert not isinstance(back["v"], NotAllowed)
