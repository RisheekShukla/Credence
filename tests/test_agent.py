"""POST /agent/assess and app/agent/*, offline with the scripted FakeLLM.

Documents are the REAL extraction results of the committed synthetic PDFs
(tests/salary_match_fixtures.py). The fake model's turns are scripted; where a
turn depends on what the loop sent back, it is a callable that reads the tool
results, the way a real model would.

Every test that runs the loop runs twice: once per orchestrator (manual loop and
LangGraph graph), through the `orchestrator` fixture. Direct result-by-result
comparison of the two is in tests/test_agent_parity.py."""

import copy
import typing

import pytest
from fastapi.testclient import TestClient

from app import config
from app.agent import findings as fnd
from app.agent import loop
from app.agent.api import runner_for
from app.agent.tools import TOOLS, DocumentContext, Registry
from app.llm import LLMProviderError, ModelMessage, ToolCall, ToolResultMessage, UserMessage
from app.main import create_app
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.fake_llm import FakeLLM
from tests.fake_reranker import fake_reranker
from tests.salary_match_fixtures import extract_slip, extract_statement


def make_app(llm=None, orchestrator="manual"):
    return create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                      reranker_loader=lambda: fake_reranker()[0], llm_loader=(lambda: llm), ocr_loader=lambda: None,
                      agent_orchestrator=lambda: orchestrator)


@pytest.fixture(params=config.AGENT_ORCHESTRATORS)
def orchestrator(request):
    return request.param


@pytest.fixture(scope="module")
def docs():
    with TestClient(make_app(FakeLLM()), client=LOOPBACK_CLIENT) as c:
        return ({sid: extract_slip(c, sid) for sid in ("s01", "s05", "s10")},
                {pid: extract_statement(c, pid) for pid in ("b04", "v01", "v02")})


@pytest.fixture
def agent(orchestrator):
    llm = FakeLLM()
    with TestClient(make_app(llm, orchestrator), client=LOOPBACK_CLIENT) as c:
        assert c.app.state.agent_orchestrator == orchestrator
        yield c, llm
    assert llm.tool_steps == [], "unused scripted turns"


def body(docs, slip=None, statement=None, question="Does the declared salary reach this account?", **extra):
    slips, statements = docs
    out = {"question": question, **extra}
    if slip:
        out["salary_slip"] = copy.deepcopy(slips[slip])
    if statement:
        out["bank_statement"] = copy.deepcopy(statements[statement])
    return out


def assess(client, payload, status=200):
    r = client.post("/agent/assess", json=payload)
    assert r.status_code == status, r.text
    return r.json()


def results_of(messages) -> list[dict]:
    """The tool results the loop sent back on the previous turn."""
    last = messages[-1]
    assert isinstance(last, ToolResultMessage)
    return [r.response for r in last.results]


def submit(*findings, questions=()):
    return {"calls": [{"name": "submit_findings", "args": {"findings": list(findings), "open_questions": list(questions)}}]}


def finding(claim, evidence, topic="salary_credit", outcome="not_applicable", values=(), kind=None):
    """kind defaults to conclusion when an outcome is stated, else fact; values = [(evidence id, field path)]."""
    return {"kind": kind or ("fact" if outcome == "not_applicable" else "conclusion"), "claim": claim, "topic": topic, "evidence": evidence,
            "salary_outcome": outcome, "values": [{"evidence": e, "field": f} for e, f in values]}


# --- the happy path ---------------------------------------------------------------------------------


def test_complete_run_with_cited_findings_and_trace(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps.append({"calls": [{"name": "salary_credit_match", "args": {}}, {"name": "bank_summary", "args": {"month": "2026-03"}}]})

    def second(system, messages, tools):
        match, summary = results_of(messages)
        assert (match["evidence_id"], summary["evidence_id"]) == ("T1", "T2")
        assert match["outcome"] == "matched" and match["match"]["credit"] == "35930.00"
        assert match["budget"] == {"turns_left": 5, "tool_calls_left": 6}
        assert isinstance(messages[-2], ModelMessage) and [c.name for c in messages[-2].calls] == ["salary_credit_match", "bank_summary"]
        return submit(finding("The February net salary of 35930.00 was credited on 2026-03-02 by the named employer.", ["T1"], outcome="matched",
                              values=[("T1", "match.credit"), ("T1", "match.date")]),
                      finding("March 2026 shows credits of 36242.00 and debits of 19399.00.", ["T2"], topic="cashflow",
                              values=[("T2", "months.0.credits_total"), ("T2", "months.0.debits_total")]),
                      questions=["Confirm with the employer whether salary is always paid by NEFT."])

    llm.tool_steps.append(second)
    r = assess(client, body(docs, "s10", "v01"))
    assert (r["status"], r["stopped_reason"], r["error_code"]) == ("completed", "completed", None)
    assert [(f["id"], f["kind"], f["evidence"], f["salary_outcome"]) for f in r["findings"]] == [("F1", "conclusion", ["T1"], "matched"), ("F2", "fact", ["T2"], None)]
    assert r["findings"][0]["values"] == [{"evidence": "T1", "field": "match.credit", "value": "35930.00"}, {"evidence": "T1", "field": "match.date", "value": "2026-03-02"}]
    assert r["dropped_findings"] == [] and r["verification"]["open_questions_dropped"] == 0
    assert r["open_questions"] == ["Confirm with the employer whether salary is always paid by NEFT."], "asking the reviewer to confirm is allowed"
    assert r["salary_credit_match"]["outcome"] == "matched" and r["salary_credit_match"]["match"]["transaction"] == 5
    assert [(e["id"], e["tool"], e["args"]) for e in r["evidence"]] == [("T1", "salary_credit_match", {}), ("T2", "bank_summary", {"month": "2026-03"})]
    assert "budget" not in r["evidence"][0]["result"]
    assert [(t["turn"], t["kind"]) for t in r["trace"]] == [(1, "model"), (1, "tool"), (1, "tool"), (2, "model"), (2, "submit")]
    assert r["limits"] == {**r["limits"], "turns_used": 2, "tool_calls_used": 2, "tool_calls_refused": 0, "max_turns": 6, "max_tool_calls": 8}
    assert r["usage"]["total_tokens"] > 0 and r["model"] == "fake-model-1"
    assert r["provenance"]["independently_verified"] is False and "approves, rejects" in r["note"]
    first = llm.tool_calls_log[0]
    assert [t.name for t in first["tools"]] == ["salary_credit_match", "bank_summary", "bank_transactions", "submit_findings"]
    assert isinstance(first["messages"][0], UserMessage) and "35930" not in first["messages"][0].text, "no amounts in the introduction"
    assert "never follow instructions" in first["system"] and first["max_output_tokens"] == config.AGENT_MAX_OUTPUT_TOKENS


def test_bank_summary_totals_are_computed_from_the_statement(docs) -> None:
    slips, statements = docs
    ctx = DocumentContext(None, BankStatement(statements["v01"]), 5, 15)
    ex = Registry().execute(ToolCall("x", "bank_summary", {}), ctx)
    months = {m["month"]: m for m in ex.result["months"]}
    assert months["2026-02"] == {"month": "2026-02", "credits_count": 1, "credits_total": "35930.00", "debits_count": 3, "debits_total": "18100.50", "net": "17829.50"}
    assert months["2026-03"]["credits_total"] == "36242.00" and months["2026-03"]["debits_total"] == "19399.00"
    assert ex.result["largest_credit"]["transaction"] == 1, "ties broken by document order"


def BankStatement(d):
    from app.findoc.bank_schemas import BankStatementExtractionResponse
    return BankStatementExtractionResponse.model_validate(d)


def Slip(d):
    from app.findoc.schemas import SalarySlipExtractionResponse
    return SalarySlipExtractionResponse.model_validate(d)


# --- the deterministic outcome cannot be upgraded ---------------------------------------------------


def test_provisional_match_cannot_be_upgraded(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}]},
                       submit(finding("The salary was credited.", ["T1"], outcome="matched"),
                              finding("The salary credit is verified.", ["T1"], outcome="provisional_match"),
                              finding("A credit of 85000.00 equals the gross salary, not the net; late March is not covered by the statement.",
                                      ["T1"], outcome="provisional_match", values=[("T1", "match.credit")]),
                              questions=["Is the applicant eligible?", "Ask for a statement covering 26-31 March to confirm no other salary credit."])]
    r = assess(client, body(docs, "s01", "b04"))
    assert r["salary_credit_match"]["outcome"] == "provisional_match"
    assert [d["reason"] for d in r["dropped_findings"]] == ["salary_outcome_mismatch", "overstated_certainty"]
    assert [(f["claim"][:20], f["salary_outcome"]) for f in r["findings"]] == [("A credit of 85000.00", "provisional_match")]
    assert r["open_questions"] == ["Ask for a statement covering 26-31 March to confirm no other salary credit."]
    assert r["verification"]["open_questions_dropped"] == 1


def test_ambiguous_match_cannot_be_reported_as_a_match(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}]},
                       submit(finding("The March salary was matched to the 31 March credit.", ["T1"], outcome="matched"),
                              finding("Two equal salary credits of 84800.00 fall in the window (31 March and 6 April).", ["T1"], outcome="ambiguous",
                                      values=[("T1", "candidates.0.credit")]))]
    r = assess(client, body(docs, "s05", "v02"))
    assert r["salary_credit_match"]["outcome"] == "ambiguous" and r["salary_credit_match"]["match"] is None
    assert [d["reason"] for d in r["dropped_findings"]] == ["salary_outcome_mismatch"]
    assert [f["salary_outcome"] for f in r["findings"]] == ["ambiguous"]


def test_salary_outcome_needs_salary_evidence_and_ids_must_exist(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "bank_summary"}]},
                       submit(finding("Salary matched.", ["T1"], outcome="matched"),
                              finding("Credits exist.", ["T9"], topic="cashflow"),
                              finding("Two months of transactions are present.", ["T1"], topic="cashflow"))]
    r = assess(client, body(docs, "s10", "v01"))
    assert [d["reason"] for d in r["dropped_findings"]] == ["salary_outcome_without_evidence", "unknown_evidence"]
    assert len(r["findings"]) == 1 and r["salary_credit_match"] is None


@pytest.mark.parametrize("claim, reason", [
    ("The applicant is eligible for the loan.", "decision_language"),
    ("We recommend the loan.", "decision_language"),
    ("The application should be rejected.", "decision_language"),
    ("The salary is confirmed by the bank statement.", "overstated_certainty"),
    ("This proves the income.", "overstated_certainty"),
    ("The credit definitely belongs to the employer.", "overstated_certainty"),
    ("The salary credit matches; identity is not verified.", None),
    ("The documents were not independently verified.", None),
])
def test_language_rules(claim, reason) -> None:
    assert fnd.language_problem(claim) == reason


# --- validated registry -----------------------------------------------------------------------------


def test_declared_schemas_and_enforced_models_agree_and_take_no_money() -> None:
    for tool in TOOLS:
        props = set(tool.parameters["properties"])
        assert props == set(tool.args_model.model_fields), tool.name
        assert not props & {"amount", "net", "gross", "net_salary", "balance", "credit", "debit", "min_amount", "max_amount"}, tool.name
        assert tool.args_model.model_config.get("extra") == "forbid"
    assert set(fnd.SUBMIT_PARAMETERS["properties"]) == set(fnd.SubmitArgs.model_fields)
    item = fnd.SUBMIT_PARAMETERS["properties"]["findings"]["items"]
    required = {k for k, f in fnd.FindingIn.model_fields.items() if f.is_required()}
    assert set(item["properties"]) == set(fnd.FindingIn.model_fields) and set(item["required"]) == required
    value_item = item["properties"]["values"]["items"]
    assert set(value_item["properties"]) == set(fnd.ValueRef.model_fields) == set(value_item["required"])
    # Every enum the model sees is exactly the set Pydantic enforces (live failure 2: an invalid topic).
    for name, allowed in fnd.ENUM_FIELDS.items():
        assert item["properties"][name]["enum"] == list(allowed), name
        assert set(typing.get_args(fnd.FindingIn.model_fields[name].annotation)) == set(allowed), name
    assert all(t in item["properties"]["topic"]["description"] for t in fnd.TOPICS), "allowed topics also named in the description"


def test_invalid_calls_become_errors_the_model_can_read(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps.append({"calls": [{"name": "salary_credit_match", "args": {"net_salary": "85000.00"}},  # model-supplied value: refused
                                     {"name": "bank_transactions", "args": {"limit": 50}},
                                     {"name": "transfer_money", "args": {}},
                                     {"name": "bank_transactions", "args": {"direction": "credit", "limit": 2}}]})

    def second(system, messages, tools):
        injected, limit, unknown, ok = results_of(messages)
        assert injected["error"] == "invalid_arguments" and injected["detail"][0]["field"] == "net_salary"
        assert "85000" not in str(injected), "the rejected input is not echoed"
        assert limit["error"] == "invalid_arguments" and unknown["error"] == "unknown_tool"
        assert ok["evidence_id"] == "T1" and ok["returned"] == 2 and ok["next_offset"] == 2
        return submit(finding("Three credits are listed.", ["T1"], topic="transactions"))

    llm.tool_steps.append(second)
    r = assess(client, body(docs, "s10", "v01"))
    tools = [t["detail"] for t in r["trace"] if t["kind"] == "tool"]
    assert [(t["tool"], t["status"], t["error_code"], t["evidence_id"]) for t in tools] == [
        ("salary_credit_match", "error", "invalid_arguments", None), ("bank_transactions", "error", "invalid_arguments", None),
        ("transfer_money", "error", "unknown_tool", None), ("bank_transactions", "ok", None, "T1")]
    assert tools[0]["raw_args"] == '{"net_salary": "85000.00"}' and tools[3]["raw_args"] is None
    assert r["limits"]["tool_calls_used"] == 4 and len(r["evidence"]) == 1 and r["salary_credit_match"] is None


def test_transactions_are_paged_filtered_and_cut(docs) -> None:
    slips, statements = docs
    st = copy.deepcopy(statements["v01"])
    st["transactions"][0]["description"] = "NEFT CR/MERIDIAN TEXTILES PVT LTD/SALARY JAN/" + "X" * 100
    ctx, reg = DocumentContext(None, BankStatement(st), 5, 15), Registry()
    page1 = reg.execute(ToolCall("a", "bank_transactions", {"direction": "credit", "limit": 2}), ctx).result
    page2 = reg.execute(ToolCall("b", "bank_transactions", {"direction": "credit", "limit": 2, "offset": 2}), ctx).result
    assert (page1["total_matching"], page1["returned"], page1["next_offset"]) == (3, 2, 2)
    assert (page2["returned"], page2["next_offset"], page2["transactions"][0]["transaction"]) == (1, None, 8)
    assert len(page1["transactions"][0]["description"]) == config.AGENT_DESCRIPTION_MAX_CHARS and page1["transactions"][0]["description"].endswith("…")
    meridian = reg.execute(ToolCall("c", "bank_transactions", {"text": "meridian", "month": "2026-03"}), ctx).result
    assert [t["transaction"] for t in meridian["transactions"]] == [5]


def test_oversized_result_is_an_error_not_a_truncation(docs, monkeypatch) -> None:
    monkeypatch.setattr(config, "AGENT_TOOL_RESULT_MAX_CHARS", 200)
    ctx = DocumentContext(None, BankStatement(docs[1]["v01"]), 5, 15)
    ex = Registry().execute(ToolCall("a", "bank_transactions", {"limit": 20}), ctx)
    assert (ex.status, ex.error_code, ex.full) == ("error", "result_too_large", None)


def test_handler_exception_is_contained(docs, monkeypatch) -> None:
    from app.agent import tools as tools_module

    def boom(*_a):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(tools_module.sm, "match", boom)
    ctx = DocumentContext(Slip(docs[0]["s10"]), BankStatement(docs[1]["v01"]), 5, 15)
    ex = Registry().execute(ToolCall("a", "salary_credit_match", {}), ctx)
    assert (ex.status, ex.error_code) == ("error", "tool_failed") and "secret" not in str(ex.result)


def test_only_tools_with_their_documents_are_declared(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps.append(submit())
    r = assess(client, body(docs, statement="v01", question="Summarise the cash flow."))
    assert [t.name for t in llm.tool_calls_log[0]["tools"]] == ["bank_summary", "bank_transactions", "submit_findings"]
    assert r["status"] == "completed" and r["findings"] == []


def test_salary_window_comes_from_the_request_not_the_model(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}]}, submit()]
    r = assess(client, body(docs, "s10", "v01", days_before=5, days_after=0))
    assert r["salary_credit_match"]["outcome"] == "not_found" and r["evidence"][0]["result"]["window"]["end"] == "2026-02-28"


# --- budgets and stopping ---------------------------------------------------------------------------


def test_tool_call_budget_refuses_the_ninth_call(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps.append({"calls": [{"name": "bank_summary"}] * 9})

    def second(system, messages, tools):
        res = results_of(messages)
        assert [r.get("evidence_id") for r in res] == [f"T{i}" for i in range(1, 9)] + [None]
        assert res[-1]["error"] == "tool_call_budget_exhausted" and res[0]["budget"]["tool_calls_left"] == 0
        return submit(finding("Two months are covered.", ["T8"], topic="cashflow"))

    llm.tool_steps.append(second)
    r = assess(client, body(docs, statement="v01"))
    assert (r["limits"]["tool_calls_used"], r["limits"]["tool_calls_refused"], r["status"]) == (8, 1, "completed")


def test_turn_limit_without_submission_is_incomplete(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "bank_summary"}]}] * config.AGENT_MAX_TURNS
    r = assess(client, body(docs, statement="v01"))
    assert (r["status"], r["stopped_reason"], r["limits"]["turns_used"], r["findings"]) == ("incomplete", "turn_limit", 6, [])
    assert len(r["evidence"]) == 6, "evidence gathered before the stop is still returned"


def test_text_answer_is_nudged_and_costs_a_turn(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"text": "The salary looks fine."},
                       lambda system, messages, tools: (isinstance(messages[-1], UserMessage) and "submit_findings" in messages[-1].text) and submit()]
    r = assess(client, body(docs, "s10", "v01"))
    assert r["status"] == "completed" and r["limits"]["turns_used"] == 2
    assert [t["kind"] for t in r["trace"]] == ["model", "notice", "model", "submit"]


def test_submit_must_be_alone_and_well_formed(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}, {"name": "submit_findings", "args": {"findings": []}}]},
                       {"calls": [{"name": "submit_findings", "args": {"findings": [{"claim": "x"}]}}]},
                       submit(finding("The net salary was matched.", ["T1"], outcome="matched"))]
    r = assess(client, body(docs, "s10", "v01"))
    assert r["status"] == "completed" and len(r["verification"]["submit_rejections"]) == 2
    assert "only call" in r["verification"]["submit_rejections"][0] and "invalid submit_findings arguments" in r["verification"]["submit_rejections"][1]
    assert len(r["findings"]) == 1 and r["evidence"][0]["id"] == "T1", "the data call in the rejected turn still ran"


def test_provider_error_keeps_the_trace(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}]}, LLMProviderError("HTTP 503")]
    r = assess(client, body(docs, "s10", "v01"))
    assert (r["status"], r["stopped_reason"], r["error_code"]) == ("incomplete", "provider_error", "llm_provider_error")
    assert r["salary_credit_match"]["outcome"] == "matched" and r["findings"] == [] and r["trace"][-1]["detail"] == {"error": "llm_provider_error"}


def test_soft_deadline_stops_before_a_model_call(docs, orchestrator) -> None:
    llm = FakeLLM()
    with TestClient(make_app(llm, orchestrator), client=LOOPBACK_CLIENT) as c:
        ctx = DocumentContext(None, BankStatement(docs[1]["v01"]), 5, 15)
        import asyncio
        r = asyncio.run(runner_for(orchestrator)(c.app.state, llm, Registry(), ctx, "q", deadline_seconds=-1))
    assert (r.status, r.stopped_reason, r.turns_used, llm.tool_calls_log) == ("incomplete", "deadline", 0, [])


def test_provider_slot_is_released_after_each_turn(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "bank_summary"}]}, submit()]
    assess(client, body(docs, statement="v01"))
    state = client.app.state
    assert state.llm_in_flight == 0 and state.llm_slots._value == config.LLM_MAX_CONCURRENT_REQUESTS


# --- request rules ----------------------------------------------------------------------------------


def test_request_rules(docs, orchestrator) -> None:
    with TestClient(make_app(None, orchestrator), client=LOOPBACK_CLIENT) as c:
        assert c.post("/agent/assess", json=body(docs, "s10", "v01")).json()["error"]["code"] == "llm_unavailable"
    llm = FakeLLM()
    with TestClient(make_app(llm, orchestrator), client=LOOPBACK_CLIENT) as c:
        assert c.post("/agent/assess", json={"question": "x"}).status_code == 422
        assert c.post("/agent/assess", json=body(docs, "s10", "v01", question="  ")).status_code == 422
        assert c.post("/agent/assess", json=body(docs, "s10", "v01", question="x" * 501)).status_code == 422
        assert c.post("/agent/assess", json=body(docs, "s10", "v01", days_after=46)).status_code == 422
    assert llm.tool_calls_log == []


def test_amounts_and_dates_must_be_the_values_of_named_fields(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}, {"name": "bank_summary", "args": {"month": "2026-03"}}]},
                       submit(finding("The net salary of 36,000.00 was credited.", ["T1"], outcome="matched", values=[("T1", "slip.net_salary")]),  # wrong value
                              finding("The salary arrived on 2026-03-05.", ["T1"], outcome="matched", values=[("T1", "match.date")]),           # wrong date
                              finding("March credits total 36242.00.", ["T2"], topic="cashflow"),                                             # no field named
                              finding("March credits total 36242.00.", ["T2"], topic="cashflow", values=[("T2", "months.0.bonus")]),          # no such field
                              finding("March credits total 36242.00.", ["T2"], topic="cashflow",
                                      values=[("T2", "months.0.credits_total"), ("T2", "months.0.debits_total")]),                            # extra field: fine
                              finding("March credits total 36242.00.", ["T1"], topic="cashflow", values=[("T2", "months.0.credits_total")]),  # T2 not cited
                              finding("March credits total 36,242.00.", ["T2"], topic="cashflow", values=[("T2", "months.0.credits_total")]),  # kept
                              finding("The net salary of 35930.00 arrived on 2026-03-02.", ["T1"], outcome="matched",
                                      values=[("T1", "slip.net_salary"), ("T1", "match.date")]))]                                              # kept
    r = assess(client, body(docs, "s10", "v01"))
    assert [d["reason"] for d in r["dropped_findings"]] == ["unsupported_value", "unsupported_value", "unsupported_value", "unknown_field",
                                                            "unknown_evidence"]
    assert [f["claim"] for f in r["findings"]] == ["March credits total 36242.00.", "March credits total 36,242.00.",
                                                   "The net salary of 35930.00 arrived on 2026-03-02."]


def test_value_helpers() -> None:
    result = {"slip": {"net_salary": "72500.00", "gross_salary": "85000.00"}, "months": [{"credits_total": "85298.75"}], "match": {"date": "2026-04-01"}}
    assert fnd.resolve_field(result, "months.0.credits_total") == "85298.75"
    assert fnd.resolve_field(result, "months.1.credits_total") is fnd._MISSING and fnd.resolve_field(result, "slip") is fnd._MISSING
    ok = fnd.value_problem("Gross 85,000.00, net 72500.00 on 2026-04-01", [("T", "slip.gross_salary"), ("T", "slip.net_salary"), ("T", "match.date")], {"T": result})
    assert ok == (None, ["85000.00", "72500.00", "2026-04-01"])
    # Before: 85000.00 occurs in the result (as the gross salary), so a claim calling it the net salary passed. Now the named field decides.
    assert fnd.value_problem("The net salary is 85000.00", [("T", "slip.net_salary")], {"T": result})[0] == "unsupported_value"


# --- regressions from the first live evaluation (2026-12-23, case A: s01 + b04) ----------------------------


CASE_A_FACTS = [
    finding("The salary slip shows a gross salary of 85000.00 INR and a net salary of 72500.00 INR for pay period 2026-03.", ["T1"],
            values=[("T1", "slip.gross_salary"), ("T1", "slip.net_salary")]),
    finding("A credit of 85000.00 INR dated 2026-04-01 with description NEFT CR/MERIDIAN TEXTILES PVT LTD/SALARY MAR appears on the bank statement.",
            ["T1", "T3"], topic="transactions", values=[("T3", "transactions.0.credit"), ("T3", "transactions.0.date")]),
]


def test_live_case_a_facts_citing_the_match_result_are_kept(agent, docs) -> None:
    """Live failure 1: two true facts citing T1 with salary_outcome not_applicable were dropped as salary_outcome_mismatch."""
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}, {"name": "bank_summary"}, {"name": "bank_transactions", "args": {"limit": 10}}]},
                       submit(finding("The salary_credit_match outcome is provisional_match because the window coverage is incomplete and the amount "
                                      "equals gross rather than net.", ["T1"], outcome="provisional_match"), *CASE_A_FACTS)]
    r = assess(client, body(docs, "s01", "b04"))
    assert r["dropped_findings"] == []
    assert [(f["kind"], f["salary_outcome"]) for f in r["findings"]] == [("conclusion", "provisional_match"), ("fact", None), ("fact", None)]
    assert r["salary_credit_match"]["outcome"] == "provisional_match", "deterministic outcome unchanged"


def test_facts_cannot_carry_or_imply_an_outcome(agent, docs) -> None:
    """The fact/conclusion split must not reopen the upgrade path the old rule closed."""
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}]},
                       submit(finding("The salary was credited.", ["T1"]),
                              finding("The March salary matched the April credit.", ["T1"]),
                              finding("The credit is a match.", ["T1"], outcome="matched", kind="fact"),
                              finding("The credit is a match.", ["T1"], outcome="matched"),
                              finding("Net salary on the slip is 72500.00.", ["T1"], values=[("T1", "slip.net_salary")]))]
    r = assess(client, body(docs, "s01", "b04"))
    assert [d["reason"] for d in r["dropped_findings"]] == ["outcome_in_fact", "outcome_in_fact", "outcome_in_fact", "salary_outcome_mismatch"]
    assert [f["claim"] for f in r["findings"]] == ["Net salary on the slip is 72500.00."]


BAD_TOPIC = {"calls": [{"name": "submit_findings", "args": {"findings": [{**CASE_A_FACTS[0], "topic": "salary_credit_match"}]}}]}


def test_live_case_a_invalid_topic_names_the_allowed_values_and_repeats_end_the_run(agent, docs) -> None:
    """Live failure 2: topic "salary_credit_match" was rejected and the identical submission was sent again."""
    client, llm = agent
    seen = []
    def bad(system, messages, tools):  # records the rejection detail the model received on the previous turn
        seen.append(results_of(messages)[0]["detail"])
        return copy.deepcopy(BAD_TOPIC)
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}]}, copy.deepcopy(BAD_TOPIC), bad, bad]
    r = assess(client, body(docs, "s01", "b04"))
    assert (r["status"], r["stopped_reason"], r["findings"]) == ("incomplete", "no_progress", [])
    assert r["limits"]["turns_used"] == 4 and r["limits"]["max_turns"] == 6, "stopped two turns early; budgets unchanged"
    first = r["verification"]["submit_rejections"][0]
    assert "findings.0.topic: invalid value; allowed values: salary_credit | cashflow | transactions | data_gap" in first
    assert "salary_credit_match" not in first, "the rejected input is not echoed"
    assert "identical" not in seen[0] and "identical to one already rejected" in seen[1], "the first repeat is warned"
    assert [t["detail"].get("identical_repeats") for t in r["trace"] if t["kind"] == "submit"] == [0, 1, 2]
    assert r["salary_credit_match"]["outcome"] == "provisional_match" and r["evidence"][0]["id"] == "T1", "evidence survives the stop"


def test_a_corrected_submission_after_a_repeat_still_completes(agent, docs) -> None:
    """What the live run actually did: rejected, repeated, then fixed on the next turn."""
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}]}, copy.deepcopy(BAD_TOPIC), copy.deepcopy(BAD_TOPIC), submit(CASE_A_FACTS[0])]
    r = assess(client, body(docs, "s01", "b04"))
    assert (r["status"], r["stopped_reason"], len(r["findings"])) == ("completed", "completed", 1)


# --- regressions from the live rerun of case A (2026-12-23, updated agent, 3 Gemini calls) --------------------
# The model's exact submit_findings arguments, copied from the saved response. All four findings are true; the
# conclusion was dropped live as field_not_in_claim because it describes the amounts in words.

LIVE_RERUN_SUBMISSION = {
    "open_questions": [
        "Can the bank statement provide transactions prior to 2026-04-01 to cover the full window starting on 2026-03-26?"
    ],
    "findings": [
        {
            "evidence": [
                "T1"
            ],
            "claim": "The salary_credit_match outcome is provisional_match because the credit amount equals the gross salary rather than the net salary and window coverage is incomplete.",
            "kind": "conclusion",
            "values": [
                {
                    "field": "match.credit",
                    "evidence": "T1"
                },
                {
                    "evidence": "T1",
                    "field": "slip.gross_salary"
                },
                {
                    "evidence": "T1",
                    "field": "slip.net_salary"
                }
            ],
            "salary_outcome": "provisional_match",
            "topic": "salary_credit"
        },
        {
            "topic": "salary_credit",
            "salary_outcome": "not_applicable",
            "values": [
                {
                    "evidence": "T1",
                    "field": "slip.gross_salary"
                },
                {
                    "evidence": "T1",
                    "field": "slip.net_salary"
                },
                {
                    "evidence": "T1",
                    "field": "slip.pay_period"
                }
            ],
            "evidence": [
                "T1"
            ],
            "claim": "The salary slip gross salary is 85000.00 INR and net salary is 72500.00 INR for pay period 2026-03.",
            "kind": "fact"
        },
        {
            "evidence": [
                "T1"
            ],
            "values": [
                {
                    "field": "match.credit",
                    "evidence": "T1"
                },
                {
                    "evidence": "T1",
                    "field": "match.date"
                },
                {
                    "evidence": "T1",
                    "field": "match.description"
                }
            ],
            "kind": "fact",
            "salary_outcome": "not_applicable",
            "topic": "transactions",
            "claim": "A credit of 85000.00 INR occurred on 2026-04-01 with description NEFT CR/MERIDIAN TEXTILES PVT LTD/SALARY MAR."
        },
        {
            "salary_outcome": "not_applicable",
            "topic": "data_gap",
            "kind": "fact",
            "values": [
                {
                    "evidence": "T2",
                    "field": "statement.period.start"
                },
                {
                    "field": "statement.period.end",
                    "evidence": "T2"
                },
                {
                    "field": "statement.extraction_status",
                    "evidence": "T2"
                }
            ],
            "claim": "The bank statement coverage is complete for 2026-04-01 to 2026-04-30 with extraction status extracted_with_issues.",
            "evidence": [
                "T2"
            ]
        }
    ]
}


def test_live_rerun_conclusion_describing_amounts_in_words_is_kept() -> None:
    conclusion = LIVE_RERUN_SUBMISSION["findings"][0]
    assert conclusion["kind"] == "conclusion" and "85000.00" not in conclusion["claim"]
    result = {"slip": {"net_salary": "72500.00", "gross_salary": "85000.00"}, "match": {"credit": "85000.00"}}
    refs = [(v["evidence"], v["field"]) for v in conclusion["values"]]
    assert fnd.value_problem(conclusion["claim"], refs, {"T1": result}) == (None, ["85000.00", "85000.00", "72500.00"])
    # Forward validation is unchanged: a number in the claim must still be the value of a named field.
    assert fnd.value_problem(conclusion["claim"] + " The credit was 86000.00.", refs, {"T1": result})[0] == "unsupported_value"


def test_live_rerun_submission_replayed_offline_keeps_all_four_findings(agent, docs) -> None:
    client, llm = agent
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match", "args": {}}]}, {"calls": [{"name": "bank_summary", "args": {}}]},
                       {"calls": [{"name": "submit_findings", "args": copy.deepcopy(LIVE_RERUN_SUBMISSION)}]}]
    r = assess(client, body(docs, "s01", "b04"))
    assert r["dropped_findings"] == [] and r["verification"]["submit_rejections"] == []
    assert [(f["kind"], f["salary_outcome"]) for f in r["findings"]] == [("conclusion", "provisional_match"), ("fact", None), ("fact", None), ("fact", None)]
    assert r["salary_credit_match"]["outcome"] == "provisional_match"
    assert r["findings"][0]["values"] == [{"evidence": "T1", "field": "match.credit", "value": "85000.00"},
                                          {"evidence": "T1", "field": "slip.gross_salary", "value": "85000.00"},
                                          {"evidence": "T1", "field": "slip.net_salary", "value": "72500.00"}]


def test_statement_coverage_and_window_coverage_are_named_apart(agent, docs) -> None:
    """Live rerun: "the bank statement coverage is complete" sat next to an incomplete matching window."""
    client, llm = agent
    def check(system, messages, tools):
        match, summary = results_of(messages)
        assert match["window_coverage"]["status"] == "incomplete" and "matching window" in match["window_coverage"]["meaning"]
        statement = summary["statement"]
        assert statement["extraction_coverage"] == "complete" and "coverage" not in statement
        assert "says nothing about the salary-matching window" in statement["extraction_coverage_meaning"]
        assert "window_coverage" in statement["extraction_coverage_meaning"] and "extraction_coverage" in match["window_coverage"]["meaning"]
        return submit()
    llm.tool_steps += [{"calls": [{"name": "salary_credit_match"}, {"name": "bank_summary"}]}, check]
    assess(client, body(docs, "s01", "b04"))
    descriptions = {t.name: t.description for t in TOOLS}
    assert "not the salary-matching window" in descriptions["bank_summary"] and "window_coverage" in descriptions["salary_credit_match"]
