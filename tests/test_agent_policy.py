"""policy_lookup and requirement findings (agent + RAG), offline.

The policy source is a fake over the REAL corpus text (data/synthetic/corpus/*.txt, one passage per section,
ranked by word overlap), so quotes, headings and section numbers are those of the committed policy. The real
source (embedding + PostgreSQL, corpus scoping by sha256) is covered by tests/test_agent_policy_db.py.

What these tests pin, besides the rules: a requirement whose quote exists in the passage is KEPT even when its
claim misreads the quote. The server checks that the text exists, not that it was understood; the response says
so with interpretation "not_verified"."""

import re
import threading
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config
from app.agent import findings as fnd
from app.agent.policy import PolicyChunk, PolicyHits, PolicyLookup, PolicyUnavailableError
from app.agent.tools import DocumentContext, Registry
from app.llm import ToolCall
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_llm import FakeLLM
from tests.test_agent import BankStatement, Slip, body, docs, finding, make_app, results_of, submit  # noqa: F401 (docs is a fixture)
from tests.test_agent_parity import without_timings

CORPUS_TXT = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "corpus"
WORD = re.compile(r"[a-z]+")


def corpus_passages() -> list[PolicyChunk]:
    out = []
    for doc_no, path in enumerate(sorted(CORPUS_TXT.glob("*.txt")), start=1):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = lines[0].lstrip("# ").strip()
        doc_id = uuid.UUID(int=doc_no)
        sections = [(i, ln[3:].strip()) for i, ln in enumerate(lines) if ln.startswith("## ")]
        for idx, (i, heading) in enumerate(sections):
            end = sections[idx + 1][0] if idx + 1 < len(sections) else len(lines)
            text = " ".join(ln.strip() for ln in lines[i + 1:end] if ln.strip())
            out.append(PolicyChunk(uuid.UUID(int=doc_no * 100 + idx), doc_id, idx, path.stem + ".pdf", [title, heading], 1, 1, 0.0, text))
    return out


class FakePolicySource:
    """Deterministic: passages ranked by the number of distinct query words they contain, then corpus order."""

    def __init__(self, passages=None, error: PolicyUnavailableError | None = None) -> None:
        self.passages = passages if passages is not None else corpus_passages()
        self.error, self.calls, self.threads = error, [], []

    def search(self, query: str, top_k: int) -> PolicyHits:
        self.calls.append((query, top_k))
        self.threads.append(threading.current_thread().name)
        if self.error:
            raise self.error
        words = set(WORD.findall(query.lower()))
        scored = sorted(((len(words & set(WORD.findall((" ".join(p.headings) + " " + p.text).lower()))), -n, p)
                         for n, p in enumerate(self.passages)), key=lambda t: (t[0], t[1]), reverse=True)
        hits = [PolicyChunk(**{**vars(p), "score": round(0.5 + s / 100, 4)}) for s, _, p in scored[:top_k]]
        return PolicyHits(hits, 8, 8, len(self.passages), len(words))


PASSAGES = corpus_passages()
SALARIED = next(p for p in PASSAGES if p.headings[-1] == "2.2 Salaried Income Documentation")
RENTAL = next(p for p in PASSAGES if p.headings[-1] == "2.4 Rental Income Treatment")
QUERY = "salaried income documentation bank statements salary credits payslips"


def requirement(claim, evidence, quote, **extra):
    return {"kind": "requirement", "claim": claim, "topic": "policy", "evidence": evidence, "salary_outcome": "not_applicable", "quote": quote, **extra}


@pytest.fixture
def policy_agent(orchestrator):
    llm, source = FakeLLM(), FakePolicySource()
    with TestClient(make_app(llm, orchestrator), client=LOOPBACK_CLIENT) as c:
        assert c.app.state.policy_source is None, "no database: no policy source"
        c.app.state.policy_source = source
        yield c, llm, source
    assert llm.tool_steps == [], "unused scripted turns"


@pytest.fixture(params=config.AGENT_ORCHESTRATORS)
def orchestrator(request):
    return request.param


def assess(client, payload):
    r = client.post("/agent/assess", json=payload)
    assert r.status_code == 200, r.text
    return r.json()


# --- the execution example of the proposal ------------------------------------------------------------


EXAMPLE_FINDINGS = (
    finding("The February net salary of 35930.00 was credited on 2026-03-02 by the named employer.", ["T1"], outcome="matched",
            values=[("T1", "match.credit"), ("T1", "match.date")]),
    finding("The slip's net salary is 35930.00.", ["T1"], values=[("T1", "slip.net_salary")]),
    requirement("Policy 2.2 asks for bank statements for the same three months showing the salary credits.", ["P1"],
                "bank statements for the same three months showing the salary credits"),
    requirement("Net monthly income is the average of the three salary credits seen in the bank statements, not the payslip figure.", ["P1"],
                "Net monthly income is the average of the three salary credits as seen in the bank statements, not the figure printed on the payslip"),
    requirement("The applicant meets the salaried income requirement.", ["P1", "T1"], "A salaried applicant must provide the three most recent monthly payslips"),
    requirement("Policy 2.2 requires six months of statements.", ["P1"], "six months of bank statements showing salary"),
)


def example_script(llm):
    llm.tool_steps.append({"calls": [{"name": "salary_credit_match", "args": {}}, {"name": "policy_lookup", "args": {"query": QUERY}}]})

    def second(system, messages, tools):
        match, policy = results_of(messages)
        assert match["evidence_id"] == "T1" and "evidence_id" not in policy
        assert [c["evidence_id"] for c in policy["chunks"]] == ["P1", "P2", "P3"]
        assert policy["chunks"][0]["section"] == "2.2 Salaried Income Documentation"
        assert policy["lookups_left"] == config.AGENT_POLICY_MAX_LOOKUPS - 1 and "uncalibrated" in policy["score_meaning"]
        assert policy["budget"] == {"turns_left": 5, "tool_calls_left": 6}, "a policy lookup is one data-tool call"
        return submit(*EXAMPLE_FINDINGS, questions=["The statement covers one salary month; section 2.2 asks for three. Is a third statement on file?"])

    llm.tool_steps.append(second)


def test_policy_requirements_kept_apart_from_applicant_facts(policy_agent, docs) -> None:
    client, llm, source = policy_agent
    example_script(llm)
    r = assess(client, body(docs, "s10", "v01", question="Does the salary reach the account, and what does the policy require for salaried income?"))

    assert (r["status"], r["stopped_reason"]) == ("completed", "completed")
    kept = [(f["id"], f["kind"], f["topic"], f["evidence"]) for f in r["findings"]]
    assert kept == [("F1", "conclusion", "salary_credit", ["T1"]), ("F2", "fact", "salary_credit", ["T1"]),
                    ("F3", "requirement", "policy", ["P1"]), ("F4", "requirement", "policy", ["P1"])]
    assert [(d["claim"][:28], d["reason"]) for d in r["dropped_findings"]] == [
        ("The applicant meets the sala", "mixed_evidence"), ("Policy 2.2 requires six mont", "quote_not_in_source")]

    f3 = r["findings"][2]
    assert (f3["quote_check"], f3["interpretation"], f3["salary_outcome"], f3["values"]) == ("found_in_source", "not_verified", None, [])
    assert f3["quote"] == "bank statements for the same three months showing the salary credits"
    assert f3["source"] == {"evidence": "P1", "document": {"id": str(SALARIED.document_id), "filename": "02_income_verification_standards.pdf"},
                            "section": "2.2 Salaried Income Documentation", "pages": {"start": 1, "end": 1},
                            "chunk_id": str(SALARIED.chunk_id), "chunk_index": SALARIED.chunk_index}
    assert all(f["quote"] is None and f["interpretation"] is None and f["source"] is None for f in r["findings"][:2]), "applicant findings carry no policy fields"

    policy_evidence = [e for e in r["evidence"] if e["id"].startswith("P")]
    assert [(e["id"], e["tool"], e["result"]["section"]) for e in policy_evidence][0] == ("P1", "policy_lookup", "2.2 Salaried Income Documentation")
    assert policy_evidence[0]["args"] == {"query": QUERY, "top_k": 3} and policy_evidence[0]["result"]["text"] == SALARIED.text
    tool_steps = [t["detail"] for t in r["trace"] if t["kind"] == "tool"]
    assert tool_steps[1]["tool"] == "policy_lookup" and tool_steps[1]["evidence_ids"] == ["P1", "P2", "P3"]
    assert tool_steps[1]["passages"][0] == {"evidence_id": "P1", "section": "2.2 Salaried Income Documentation", "score": policy_evidence[0]["result"]["score"]}
    assert tool_steps[1]["corpus"]["policy_documents_found"] == 8

    assert r["verification"]["requirements_kept"] == 2 and r["verification"]["policy_available"] is True
    assert (r["limits"]["policy_lookups_used"], r["limits"]["max_policy_lookups"]) == (1, config.AGENT_POLICY_MAX_LOOKUPS)
    assert r["open_questions"] == ["The statement covers one salary month; section 2.2 asks for three. Is a third statement on file?"]
    assert r["salary_credit_match"]["outcome"] == "matched", "the deterministic block is unchanged"
    assert "not checked" in r["note"] and "approves, rejects" in r["note"]

    first = llm.tool_calls_log[0]
    assert [t.name for t in first["tools"]] == ["salary_credit_match", "bank_summary", "bank_transactions", "policy_lookup", "submit_findings"]
    assert "policy_lookup" in first["messages"][0].text and "Never compare the applicant" in first["system"]
    assert source.calls == [(QUERY, 3)]
    assert source.threads[0].startswith("AnyIO worker thread"), "the blocking lookup ran in a worker thread, not on the event loop"


def test_without_a_policy_source_the_tool_is_not_offered(orchestrator, docs) -> None:
    llm = FakeLLM()
    llm.tool_steps += [{"calls": [{"name": "policy_lookup", "args": {"query": QUERY}}]}, submit()]
    with TestClient(make_app(llm, orchestrator), client=LOOPBACK_CLIENT) as c:
        r = assess(c, body(docs, "s10", "v01"))
    assert "policy_lookup" not in [t.name for t in llm.tool_calls_log[0]["tools"]]
    assert "lending policy" not in llm.tool_calls_log[0]["messages"][0].text
    tool = next(t["detail"] for t in r["trace"] if t["kind"] == "tool")
    assert (tool["status"], tool["error_code"]) == ("error", "document_not_provided"), "a call to an undeclared tool still fails safely"
    assert r["verification"]["policy_available"] is False and r["limits"]["policy_lookups_used"] == 0


def test_parity_of_the_policy_example(docs) -> None:
    runs = {}
    for name in config.AGENT_ORCHESTRATORS:
        llm, source = FakeLLM(), FakePolicySource()
        example_script(llm)
        with TestClient(make_app(llm, name), client=LOOPBACK_CLIENT) as c:
            c.app.state.policy_source = source
            runs[name] = (assess(c, body(docs, "s10", "v01")), llm.tool_calls_log)
    (manual, mlog), (lg, glog) = runs["manual"], runs["langgraph"]
    assert without_timings(lg) == without_timings(manual)
    assert glog == mlog


# --- the tool: budget, ids, errors, bounds --------------------------------------------------------------


def test_lookup_budget_repeated_chunks_and_source_errors(policy_agent, docs) -> None:
    client, llm, source = policy_agent
    llm.tool_steps.append({"calls": [{"name": "policy_lookup", "args": {"query": QUERY, "top_k": 2}},
                                     {"name": "bank_summary"},
                                     {"name": "policy_lookup", "args": {"query": "rental income lease rent credits", "top_k": 1}},
                                     {"name": "policy_lookup", "args": {"query": QUERY, "top_k": 1}},
                                     {"name": "policy_lookup", "args": {"query": QUERY}}]})
    llm.tool_steps.append(submit())
    r = assess(client, body(docs, None, "v01"))
    tools = [t["detail"] for t in r["trace"] if t["kind"] == "tool"]
    assert [(t["tool"], t["status"], t["error_code"]) for t in tools] == [
        ("policy_lookup", "ok", None), ("bank_summary", "ok", None), ("policy_lookup", "ok", None), ("policy_lookup", "ok", None),
        ("policy_lookup", "error", "policy_lookup_limit")]
    assert [tools[0]["evidence_ids"], tools[1]["evidence_id"], tools[2]["evidence_ids"], tools[3]["evidence_ids"]] == [["P1", "P2"], "T1", ["P3"], ["P1"]]
    assert [e["id"] for e in r["evidence"]] == ["P1", "P2", "T1", "P3"], "the repeated chunk keeps P1, no duplicate evidence"
    assert r["limits"]["tool_calls_used"] == 5 and r["limits"]["policy_lookups_used"] == 3
    assert len(source.calls) == 3, "the refused lookup never reached the source"


@pytest.mark.parametrize("code", ["policy_corpus_unavailable", "policy_lookup_busy", "policy_lookup_unavailable"])
def test_source_failures_are_tool_errors(code, docs) -> None:
    ctx = DocumentContext(None, BankStatement(docs[1]["v01"]), 5, 15, PolicyLookup(FakePolicySource(error=PolicyUnavailableError(code, "detail"))))
    ex = Registry().execute(ToolCall("a", "policy_lookup", {"query": QUERY}), ctx)
    assert (ex.status, ex.error_code, ex.result) == ("error", code, {"error": code, "detail": "detail"})
    assert ctx.policy.errors == [code] and ctx.policy.calls == 1


@pytest.mark.parametrize("args", [{"query": "ab"}, {"query": "x" * 201}, {"query": QUERY, "top_k": 6}, {"query": QUERY, "top_k": 0},
                                  {"top_k": 2}, {"query": QUERY, "document_ids": ["x"]}])
def test_invalid_lookup_arguments(args) -> None:
    source = FakePolicySource()
    ex = Registry().execute(ToolCall("a", "policy_lookup", args), DocumentContext(None, None, 5, 15, PolicyLookup(source)))
    assert (ex.status, ex.error_code) == ("error", "invalid_arguments") and source.calls == []


def test_long_passages_are_cut_and_five_fit_the_result_limit() -> None:
    long = [PolicyChunk(uuid.UUID(int=i), uuid.UUID(int=1), i, "x.pdf", ["T", f"9.{i} Long"], 1, 2, 0.0, ("salaried income " * 200) + "TAIL")
            for i in range(5)]
    ex = Registry().execute(ToolCall("a", "policy_lookup", {"query": "salaried income", "top_k": 5}),
                            DocumentContext(None, None, 5, 15, PolicyLookup(FakePolicySource(long))))
    assert ex.status == "ok" and len(ex.items) == 5
    assert all(len(c["text"]) == config.AGENT_POLICY_CHUNK_MAX_CHARS and c["text"].endswith("…") and c["text_truncated"] for c in ex.items)
    assert config.AGENT_TOOL_RESULT_MAX_CHARS < ex.result_chars <= config.AGENT_POLICY_RESULT_MAX_CHARS
    refs = {"P1": fnd.EvidenceRef("policy_lookup", None, ex.items[0])}
    v = fnd.validate(fnd.SubmitArgs(findings=[requirement("Text ends with a tail marker.", ["P1"], "salaried income salaried income TAIL")]), refs)
    assert v.dropped[0].reason == "quote_not_in_source", "quotes are checked against the text the model was shown"


# --- validation rules ------------------------------------------------------------------------------------


def refs():
    def passage(p):
        return {"section": p.headings[-1], "headings": p.headings, "text": p.text, "document": {"id": str(p.document_id), "filename": p.filename},
                "pages": {"start": 1, "end": 1}, "chunk_id": str(p.chunk_id), "chunk_index": p.chunk_index}
    return {"T1": fnd.EvidenceRef("salary_credit_match", "matched", {"slip": {"net_salary": "35930.00"}, "outcome": "matched"}),
            "T2": fnd.EvidenceRef("bank_summary", None, {"months": [{"credits_total": "36242.00"}]}),
            "P1": fnd.EvidenceRef("policy_lookup", None, passage(SALARIED)), "P2": fnd.EvidenceRef("policy_lookup", None, passage(RENTAL))}


def check(*findings, questions=()):
    return fnd.validate(fnd.SubmitArgs(findings=list(findings), open_questions=list(questions)), refs())


def reason(f):
    v = check(f)
    return v.dropped[0].reason if v.dropped else "kept"


RENT_QUOTE = "Rental income is counted at 70 percent of the amount shown in a registered lease agreement"


@pytest.mark.parametrize("f, expected", [
    (requirement("Rental income counts at 70 percent of the registered lease amount.", ["P2"], RENT_QUOTE), "kept"),
    (requirement("RENTAL income counts at 70 percent.", ["P2"], "  rental income is counted at 70   PERCENT  "), "kept"),
    (requirement("Section 2.4 counts rental income at 70 percent.", ["P2"], RENT_QUOTE), "kept"),  # 2.4 from the cited headings
    (requirement("Rental income counts at 75 percent.", ["P2"], RENT_QUOTE), "unsupported_policy_value"),
    (requirement("Section 2.7 counts rental income at 70 percent.", ["P2"], RENT_QUOTE), "unsupported_policy_value"),
    (requirement("Rental income counts at 70 percent.", ["P2"], "Rental income counts at seventy percent"), "quote_not_in_source"),
    (requirement("Rental income counts at 70 percent.", ["P1"], RENT_QUOTE), "quote_not_in_source"),  # quote is from P2, P1 cited
    (requirement("Rental income counts at 70 percent.", ["P2"], None), "quote_missing"),
    (requirement("Rental income counts at 70 percent.", ["P2"], "at 70 percent"), "quote_missing"),
    (requirement("Rental income counts at 70 percent.", ["P2", "T1"], RENT_QUOTE), "mixed_evidence"),
    (requirement("Rental income counts at 70 percent.", ["P2"], RENT_QUOTE, topic="cashflow"), "mixed_evidence"),
    (requirement("Rental income counts at 70 percent.", ["P2"], RENT_QUOTE, salary_outcome="matched"), "mixed_evidence"),
    (requirement("Rental income counts at 70 percent.", ["P2"], RENT_QUOTE, values=[{"evidence": "P2", "field": "section"}]), "mixed_evidence"),
    (requirement("The applicant meets the rental income rule at 70 percent.", ["P2"], RENT_QUOTE), "policy_comparison"),
    (requirement("Rental income at 70 percent makes the applicant eligible.", ["P2"], RENT_QUOTE), "decision_language"),
    (requirement("Rental income is verified at 70 percent.", ["P2"], RENT_QUOTE), "overstated_certainty"),
    (requirement("Rental income counts at 70 percent.", ["P9"], RENT_QUOTE), "unknown_evidence"),
    (finding("The net salary is 35930.00 per policy.", ["T1", "P1"], values=[("T1", "slip.net_salary")]), "policy_in_applicant_finding"),
    (finding("The salary credit was matched.", ["T1", "P1"], outcome="matched"), "policy_in_applicant_finding"),
    ({**finding("The net salary is 35930.00.", ["T1"], values=[("T1", "slip.net_salary")]), "quote": "bank statements for the same three months"},
     "policy_in_applicant_finding"),
    (finding("Credits total 36242.00.", ["T2"], topic="policy", values=[("T2", "months.0.credits_total")]), "policy_in_applicant_finding"),
    (finding("The net salary of 35930.00 meets the income requirement.", ["T1"], values=[("T1", "slip.net_salary")]), "policy_comparison"),
    (finding("Credits of 36242.00 are sufficient.", ["T2"], topic="cashflow", values=[("T2", "months.0.credits_total")]), "policy_comparison"),
])
def test_requirement_and_separation_rules(f, expected) -> None:
    assert reason(f) == expected


def test_policy_words_in_the_quote_may_be_repeated() -> None:
    """Policy text may itself say "approve", "eligible" or "verified"; the claim may repeat words of its quote, never add them."""
    passage = PolicyChunk(uuid.UUID(int=9), uuid.UUID(int=9), 0, "p.pdf", ["T", "1.2 Age"], 1, 1, 0.0,
                          "Applicants aged 21 to 60 are eligible for a personal loan once income is verified and the sanction is approved.")
    r = {"P1": fnd.EvidenceRef("policy_lookup", None, {"text": passage.text, "headings": passage.headings, "section": "1.2 Age"})}
    quote = "Applicants aged 21 to 60 are eligible for a personal loan once income is verified"
    kept = fnd.validate(fnd.SubmitArgs(findings=[requirement("Applicants aged 21 to 60 are eligible once income is verified.", ["P1"], quote)]), r)
    assert [f.kind for f in kept.findings] == ["requirement"]
    added = fnd.validate(fnd.SubmitArgs(findings=[requirement("Applicants aged 21 to 60 are approved once income is verified.", ["P1"], quote)]), r)
    assert added.dropped[0].reason == "decision_language", "'approved' occurs in the passage but not in the quote"


def test_a_misread_quote_is_kept_and_marked_not_verified() -> None:
    """KNOWN LIMITATION, pinned: the quote exists verbatim, the claim inverts it. Nothing deterministic here can tell;
    the finding is kept with interpretation "not_verified" and the reviewer compares claim and quote."""
    v = check(requirement("Net monthly income is the figure printed on the payslip.", ["P1"],
                          "Net monthly income is the average of the three salary credits as seen in the bank statements, not the figure printed on the payslip"),
              requirement("Rent received in cash is counted.", ["P2"], "Rent received in cash is"))
    assert [(f.kind, f.quote_check, f.interpretation) for f in v.findings] == [("requirement", "found_in_source", "not_verified")] * 2
    assert v.dropped == []


def test_open_questions_may_compare_but_not_decide() -> None:
    v = check(questions=["Does the 35930.00 credit meet section 2.2's three-month rule?", "Is the applicant eligible under 2.2?"])
    assert v.open_questions == ["Does the 35930.00 credit meet section 2.2's three-month rule?"] and v.open_questions_dropped == 1
