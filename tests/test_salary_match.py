"""POST /financial/salary-credit-match and app/findoc/salary_match.py, offline.

Every input comes from the REAL extraction endpoints run on committed synthetic
PDFs (tests/salary_match_fixtures.py); single-field edits of those results drive
the precondition, evidence, coverage and tampering rules. No provider call is
made by the match itself."""

import copy

import pytest
from fastapi.testclient import TestClient

from app.config import SALARY_MATCH_DAYS_AFTER, SALARY_MATCH_DAYS_BEFORE, SALARY_MATCH_MAX_DAYS_AFTER
from app.findoc import salary_match as sm
from app.findoc.bank_schemas import BankStatementExtractionResponse
from app.findoc.schemas import SalarySlipExtractionResponse
from app.main import create_app
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.fake_llm import FakeLLM
from tests.fake_reranker import fake_reranker
from tests.salary_match_fixtures import CASES, extract_slip, extract_statement, post_match


@pytest.fixture(scope="module")
def app_client():
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                     reranker_loader=lambda: fake_reranker()[0], llm_loader=lambda: FakeLLM(), ocr_loader=lambda: None)
    with TestClient(app, client=LOOPBACK_CLIENT) as c:
        yield c


@pytest.fixture(scope="module")
def docs(app_client):
    """Each fixture extracted once by the real endpoints."""
    slips = {sid: extract_slip(app_client, sid) for sid in sorted({c["slip"] for c in CASES})}
    statements = {pid: extract_statement(app_client, pid) for pid in sorted({c["statement"] for c in CASES})}
    return slips, statements


def pair(docs, slip: str, statement: str) -> tuple[dict, dict]:
    slips, statements = docs
    return copy.deepcopy(slips[slip]), copy.deepcopy(statements[statement])


def run(slip: dict, statement: dict, before: int = SALARY_MATCH_DAYS_BEFORE, after: int = SALARY_MATCH_DAYS_AFTER) -> sm.MatchResult:
    return sm.match(SalarySlipExtractionResponse.model_validate(slip), BankStatementExtractionResponse.model_validate(statement), before, after)


def txn(statement: dict, index: int) -> dict:
    return next(t for t in statement["transactions"] if t["index"] == index)


# --- the fixture cases, through the endpoint --------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_fixture_case_outcomes(app_client, docs, case) -> None:
    slip, statement = pair(docs, case["slip"], case["statement"])
    llm: FakeLLM = app_client.app.state.llm
    calls_before = len(llm.calls)
    body = post_match(app_client, slip, statement)
    assert len(llm.calls) == calls_before, "the match must not call the provider"
    exp = case["expect"]
    assert body["outcome"] == exp["outcome"], body["reasons"]
    assert body["window_coverage"]["status"] == exp["window_coverage"]
    assert body["identity"]["name_comparison"] == exp["name_comparison"]
    assert body["identity"]["verified"] is False and body["identity"]["note"].startswith("Not verified")
    assert "name_match" not in body
    assert len(body["candidates"]) == exp["candidates"]
    if "match_transaction" in exp:
        assert body["match"]["transaction"] == exp["match_transaction"]
    else:
        assert body["match"] is None
    for reason in exp.get("reasons_include", []):
        assert reason in body["reasons"]
    if "unreadable_in_window" in exp:
        assert len(body["window_coverage"]["unreadable_in_window"]) == exp["unreadable_in_window"]
    assert body["provenance"] == {**body["provenance"], "salary_slip": "caller_submitted", "bank_statement": "caller_submitted", "independently_verified": False}
    assert "not proof" in body["provenance"]["note"] and "does not approve, reject" in body["note"]


def test_clean_match_details(docs) -> None:
    r = run(*pair(docs, "s10", "v01"))
    assert (r.window.start.isoformat(), r.window.anchor.isoformat(), r.window.end.isoformat()) == ("2026-02-23", "2026-02-28", "2026-03-15")
    c = r.match
    assert (c.index, c.amount_kind, c.employer_evidence, c.salary_keyword, c.period_label, c.balance_continuity) == (5, "net", "present", True, "same_month", "pass")
    assert "+ 35930.00 =" in c.balance_continuity_detail
    assert r.reviewer_flags == [] and {ch.result for ch in r.submission_checks} == {"pass"}


def test_ambiguous_candidates_are_reported_in_date_order_and_none_is_chosen(docs) -> None:
    r = run(*pair(docs, "s05", "v02"))
    assert r.outcome == "ambiguous" and r.match is None
    assert [(c.index, c.date.isoformat()) for c in r.candidates] == [(4, "2026-03-31"), (6, "2026-04-06")]
    assert r.candidates[0].rank == r.candidates[1].rank


def test_unreadable_salary_row_in_window_is_named(docs) -> None:
    r = run(*pair(docs, "s04", "v03"))
    assert r.outcome == "inconclusive" and r.coverage.unreadable_in_window[0].kind == "ambiguous_transaction"
    assert "unreadable" in r.coverage.unreadable_in_window[0].detail


# --- window -----------------------------------------------------------------------------------------


def test_window_is_configurable_per_request(app_client, docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    assert post_match(app_client, slip, statement)["outcome"] == "matched"
    narrow = post_match(app_client, slip, statement, days_before=5, days_after=0)  # 23-28 Feb: the 2 March credit is outside
    assert (narrow["outcome"], narrow["window"]["end"]) == ("not_found", "2026-02-28")
    for bad in ({"days_after": SALARY_MATCH_MAX_DAYS_AFTER + 1}, {"days_before": -1}):
        assert app_client.post("/financial/salary-credit-match", json={"salary_slip": slip, "bank_statement": statement, **bad}).status_code == 422


def test_window_entirely_outside_the_statement_is_not_checkable(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    slip["fields"]["pay_period"].update(value="June 2025", normalized="2025-06")
    r = run(slip, statement)
    assert (r.outcome, r.reasons) == ("not_checkable", ["window_outside_statement"])


def test_unprinted_statement_period_uses_observed_bounds_and_is_incomplete(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    statement["period"] = None
    r = run(slip, statement)
    assert r.outcome == "provisional_match" and r.match.index == 5 and r.coverage.status == "incomplete" and r.coverage.period_source == "observed"
    assert any(f.startswith("window_coverage_incomplete") for f in r.reviewer_flags)


# --- coverage: rows that might hide a credit ------------------------------------------------------


def test_unparsed_row_counts_only_when_its_position_falls_in_the_window(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")

    def unparsed_after(index: int) -> dict:
        s = copy.deepcopy(statement)
        page, line = txn(s, index)["lines"][0][1:].split(":L")
        # Same line reference as the dated row: the stable sort places the unparsed row right after it,
        # i.e. between this transaction and the next one in document order.
        s["coverage"]["unparsed_rows"] = [{"page": int(page), "ref": f"p{page}:L{int(line)}", "text": "?", "reason": "no column map", "suspected_skipped_row": True}]
        return s

    outside = run(slip, unparsed_after(2))  # between 5 Feb and 11 Feb
    assert outside.coverage.status == "complete" and outside.outcome == "matched"
    inside = run(slip, unparsed_after(4))  # between 19 Feb and 2 Mar: may fall in 23 Feb - 15 Mar
    assert inside.coverage.status == "incomplete" and inside.coverage.unreadable_in_window[0].kind == "unparsed_row"
    assert inside.outcome == "provisional_match" and inside.match.index == 5, "the candidate is kept, the outcome says it is provisional"
    assert any(f.startswith("window_coverage_incomplete") for f in inside.reviewer_flags)


def test_partial_extraction_and_unread_pages_make_the_window_incomplete(docs) -> None:
    slip, statement = pair(docs, "s01", "v02")
    statement["status"] = "partial"
    statement["unfinished"] = [{"stage": "read", "detail": "deadline before page 2"}]
    statement["coverage"]["pages_read"] = 0
    r = run(slip, statement)
    assert r.outcome == "inconclusive", "nothing found in an incompletely read window is not 'not_found'"
    assert any(x.startswith("statement_extraction_partial") for x in r.coverage.reasons)
    assert any(x.startswith("pages_not_read") for x in r.coverage.reasons)


# --- evidence rules ---------------------------------------------------------------------------------


def test_exact_amount_alone_is_never_matched(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    txn(statement, 5)["description"] = "IMPS/CR/Rahul Bhatt/family"
    r = run(slip, statement)
    assert (r.outcome, r.reasons) == ("inconclusive", ["amount_match_without_employer_or_salary_evidence"])
    assert [a.index for a in r.amount_only] == [5] and r.candidates == []


def test_salary_word_without_employer_is_a_discrepancy(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    txn(statement, 5)["description"] = "NEFT CR/ACME HOLDINGS/SALARY FEB"
    r = run(slip, statement)
    assert r.outcome == "matched_with_discrepancy" and r.reasons == ["employer_not_named_in_narration"]


def test_partial_employer_name_is_not_employer_evidence(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    txn(statement, 5)["description"] = "NEFT CR/MERIDIAN TEX/SALARY FEB"
    r = run(slip, statement)
    assert r.match.employer_evidence == "partial" and r.reasons == ["employer_not_named_in_narration"]


def test_narration_naming_another_month_is_a_discrepancy(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    txn(statement, 5)["description"] = "NEFT CR/MERIDIAN TEXTILES PVT LTD/SALARY JAN"
    r = run(slip, statement)
    assert r.outcome == "matched_with_discrepancy" and r.reasons == ["narration_names_another_month"]


def test_net_candidate_outranks_gross_candidate_and_is_flagged(docs) -> None:
    slip, statement = pair(docs, "s01", "v02")  # s01: net 72,500, gross 85,000; v02 has neither
    txn(statement, 4).update(description="NEFT CR/MERIDIAN TEXTILES PVT LTD/SALARY MAR", credit="85000.00")
    txn(statement, 6).update(description="NEFT CR/MERIDIAN TEXTILES PVT LTD/SALARY MAR", credit="72500.00")
    r = run(slip, statement)
    assert r.match.index == 6 and r.match.amount_kind == "net" and [c.index for c in r.candidates] == [6, 4]
    assert any(f.startswith("other_candidates_in_window: 1") for f in r.reviewer_flags)


def test_gross_unavailable_means_a_gross_credit_is_not_recognised(docs) -> None:
    slip, statement = pair(docs, "s01", "b04")
    slip["fields"]["gross_salary"].update(verified=False, issue="not_on_line")
    r = run(slip, statement)
    assert r.outcome == "inconclusive" and r.candidates == []
    assert any(f.startswith("gross_salary_not_available") for f in r.reviewer_flags)


def test_name_mismatch_is_reported_but_does_not_decide_the_outcome(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    statement["fields"]["account_holder"]["value"] = "Kiran Rao"
    r = run(slip, statement)
    assert (r.outcome, r.identity.name_comparison, r.identity.verified) == ("matched", "partial", False)
    assert any(f.startswith("account_holder_vs_employee: partial") for f in r.reviewer_flags)


# --- preconditions ----------------------------------------------------------------------------------


@pytest.mark.parametrize("edit, reason", [
    (lambda s, b: s["fields"]["net_salary"].update(verified=False, issue="not_on_line"), "net_salary_unverified"),
    (lambda s, b: s["fields"]["net_salary"].update(value=None, normalized=None, verified=None, missing=True, source=None), "net_salary_missing"),
    (lambda s, b: s["fields"]["pay_period"].update(verified=False), "pay_period_missing_or_unverified"),
    (lambda s, b: s.update(status="not_a_salary_slip", document_type="other"), "slip_not_extracted"),
    (lambda s, b: b.update(status="not_a_bank_statement"), "statement_not_extracted"),
    (lambda s, b: b.update(currency="USD"), "currency_mismatch: slip INR, statement USD"),
], ids=["net-unverified", "net-missing", "period-unverified", "not-a-slip", "not-a-statement", "currency"])
def test_preconditions_make_the_pair_not_checkable(docs, edit, reason) -> None:
    slip, statement = pair(docs, "s10", "v01")
    edit(slip, statement)
    r = run(slip, statement)
    assert r.outcome == "not_checkable" and reason in r.reasons and r.match is None and r.candidates == []


# --- caller-submitted data: what is and is not detected ------------------------------------------


def test_edited_net_normalization_is_detected(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    slip["fields"]["net_salary"]["normalized"] = "36000.00"  # printed value still 35,930.00
    r = run(slip, statement)
    assert r.outcome == "not_checkable" and "net_salary_inconsistent_in_submission" in r.reasons
    assert [c.result for c in r.submission_checks if c.name == "net_salary_normalized"] == ["fail"]


def test_edited_net_value_not_on_its_submitted_line_is_detected(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    slip["fields"]["net_salary"].update(value="36,000.00", normalized="36000.00")  # source line still prints 35,930.00
    r = run(slip, statement)
    assert r.outcome == "not_checkable" and [c.result for c in r.submission_checks if c.name == "net_salary_on_line"] == ["fail"]


def test_edited_credit_breaks_balance_continuity(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    slip_net = "36000.00"
    slip["fields"]["net_salary"].update(value="36,000.00", normalized=slip_net)
    slip["fields"]["net_salary"]["source"]["text"] = slip["fields"]["net_salary"]["source"]["text"].replace("35,930.00", "36,000.00")
    txn(statement, 5)["credit"] = slip_net  # balance left as printed
    r = run(slip, statement)
    assert r.outcome == "matched_with_discrepancy" and r.reasons == ["balance_continuity_failed"]
    assert r.match.balance_continuity == "fail" and "row prints" in r.match.balance_continuity_detail


def test_consistent_fabrication_is_not_detectable_and_the_result_says_so(docs, app_client) -> None:
    """Edit the slip AND its source line text AND the credit AND every later balance: internally
    consistent, so every re-check passes. This is the documented limit of caller-submitted input."""
    slip, statement = pair(docs, "s10", "v01")
    net = slip["fields"]["net_salary"]
    net.update(value="36,000.00", normalized="36000.00")
    net["source"]["text"] = net["source"]["text"].replace("35,930.00", "36,000.00")
    txn(statement, 5)["credit"] = "36000.00"
    for t in statement["transactions"]:
        if t["index"] >= 5:
            t["balance"] = f"{float(t['balance']) + 70:.2f}"
    body = post_match(app_client, slip, statement)
    assert body["outcome"] == "matched" and body["provenance"]["independently_verified"] is False
    assert "cannot be detected" in body["provenance"]["note"]


def test_match_endpoint_works_without_any_llm_configured(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                     reranker_loader=lambda: fake_reranker()[0], llm_loader=lambda: None, ocr_loader=lambda: None)
    with TestClient(app, client=LOOPBACK_CLIENT) as c:
        assert post_match(c, slip, statement)["outcome"] == "matched"


def test_request_must_be_extraction_results(app_client) -> None:
    r = app_client.post("/financial/salary-credit-match", json={"salary_slip": {"net": "35930"}, "bank_statement": {}})
    assert r.status_code == 422


def test_committed_matching_fixtures_match_their_specs() -> None:
    import sys
    from tests.salary_match_fixtures import MATCH, ROOT
    sys.path.insert(0, str(ROOT / "scripts"))
    from synthetic_salary_verification import build_all
    for name, data in build_all().items():
        assert (MATCH / "pdf" / name).read_bytes() == data, f"{name} differs: run scripts/synthetic_salary_verification.py build"


# --- regression: provisional match, deferred partial employer, identity is not verified ------------


def test_provisional_match_keeps_the_candidate_and_its_discrepancies(docs) -> None:
    r = run(*pair(docs, "s01", "b04"))  # credit = gross; the statement starts after the window does
    assert r.outcome == "provisional_match"
    assert r.reasons == ["window_coverage_incomplete", "amount_equals_gross_not_net"]
    assert (r.match.index, r.match.amount_kind, r.match.discrepancies, r.match.balance_continuity) == (1, "gross", ["amount_equals_gross_not_net"], "pass")
    assert r.candidates == [r.match] and r.coverage.reasons[0].startswith("window_starts_before_statement")


def test_the_same_candidate_becomes_matched_once_the_window_is_fully_covered(docs) -> None:
    slip, statement = pair(docs, "s01", "b04")
    assert run(slip, statement).outcome == "provisional_match"
    statement["period"]["start"] = "2026-03-01"  # claim the statement covers late March too
    r = run(slip, statement)
    assert (r.outcome, r.match.index, r.coverage.status) == ("matched_with_discrepancy", 1, "complete")


def test_clean_candidate_with_incomplete_coverage_is_provisional_not_matched(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    statement["period"]["start"] = "2026-02-25"  # 23-24 Feb now outside the statement
    r = run(slip, statement)
    assert (r.outcome, r.reasons, r.match.discrepancies) == ("provisional_match", ["window_coverage_incomplete"], [])


def test_ambiguity_wins_over_incomplete_coverage(docs) -> None:
    slip, statement = pair(docs, "s05", "v02")
    statement["period"]["end"] = "2026-04-10"  # 11-15 Apr outside the statement
    r = run(slip, statement)
    assert r.outcome == "ambiguous" and r.match is None and len(r.candidates) == 2 and r.coverage.status == "incomplete"


def test_partial_employer_name_ranks_exactly_like_an_absent_one(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    partial, absent = copy.deepcopy(statement), copy.deepcopy(statement)
    txn(partial, 5)["description"] = "NEFT CR/MERIDIAN TEX/SALARY FEB"
    txn(absent, 5)["description"] = "NEFT CR/ACME HOLDINGS/SALARY FEB"
    p, a = run(slip, partial), run(slip, absent)
    assert (p.match.employer_evidence, a.match.employer_evidence) == ("partial", "absent")
    assert p.match.rank == a.match.rank and p.reasons == a.reasons == ["employer_not_named_in_narration"]


def test_partial_employer_name_alone_is_not_evidence(docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    txn(statement, 5)["description"] = "NEFT CR/MERIDIAN TEX/FEB"  # no salary word, only part of the employer
    r = run(slip, statement)
    assert r.outcome == "inconclusive" and r.candidates == [] and [x.index for x in r.amount_only] == [5]


def test_transaction_match_does_not_verify_identity(app_client, docs) -> None:
    slip, statement = pair(docs, "s10", "v01")
    statement["fields"]["account_holder"]["value"] = "Somebody Else"
    body = post_match(app_client, slip, statement)
    assert body["outcome"] == "matched", "the transaction still matches; identity is a separate question"
    assert body["identity"] == {"verified": False, "name_comparison": "different", "employee_name": "Kiran Bhatt",
                                "account_holder": "Somebody Else", "note": sm.IDENTITY_NOTE}
    assert "identity not verified" in next(f for f in body["reviewer_flags"] if f.startswith("account_holder_vs_employee"))
    assert "does not verify the applicant's identity" in body["note"]
    same = post_match(app_client, *pair(docs, "s10", "v01"))
    assert same["identity"]["name_comparison"] == "same" and same["identity"]["verified"] is False
