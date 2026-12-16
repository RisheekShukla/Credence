"""POST /financial/bank-statement/extract end to end with the native fixtures
and the scripted fake LLM (no OCR, offline): the response contract, planted
faults, the caps, the soft deadline, the opt-in fallback and classification
stages with their budgets, lock ownership of the readers, and the evaluation
module over real responses."""

from __future__ import annotations

import json
import re
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app import config
from app.findoc import bank_api, bank_eval
from app.findoc.ocr import PageWords
from app.llm import LLMProviderError
from app.main import create_app
from app.pdf_lock import pymupdf_locked
from tests.bank_fixtures import pdf_bytes, read_fixture, ref_containing, spec
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.fake_llm import FakeLLM
from tests.fake_reranker import fake_reranker
from tests.pdf_builders import build_pdf, scanned_page, text_page

URL = "/financial/bank-statement/extract"


def post(client: TestClient, pdf: bytes, **params):
    return client.post(URL, files={"file": ("statement.pdf", pdf, "application/pdf")}, params=params)


def test_clean_two_page_statement_is_extracted_and_reconciled(client: TestClient) -> None:
    r = post(client, pdf_bytes("b01"), include_text="true")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "extracted" and body["unfinished"] == []
    assert body["layout"] == "split" and body["date_format"] == "dmy_text" and body["currency"] == "INR"
    assert body["period"] == {"start": "2026-03-01", "end": "2026-03-31"}
    assert body["fields"]["account_holder"] == {"value": "Priya Raman", "ref": "p1:L3"} and body["fields"]["account_number"]["value"] == "XXXXXX4821"
    assert [p["column_map"] for p in body["pages"]] == ["detected", "detected"] and body["pages"][0]["columns"][2]["role"] == "debit"
    assert [b["kind"] for b in body["balances"]] == ["opening", "carried_forward", "brought_forward", "closing", "total_debits", "total_credits"]
    assert body["balances"][4]["value"] == "79814.85" and body["balances"][5]["value"] == "89952.40"
    txns = body["transactions"]
    assert len(txns) == 15 and all(t["status"] == "ok" and t["source"] == "deterministic" for t in txns)
    assert txns[0] == {**txns[0], "index": 1, "page": 1, "date_raw": "01 Mar 2026", "date": "2026-03-01", "credit": "85000.00", "debit": None, "balance": "185000.00",
                       "direction": "credit", "description": "NEFT CR/MERIDIAN TEXTILES PVT LTD/SALARY FEB", "category": None, "category_status": None}
    cov = body["coverage"]
    assert cov["completeness"] == "complete" and cov["transactions_ok"] == 15 and cov["unparsed_rows"] == [] and "does not prove" in cov["note"]
    rec = body["reconciliation"]
    assert rec["consistent"] and rec["running"]["checked"] == 15 and rec["running"]["passed"] == 15 and rec["page_transitions"]["passed"] == 2
    assert rec["global_check"] == {**rec["global_check"], "result": "pass", "opening": "100000.00", "computed_closing": "110137.55", "reported_closing": "110137.55", "transactions_summed": 15}
    aggs = body["aggregates"]
    assert aggs["basis"] == {"transactions": 15, "credits": 4, "debits": 11, "total_credits": "89952.40", "total_debits": "79814.85", "net": "10137.55"}
    assert list(aggs["by_month"]) == ["2026-03"] and aggs["undated"] == 0 and aggs["by_category"] is None and aggs["excluded_ambiguous"] == 0
    assert aggs["largest_credit"]["amount"] == "85000.00" and aggs["largest_debit"]["description"] == "RENT/UPI/Suresh Nair"
    assert body["fallback"] == {**body["fallback"], "requested": False, "pages_eligible": [], "accepted": 0} and body["classification"]["requested"] is False
    assert body["provider_calls"] == [] and body["provider_calls_max"] == config.BANKSTMT_MAX_PROVIDER_CALLS
    assert body["deadline"] == {**body["deadline"], "seconds": config.BANKSTMT_REQUEST_DEADLINE_SECONDS, "soft": True, "expired": False}
    assert body["document"]["pages"] == 2 and body["document"]["pages_ocr"] == 0 and body["text"][0]["lines"][0].startswith("p1:L1: ")
    assert set(body["timings_ms"]) == {"read_queue", "read", "layout", "parse", "fallback", "classify", "reconcile", "total"}
    assert client.app.state.llm.calls == []  # no provider involvement in a deterministic run


def test_planted_faults_are_reported_not_repaired(client: TestClient) -> None:
    b04 = post(client, pdf_bytes("b04")).json()
    assert b04["status"] == "extracted_with_issues" and b04["coverage"]["completeness"] == "complete"
    assert [s["transaction"] for s in b04["reconciliation"]["running"]["failed"]] == [5, 6] and b04["reconciliation"]["global_check"]["result"] == "pass"
    assert b04["reconciliation"]["consistent"] is False

    b06 = post(client, pdf_bytes("b06")).json()
    t3 = b06["transactions"][2]
    assert b06["status"] == "extracted_with_issues" and t3["status"] == "ambiguous" and t3["debit"] is None and "'1O,250.00' under debit" in t3["issue"]
    assert b06["coverage"]["completeness"] == "partial" and b06["coverage"]["reasons"] == ["1 ambiguous transaction(s)"]
    assert b06["aggregates"]["excluded_ambiguous"] == 1 and b06["aggregates"]["basis"]["transactions"] == 5
    assert b06["reconciliation"]["global_check"]["result"] == "not_checked"

    b10 = post(client, pdf_bytes("b10")).json()
    [row] = b10["coverage"]["unparsed_rows"]
    assert row["suspected_skipped_row"] and b10["coverage"]["suspected_skipped_rows"] == 1 and len(b10["transactions"]) == 5
    assert b10["reconciliation"]["running"]["not_checked"][0]["reason"] == "unparsed row between this and the previous transaction"

    b07 = post(client, pdf_bytes("b07")).json()
    assert b07["date_format"] == "undetermined" and all(t["date"] is None and t["date_raw"] for t in b07["transactions"])
    assert b07["aggregates"]["undated"] == 5 and b07["status"] == "extracted"

    b05 = post(client, pdf_bytes("b05")).json()
    assert b05["status"] == "extracted_with_issues" and b05["reconciliation"]["global_check"]["reason"] == "no readable opening balance"


def test_non_statement_and_no_text(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    other = post(client, pdf_bytes("o01")).json()
    assert other["status"] == "not_a_bank_statement" and other["coverage"] is None and other["reconciliation"] is None and other["transactions"] == []

    monkeypatch.setattr(bank_api, "inspect", lambda data, max_pages, max_ocr_pages=None, ocr=None: bank_api.Inspection(1, (False,), (595.0,)))
    monkeypatch.setattr(bank_api, "read_pages_range", lambda data, ocr, first, last: [PageWords(1, "native", (), 0, None)])
    empty = post(client, build_pdf(text_page("x"))).json()
    assert empty["status"] == "no_text" and empty["coverage"] is None and empty["document"]["pages"] == 1


def test_caps_are_enforced_before_any_work(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    too_many = build_pdf(*[text_page(f"page {i}") for i in range(config.BANKSTMT_MAX_PAGES + 1)])
    r = post(client, too_many)
    assert r.status_code == 422 and r.json()["error"]["code"] == "too_many_pages"

    scans = build_pdf(*[scanned_page() for _ in range(config.BANKSTMT_MAX_OCR_PAGES + 1)])
    r = post(client, scans)
    assert r.status_code == 422 and r.json()["error"]["code"] == "too_many_ocr_pages"  # before OCR availability: the client fixture has no OCR

    r = post(client, build_pdf(scanned_page()))
    assert r.status_code == 503 and r.json()["error"]["code"] == "ocr_unavailable"

    monkeypatch.setattr(config, "BANKSTMT_MAX_TRANSACTIONS", 10)
    r = post(client, pdf_bytes("b01"))
    assert r.status_code == 422 and r.json()["error"]["code"] == "too_many_transactions"

    r = post(client, pdf_bytes("b01"), deadline_seconds=config.BANKSTMT_REQUEST_DEADLINE_SECONDS + 1)
    assert r.status_code == 422
    r = post(client, pdf_bytes("b01"), max_provider_calls=config.BANKSTMT_MAX_PROVIDER_CALLS + 1)
    assert r.status_code == 422


class FakeDeadline:
    """Expires after a fixed number of `expired` checks, so the test is deterministic."""

    checks_before_expiry = 0

    def __init__(self, seconds: float) -> None:
        self.seconds, self.checks = seconds, 0

    @property
    def elapsed_ms(self) -> float:
        return 1.0

    @property
    def expired(self) -> bool:
        self.checks += 1
        return self.checks > type(self).checks_before_expiry


def test_soft_deadline_before_reading_returns_partial_with_the_unread_pages(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeDeadline.checks_before_expiry = 0
    monkeypatch.setattr(bank_api, "Deadline", FakeDeadline)
    body = post(client, pdf_bytes("b01")).json()
    assert body["status"] == "partial" and body["unfinished"] == [{"stage": "read", "detail": "pages 1-2 not read: deadline"}]
    assert body["transactions"] == [] and body["coverage"] is None and body["deadline"]["expired"] is True


def test_soft_deadline_between_read_batches_keeps_what_was_read(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeDeadline.checks_before_expiry = 1  # the first batch is read, the second is not
    monkeypatch.setattr(bank_api, "Deadline", FakeDeadline)
    monkeypatch.setattr(config, "BANKSTMT_READ_BATCH", 1)
    body = post(client, pdf_bytes("b01")).json()
    assert body["status"] == "partial" and body["unfinished"] == [{"stage": "read", "detail": "pages 2-2 not read: deadline"}]
    assert body["document"]["pages"] == 1 and len(body["transactions"]) == 12
    assert body["coverage"]["completeness"] == "partial" and "not every page was read" in body["coverage"]["reasons"]
    assert body["reconciliation"]["global_check"]["result"] == "not_checked" and body["reconciliation"]["global_check"]["reason"] == "not every page was read"
    assert body["reconciliation"]["running"]["passed"] == 12  # what was read is still checked


def test_llm_is_required_only_for_the_opt_in_stages() -> None:
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                     reranker_loader=lambda: fake_reranker()[0], llm_loader=lambda: None, ocr_loader=lambda: None)
    with TestClient(app, client=LOOPBACK_CLIENT) as client:
        assert post(client, pdf_bytes("b01")).status_code == 200
        r = post(client, pdf_bytes("b01"), classify="true")
        assert r.status_code == 503 and r.json()["error"]["code"] == "llm_unavailable"
        r = post(client, pdf_bytes("b01"), allow_fallback="true")
        assert r.status_code == 503
        status = client.get("/financial/status").json()
        assert status["bank_statement"] == {"max_pages": 80, "max_ocr_pages": 40, "read_batch_pages": 10, "max_transactions": 5000, "deadline_seconds": 120.0,
                                            "deadline_soft": True, "max_fallback_pages": 5, "classify_batch": 40, "max_provider_calls": 15, "max_output_tokens": 4096}


# --- classification ------------------------------------------------------------------------------------

KEYWORDS = [("SALARY", "salary"), ("CONSULTING", "business_income"), ("RENT", "rent"), ("EMI", "loan_emi"), ("ATM WDL", "cash_withdrawal"), ("ELECTRICITY", "utilities"),
            ("MOBILE RECHARGE", "utilities"), ("IMPS/CR", "transfer_in"), ("IMPS/DR", "transfer_out"), ("CARD PMT", "card_payment"), ("SIP", "investment"),
            ("INSURANCE", "insurance"), ("SMS", "bank_charge"), ("CARD FEE", "bank_charge"), ("Refund", "refund"), ("INTEREST", "interest"), ("GST", "tax"),
            ("CASH DEPOSIT", "cash_deposit"), ("UPI/DR", "purchase")]


def label_batch(prompt, *, skip: set[int] = frozenset(), force: dict[int, tuple[str, str]] | None = None) -> dict:
    """A scripted classifier: keyword labels for the ids in the prompt, with test manipulations."""
    labels = []
    for raw in prompt.evidence.splitlines():
        m = re.match(r"^(\d+) \| (debit|credit) \| [\d.]+ \| (.*)$", raw)
        if not m:
            continue
        tid, desc = int(m.group(1)), m.group(3)
        if tid in skip:
            continue
        if force and tid in force:
            labels.append({"id": tid, "category": force[tid][0], "confidence": force[tid][1]})
            continue
        category = next((c for k, c in KEYWORDS if k in desc), "other")
        labels.append({"id": tid, "category": category, "confidence": "high" if category != "other" else "low"})
    return {"labels": labels}


def test_classification_is_batched_verified_and_aggregated(client: TestClient) -> None:
    llm: FakeLLM = client.app.state.llm
    llm.responses.append(lambda p: label_batch(p, skip={15}, force={2: ("salary", "high"), 4: ("purchase", "low")}))  # id 2 is a debit (RENT): incompatible
    body = post(client, pdf_bytes("b01"), classify="true").json()
    assert body["status"] == "extracted" and body["unfinished"] == []
    cls = body["classification"]
    assert cls == {**cls, "requested": True, "eligible": 15, "batches_total": 1, "batches_done": 1, "classified": 12, "uncertain": 2, "unclassified": 1, "budget_exhausted": False}
    by_index = {t["index"]: t for t in body["transactions"]}
    assert (by_index[1]["category"], by_index[1]["category_status"], by_index[1]["category_confidence"]) == ("salary", "classified", "high")
    assert (by_index[2]["category"], by_index[2]["category_status"], by_index[2]["category_reason"]) == ("salary", "uncertain", "category salary does not fit a debit")
    assert (by_index[4]["category_status"], by_index[4]["category_reason"]) == ("uncertain", "low confidence")
    assert (by_index[15]["category_status"], by_index[15]["category_reason"]) == ("unclassified", "no label returned for this id")
    aggs = body["aggregates"]
    assert aggs["by_category"]["salary"]["total_credits"] == "85000.00" and "rent" not in aggs["by_category"] and aggs["unclassified"] == 3
    [call] = body["provider_calls"]
    assert call["purpose"] == "classify" and call["target"] == "batch 1" and call["error"] is None and call["usage"]["prompt_tokens"] > 100
    sent = llm.calls[0]
    assert sent["schema"]["properties"]["labels"]["items"]["properties"]["category"]["enum"][0] == "salary" and sent["max_output_tokens"] == config.BANKSTMT_MAX_OUTPUT_TOKENS
    assert "<<EVIDENCE " in sent["prompt"].evidence and "never assess, approve or reject" in sent["prompt"].system


def test_classification_budget_exhaustion_is_explicit(client: TestClient) -> None:
    llm: FakeLLM = client.app.state.llm
    llm.responses += [label_batch, label_batch]
    body = post(client, pdf_bytes("b09"), classify="true", max_provider_calls=2).json()
    assert body["status"] == "partial"
    cls = body["classification"]
    assert cls["batches_total"] == 38 and cls["batches_done"] == 2 and cls["budget_exhausted"] is True and cls["unclassified"] == 1500 - 80
    assert cls["classified"] + cls["uncertain"] == 80
    assert body["unfinished"] == [{"stage": "classify", "detail": "36 of 38 batch(es) not classified: provider call budget exhausted"}]
    assert len(body["provider_calls"]) == 2 and body["provider_calls_max"] == 2
    assert body["reconciliation"]["consistent"] and body["coverage"]["completeness"] == "complete"  # the deterministic result is untouched
    assert body["transactions"][100]["category_reason"] == "provider call budget exhausted"


def test_classification_batch_failure_is_recorded_and_the_rest_continues(client: TestClient) -> None:
    llm: FakeLLM = client.app.state.llm
    llm.responses.append(LLMProviderError("boom 503"))
    body = post(client, pdf_bytes("b01"), classify="true").json()
    assert body["status"] == "partial" and body["unfinished"] == [{"stage": "classify", "detail": "1 of 1 batch(es) not classified"}]
    assert body["provider_calls"][0]["error"] == "LLMProviderError" and body["classification"]["unclassified"] == 15
    assert body["transactions"][0]["category_reason"] == "batch failed: LLMProviderError"
    assert "boom" not in json.dumps(body)  # provider messages never reach the client


# --- fallback ----------------------------------------------------------------------------------------------


def candidates_in(prompt) -> list[str]:
    return re.findall(r"p\d+:L\d+", prompt.question)


def test_fallback_extends_a_parsed_transaction_only_with_verified_amounts(client: TestClient) -> None:
    pages, _ = read_fixture("b11")
    dated = ref_containing(pages, "IMPS/DR/Vikram Shah")
    llm: FakeLLM = client.app.state.llm

    def answer(prompt):
        [cont] = candidates_in(prompt)
        return {"transactions": [{"lines": [dated, cont], "date": "05 Mar 2026", "description": "IMPS/DR/Vikram Shah/loan repay Instalment 3 of 12 of the personal loan agreed at 4500 per month",
                                  "debit": "8,000.00", "credit": None, "amount": None, "balance": "94,000.00"}]}

    llm.responses.append(answer)
    body = post(client, pdf_bytes("b11"), allow_fallback="true").json()
    assert body["status"] == "extracted" and body["coverage"]["completeness"] == "complete" and body["reconciliation"]["consistent"]
    fb = body["fallback"]
    assert fb == {**fb, "requested": True, "pages_eligible": [1], "pages_attempted": [1], "pages_skipped": [], "accepted": 0, "extended": 1, "rejected": 0}
    t2 = body["transactions"][1]
    assert t2["source"] == "deterministic" and t2["extended_by_fallback"] is True and t2["lines"] == [dated, fb["pages"][0]["candidates"][0]]
    assert (t2["debit"], t2["balance"], t2["date"]) == ("8000.00", "94000.00", "2026-03-05") and t2["description"].endswith("per month")
    assert body["provider_calls"][0]["purpose"] == "fallback" and body["provider_calls"][0]["target"] == "page 1"
    assert llm.calls[0]["schema"] is bank_api.bank_fallback.OUTPUT_SCHEMA


def test_fallback_never_accepts_an_unreadable_cell_or_a_dateless_row(client: TestClient) -> None:
    llm: FakeLLM = client.app.state.llm
    llm.responses.append(lambda p: {"transactions": [{"lines": candidates_in(p), "date": "08 Feb 2026", "description": "ATM WDL/MUM-BANDRA-02/CASH",
                                                       "debit": "10,250.00", "credit": None, "amount": None, "balance": "96,750.00"}]})
    b06 = post(client, pdf_bytes("b06"), allow_fallback="true").json()
    assert b06["fallback"]["accepted"] == 0 and b06["fallback"]["rejected"] == 1
    assert b06["fallback"]["pages"][0]["rejected"][0]["reason"] == "debit '10,250.00' is not printed under the debit column of the first line"
    t3 = b06["transactions"][2]
    assert t3["status"] == "ambiguous" and t3["debit"] is None and "fallback rejected" in t3["issue"]
    assert b06["status"] == "extracted_with_issues" and b06["coverage"]["completeness"] == "partial"

    llm.responses.append(lambda p: {"transactions": [{"lines": candidates_in(p), "date": "12 Mar 2026", "description": "UPI/DR/Rajesh Kirana Store",
                                                       "debit": "1,980.00", "credit": None, "amount": None, "balance": "1,04,020.00"}]})
    b10 = post(client, pdf_bytes("b10"), allow_fallback="true").json()
    assert b10["fallback"]["pages"][0]["rejected"][0]["reason"] == "date is not printed at the start of the first line"
    assert len(b10["transactions"]) == 5 and b10["coverage"]["unparsed_rows"][0]["reason"].endswith("fallback rejected: date is not printed at the start of the first line")


def test_fallback_without_candidates_costs_nothing_and_a_failed_call_is_recorded(client: TestClient) -> None:
    llm: FakeLLM = client.app.state.llm
    body = post(client, pdf_bytes("b01"), allow_fallback="true").json()
    assert body["fallback"] == {**body["fallback"], "requested": True, "pages_eligible": [], "accepted": 0, "extended": 0} and body["provider_calls"] == [] and llm.calls == []

    llm.responses.append(LLMProviderError("down"))
    body = post(client, pdf_bytes("b10"), allow_fallback="true").json()
    assert body["fallback"]["pages"][0]["error"] == "LLMProviderError" and body["provider_calls"][0]["error"] == "LLMProviderError"
    assert body["status"] == "extracted_with_issues" and len(body["coverage"]["unparsed_rows"]) == 1  # a failed fallback leaves the row as it was


def test_fallback_respects_the_deadline_and_the_call_budget(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeDeadline.checks_before_expiry = 1  # the single read batch happens, the fallback page does not
    monkeypatch.setattr(bank_api, "Deadline", FakeDeadline)
    body = post(client, pdf_bytes("b10"), allow_fallback="true").json()
    assert body["status"] == "partial" and body["unfinished"] == [{"stage": "fallback", "detail": "page 1 not attempted: deadline"}]
    assert body["fallback"]["pages_skipped"] == [1] and body["provider_calls"] == []
    monkeypatch.undo()

    llm: FakeLLM = client.app.state.llm
    llm.responses.append(LLMProviderError("x"))  # consumes the only call
    body = post(client, pdf_bytes("b10"), allow_fallback="true", classify="true", max_provider_calls=1).json()
    assert body["status"] == "partial" and body["classification"]["budget_exhausted"] is True
    assert body["unfinished"] == [{"stage": "classify", "detail": "1 of 1 batch(es) not classified: provider call budget exhausted"}]


# --- readers hold the global lock -------------------------------------------------------------------


def test_inspect_and_ranged_reads_run_under_the_pymupdf_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.findoc import ocr as ocr_module

    original = ocr_module._open_pdf
    seen: list[bool] = []

    def spy(data: bytes):
        seen.append(pymupdf_locked())
        return original(data)

    monkeypatch.setattr(ocr_module, "_open_pdf", spy)
    data = pdf_bytes("b01")
    inspection = ocr_module.inspect(data, 80, 40, None)
    assert inspection.page_count == 2 and inspection.ocr_pages == 0 and inspection.widths == (pytest.approx(595.0), pytest.approx(595.0))
    pages = ocr_module.read_pages_range(data, None, 2, 2)
    assert [p.page_number for p in pages] == [2] and pages[0].source == "native"
    assert seen == [True, True] and not pymupdf_locked()


# --- evaluation module over real responses -----------------------------------------------------------


def test_evaluation_agrees_with_the_planted_outcomes(client: TestClient) -> None:
    from synthetic_bank_statements import expected

    for pid in ("b01", "b04", "b06", "b10"):
        body = post(client, pdf_bytes(pid)).json()
        result = bank_eval.evaluate_statement(spec(pid), expected(spec(pid)), body, variant="native")
        assert result["complete"], (pid, result["transactions"], result["coverage"], result["reconciliation"])
        assert result["transactions"]["precision"] == 1.0 and result["transactions"]["recall"] == 1.0 and result["transactions"]["description_accuracy"] == 1.0
    other = bank_eval.evaluate_other(spec("o01"), post(client, pdf_bytes("o01")).json(), variant="native")
    assert other["complete"]
    # a clean statement reported as inconsistent would NOT agree: tamper with the response
    body = post(client, pdf_bytes("b01")).json()
    body["reconciliation"]["running"]["failed"].append({"transaction": 3, "ref": "p1:L11", "result": "fail", "expected": "1", "reported": "2", "difference": "-1", "reason": None})
    tampered = bank_eval.evaluate_statement(spec("b01"), expected(spec("b01")), body, variant="native")
    assert not tampered["complete"] and not tampered["reconciliation"]["agrees"]
    summary = bank_eval.aggregate([result, other, tampered])
    assert summary["cases"] == 3 and summary["complete_rate"] == pytest.approx(2 / 3) and summary["reconciliation_agrees"] == 1
    report = bank_eval.render_report("t", {"commit": "x"}, [result, other, tampered], summary, bank_eval.aggregate_by_variant([result, other, tampered]))
    assert "| b10 | native |" in report and "| not_a_bank_statement | ✓ |" in report and "## Limitations" in report and "Terminology." in report
    assert Decimal(body["aggregates"]["basis"]["net"]) == Decimal("10137.55")
