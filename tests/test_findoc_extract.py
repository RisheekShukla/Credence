"""POST /financial/salary-slip/extract and GET /financial/status end to end with
the scripted fake LLM and native fixtures (no OCR, offline): the response
contract, the no-text and not-a-slip short-cuts, OCR unavailable, page cap,
the LLM slot and schema, and that the RAG endpoint's own schema is untouched."""

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import rag
from app.config import FINDOC_MAX_OUTPUT_TOKENS, FINDOC_MAX_PAGES, LLM_MAX_OUTPUT_TOKENS
from app.findoc import salary_slip as ss
from app.findoc.ocr import OCRConfig
from app.main import create_app
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.fake_llm import FakeLLM
from tests.fake_reranker import fake_reranker
from tests.pdf_builders import blank_page, build_pdf, scanned_page, text_page

FIXTURES = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "salary_slips" / "pdf"


def post(client: TestClient, pdf: bytes, **params):
    return client.post("/financial/salary-slip/extract", files={"file": ("slip.pdf", pdf, "application/pdf")}, params=params)


def s01_output(lines: dict[str, str]) -> dict:
    """A correct transcription of fixture s01, citing the reconstructed lines by content."""
    ref = {text: r for r, text in lines.items()}

    def line_with(*parts: str) -> str:
        return next(r for text, r in ref.items() if all(p in text for p in parts))

    return {"document_type": "salary_slip", "document_type_reason": None,
            "employer_name": {"value": "Meridian Textiles Private Limited", "line": line_with("Meridian")},
            "employee_name": {"value": "Priya Raman", "line": line_with("Employee Name")}, "employee_id": {"value": "MT-10482", "line": line_with("Employee ID")},
            "pay_period": {"value": "March 2026", "line": line_with("Pay Period")}, "currency": {"value": "Rs.", "line": line_with("Currency")},
            "gross_salary": {"value": "85,000.00", "line": line_with("Gross Salary")}, "total_deductions": {"value": "12,500.00", "line": line_with("Total Deductions")},
            "net_salary": {"value": "72,500.00", "line": line_with("NET SALARY")},
            "earnings": [{"label": "Basic Salary", "amount": "50,000.00", "line": line_with("Basic Salary")},
                         {"label": "House Rent Allowance", "amount": "25,000.00", "line": line_with("House Rent")},
                         {"label": "Special Allowance", "amount": "10,000.00", "line": line_with("Special Allowance")}],
            "deductions": [{"label": "Provident Fund", "amount": "6,000.00", "line": line_with("Provident Fund")},
                           {"label": "Professional Tax", "amount": "200.00", "line": line_with("Professional Tax")},
                           {"label": "Income Tax", "amount": "6,300.00", "line": line_with("Income Tax")}]}


def test_native_fixture_is_extracted_verified_and_reconciled(client: TestClient) -> None:
    pdf = (FIXTURES / "s01_native.pdf").read_bytes()
    llm: FakeLLM = client.app.state.llm

    def respond(prompt):
        assert prompt.system.startswith("You are a document reader") and prompt.question.startswith("TASK:")
        lines = {}
        for raw in prompt.evidence.splitlines():
            if raw.startswith("p") and ":L" in raw.split(" ", 1)[0]:
                r, text = raw.split(": ", 1)
                lines[r] = text
        return s01_output(lines)

    llm.responses.append(respond)
    r = post(client, pdf, include_text="true")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "extracted" and body["document_type"] == "salary_slip" and body["issues"] == [] and body["missing_fields"] == []
    assert body["document"] == {**body["document"], "pages": 1, "pages_native": 1, "pages_ocr": 0, "ocr_ms_total": 0.0}
    assert body["document"]["page_details"][0]["source"] == "native" and body["document"]["page_details"][0]["lines"] >= 12
    assert body["text"][0]["lines"][0].startswith("p1:L1: ")
    f = body["fields"]
    assert (f["gross_salary"]["normalized"], f["gross_salary"]["verified"], f["gross_salary"]["source"]["ref"]) == ("85000.00", True, f["gross_salary"]["source"]["ref"])
    assert "85,000.00" in f["gross_salary"]["source"]["text"] and f["pay_period"]["normalized"] == "2026-03" and f["currency"]["normalized"] == "INR"
    assert [i["normalized"] for i in body["earnings"]] == ["50000.00", "25000.00", "10000.00"] and all(i["amount_verified"] and i["label_verified"] for i in body["earnings"])
    rec = body["reconciliation"]
    assert rec["reconciled"] and [c["result"] for c in rec["checks"]] == ["pass", "pass", "pass"] and "does not prove" in rec["note"]
    assert body["generation"]["provider"] == "fake" and body["timings_ms"]["generation"] >= 0 and body["timings_ms"]["read"] >= 0
    call = llm.calls[-1]
    assert call["schema"] is ss.OUTPUT_SCHEMA and call["max_output_tokens"] == FINDOC_MAX_OUTPUT_TOKENS
    assert "<<EVIDENCE p1 " in call["prompt"].evidence and "Priya Raman" not in call["prompt"].system

    # The RAG endpoint still sends its own schema and allowance (generate_bounded defaults).
    llm.responses.append({"status": "insufficient_evidence", "answer": None, "citations": [], "missing_information": "x", "conflicts": []})
    client.post("/rag/answer", json={"question": "anything"})  # 503 without a database; the slot wrapper is not reached
    assert llm.calls[-1]["schema"] is ss.OUTPUT_SCHEMA  # no new call was made: the response is still the financial one


def test_short_cuts_without_a_provider_call(client: TestClient, monkeypatch) -> None:
    llm: FakeLLM = client.app.state.llm
    # No words on any page (an OCR'd blank scan, simulated: a blank native page needs OCR by the shared rule):
    # 200 no_text, the model is not called.
    from app.findoc.ocr import PageWords
    import app.findoc.api as fapi

    monkeypatch.setattr(fapi, "read_pages", lambda data, ocr, max_pages: [PageWords(1, "ocr", (), 0, 12.0)])
    r = post(client, build_pdf(blank_page()))
    body = r.json()
    assert r.status_code == 200 and body["status"] == "no_text" and body["generation"] is None and body["issues"] == ["no text on any page"]
    assert body["document"]["pages_ocr"] == 1 and body["fields"] == {} and body["reconciliation"] is None
    assert llm.calls == []
    monkeypatch.undo()
    # Not a salary slip: empty fields, no reconciliation.
    llm.responses.append({"document_type": "other", "document_type_reason": "tax invoice", **{n: {"value": None, "line": None} for n in ss.FIELDS}, "earnings": [], "deductions": []})
    r = post(client, (FIXTURES / "x01_native.pdf").read_bytes())
    body = r.json()
    assert r.status_code == 200 and body["status"] == "not_a_salary_slip" and body["fields"] == {} and body["reconciliation"] is None and body["document_type_reason"] == "tax invoice"


def test_ocr_unavailable_page_cap_and_bad_uploads(client: TestClient) -> None:
    r = post(client, build_pdf(text_page("x"), scanned_page()))
    assert r.status_code == 503 and r.json()["error"]["code"] == "ocr_unavailable" and "Page(s) 2" in r.json()["error"]["message"] and r.headers["Retry-After"] == "1"
    r = post(client, build_pdf(*[text_page("x")] * (FINDOC_MAX_PAGES + 1)))
    assert r.status_code == 422 and r.json()["error"]["code"] == "too_many_pages"
    assert post(client, b"not a pdf").status_code == 415
    assert client.app.state.llm.calls == []  # none of these reached the model


def test_llm_unavailable_is_refused_before_any_reading(monkeypatch) -> None:
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                     reranker_loader=lambda: fake_reranker()[0], llm_loader=lambda: None, ocr_loader=lambda: None)
    with TestClient(app, client=LOOPBACK_CLIENT) as c:
        r = post(c, (FIXTURES / "s01_native.pdf").read_bytes())
        assert r.status_code == 503 and r.json()["error"]["code"] == "llm_unavailable"
        status = c.get("/financial/status").json()
        assert status.pop("bank_statement")["max_pages"] == 80  # Phase 15 block, additive (tests/test_findoc_bank_api.py checks it)
        assert status == {"ocr": {"available": False, "language": None, "dpi": None, "active": 0, "waiting": 0, "max_waiting": 4},
                          "llm_configured": False, "llm_provider": None, "llm_model": None, "max_pages": FINDOC_MAX_PAGES, "max_output_tokens": FINDOC_MAX_OUTPUT_TOKENS}


def test_status_reports_a_configured_ocr_without_its_path(tmp_path) -> None:
    (tmp_path / "eng.traineddata").write_bytes(b"")
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                     reranker_loader=lambda: fake_reranker()[0], llm_loader=lambda: FakeLLM(), ocr_loader=lambda: OCRConfig(str(tmp_path), "eng", 300))
    with TestClient(app, client=LOOPBACK_CLIENT) as c:
        status = c.get("/financial/status").json()
        assert status["ocr"] == {**status["ocr"], "available": True, "language": "eng", "dpi": 300} and str(tmp_path) not in json.dumps(status)


def test_tessdata_loader_rules(monkeypatch, tmp_path) -> None:
    from app.config import OCR_TESSDATA_FALLBACK_ENV, OCR_TESSDATA_PATH_ENV
    from app.findoc.ocr import load_ocr_if_configured

    monkeypatch.setenv(OCR_TESSDATA_PATH_ENV, "")
    monkeypatch.setenv(OCR_TESSDATA_FALLBACK_ENV, "")
    assert load_ocr_if_configured() is None
    monkeypatch.setenv(OCR_TESSDATA_PATH_ENV, str(tmp_path))
    with pytest.raises(ValueError, match="eng.traineddata is not there"):
        load_ocr_if_configured()
    (tmp_path / "eng.traineddata").write_bytes(b"")
    cfg = load_ocr_if_configured()
    assert cfg is not None and cfg.language == "eng" and cfg.dpi == 300 and Path(cfg.tessdata) == tmp_path.resolve()
    monkeypatch.setenv(OCR_TESSDATA_PATH_ENV, "")
    monkeypatch.setenv(OCR_TESSDATA_FALLBACK_ENV, str(tmp_path))
    assert load_ocr_if_configured() is not None


def test_reader_gate_bounds_waiting_and_releases_in_the_worker_thread(client: TestClient) -> None:
    """Two slow reads in flight: the gate reports them; a third beyond max_waiting
    is refused with 503 ocr_busy; after they finish the gate is idle."""
    gate = client.app.state.ocr_gate
    gate.max_waiting = 0  # one active, nobody may wait
    release = threading.Event()

    def slow(*_a, **_k):
        release.wait(5)
        return []

    import app.findoc.api as fapi

    original = fapi.read_pages
    fapi.read_pages = slow
    try:
        pdf = build_pdf(text_page("x"))
        results = {}

        def first():
            results["first"] = post(client, pdf).status_code

        t = threading.Thread(target=first)
        t.start()
        for _ in range(50):
            if gate.stats["active"] == 1:
                break
            time.sleep(0.02)
        assert gate.stats["active"] == 1
        busy = post(client, pdf)
        assert busy.status_code == 503 and busy.json()["error"]["code"] == "ocr_busy"
        release.set()
        t.join(5)
        assert results["first"] == 200 and gate.stats == {"active": 0, "waiting": 0}
    finally:
        fapi.read_pages = original
        gate.max_waiting = 4


def test_cancelled_request_does_not_free_the_reader_slot_while_the_thread_reads(monkeypatch) -> None:
    """Same rule as the provider slot (tests/test_rag_cancellation.py): the reader slot is
    acquired and released inside the worker thread, so cancelling the request coroutine
    leaves the slot held until read_pages returns."""
    import asyncio

    from fastapi.concurrency import run_in_threadpool

    import app.findoc.api as fapi
    from app.inference import InferenceGate

    gate = InferenceGate(max_waiting=4, wait_timeout=5.0)
    started, release = threading.Event(), threading.Event()

    def blocking_read(data, ocr, max_pages):
        started.set()
        assert release.wait(5)
        return []

    monkeypatch.setattr(fapi, "read_pages", blocking_read)

    async def scenario():
        task = asyncio.create_task(run_in_threadpool(fapi._read_under_gate, gate, b"%PDF-", None))
        await asyncio.to_thread(started.wait, 5)
        assert gate.stats == {"active": 1, "waiting": 0}
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.2)
        assert gate.stats["active"] == 1, "reader slot released while the thread was still reading"
        release.set()
        for _ in range(50):
            if gate.stats["active"] == 0:
                break
            await asyncio.sleep(0.02)
        assert gate.stats == {"active": 0, "waiting": 0}

    asyncio.run(scenario())


def test_rag_schema_and_output_allowance_are_unchanged() -> None:
    assert LLM_MAX_OUTPUT_TOKENS == 1024 and set(rag.OUTPUT_SCHEMA["required"]) == {"status", "answer", "citations", "missing_information", "conflicts"}
