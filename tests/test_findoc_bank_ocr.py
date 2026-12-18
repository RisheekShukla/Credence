"""Real OCR (marker `ocr`) on the scanned bank-statement fixtures: the scanned
twin of a statement must parse to the same transactions as its native twin,
through the endpoint, with the pages read in batches under the OCR gate."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from pathlib import Path

from app.findoc.ocr import OCRConfig
from app.main import create_app
from tests import conftest
from tests.bank_fixtures import pdf_bytes
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.fake_llm import FakeLLM
from tests.fake_reranker import fake_reranker

pytestmark = pytest.mark.ocr

URL = "/financial/bank-statement/extract"


@pytest.fixture(scope="module")
def ocr_client() -> TestClient:
    folder = conftest.OCR_TESSDATA_FROM_ENV
    if not folder or not (Path(folder) / "eng.traineddata").is_file():
        pytest.skip("OCR_TESSDATA_PATH (or TESSDATA_PREFIX) with eng.traineddata is required for the ocr tests")
    ocr = OCRConfig(tessdata=str(Path(folder).resolve()), language="eng", dpi=300)
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                     reranker_loader=lambda: fake_reranker()[0], llm_loader=lambda: FakeLLM(), ocr_loader=lambda: ocr)
    with TestClient(app, client=LOOPBACK_CLIENT) as client:
        yield client


def post(client: TestClient, pdf: bytes, **params):
    return client.post(URL, files={"file": ("statement.pdf", pdf, "application/pdf")}, params=params)


def strip(t: dict) -> tuple:
    return (t["date"], t["debit"], t["credit"], t["balance"], t["status"])


@pytest.mark.parametrize("pid", ["b01", "b03", "b10"])
def test_scanned_statement_matches_its_native_twin(ocr_client: TestClient, pid: str) -> None:
    native = post(ocr_client, pdf_bytes(pid, "native")).json()
    scanned = post(ocr_client, pdf_bytes(pid, "scanned")).json()
    assert scanned["document"]["pages_ocr"] == scanned["document"]["pages"] and native["document"]["pages_ocr"] == 0
    assert scanned["status"] == native["status"]
    assert [strip(t) for t in scanned["transactions"]] == [strip(t) for t in native["transactions"]]
    assert scanned["coverage"]["completeness"] == native["coverage"]["completeness"]
    assert scanned["reconciliation"]["consistent"] == native["reconciliation"]["consistent"]
    assert scanned["reconciliation"]["global_check"]["result"] == native["reconciliation"]["global_check"]["result"]
    assert scanned["document"]["ocr_ms_total"] > 0 and all(p["ocr_ms"] for p in scanned["document"]["page_details"])
    print(f"{pid}: OCR {scanned['document']['ocr_ms_total']:.0f} ms for {scanned['document']['pages']} page(s); "
          f"descriptions equal on {sum(a['description'] == b['description'] for a, b in zip(scanned['transactions'], native['transactions']))}/{len(native['transactions'])} transactions")


def test_ocr_may_normalise_a_corrupted_glyph_into_a_valid_digit(ocr_client: TestClient) -> None:
    """Known limitation, recorded rather than hidden: the native b06 prints the
    debit `1O,250.00` (letter O) and is ambiguous; Tesseract reads the scan as
    `10,250.00`, a complete monetary value on the line, so the scanned variant
    is `extracted` and reconciles. Line verification cannot see an OCR misread
    that happens to be a valid number (here the value is even right); only the
    ground truth can, which is why the evaluation reports the scanned b06 as
    disagreeing with the planted outcome."""
    native = post(ocr_client, pdf_bytes("b06", "native")).json()
    scanned = post(ocr_client, pdf_bytes("b06", "scanned")).json()
    assert native["transactions"][2]["status"] == "ambiguous" and native["status"] == "extracted_with_issues"
    t3 = scanned["transactions"][2]
    print(f"b06 scanned: transaction 3 read as debit={t3['debit']} status={t3['status']} ({scanned['status']})")
    if t3["status"] == "ok":  # what the current engine does; a stricter engine may keep it ambiguous
        assert t3["debit"] == "10250.00" and scanned["status"] == "extracted" and scanned["reconciliation"]["consistent"]
    else:
        assert scanned["status"] == "extracted_with_issues"
