"""Real OCR through the Tesseract engine bundled in PyMuPDF (pytest -m ocr).
Needs OCR_TESSDATA_PATH (or TESSDATA_PREFIX) with eng.traineddata in the
environment when pytest starts. Checks the scanned fixtures read back the same
lines as their native twins, OCR timing is reported, and the endpoint runs the
scanned variant end to end with the fake LLM."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.findoc.layout import reconstruct, render_lines
from app.findoc.ocr import OCRConfig, read_pages
from app.main import create_app
from tests import conftest
from tests.fake_embedding import fake_model
from tests.fake_llm import FakeLLM
from tests.fake_reranker import fake_reranker
from tests.pdf_builders import build_pdf, scanned_page, text_page
from tests.test_findoc_extract import FIXTURES, post, s01_output

pytestmark = pytest.mark.ocr


@pytest.fixture(scope="module")
def ocr() -> OCRConfig:
    folder = conftest.OCR_TESSDATA_FROM_ENV
    if not folder or not (Path(folder) / "eng.traineddata").is_file():
        pytest.skip("OCR_TESSDATA_PATH with eng.traineddata not set")
    return OCRConfig(tessdata=str(Path(folder).resolve()), language="eng", dpi=300)


@pytest.mark.parametrize("slip", ["s01", "s03", "s07", "s10"])
def test_scanned_fixture_reads_back_its_native_lines(ocr: OCRConfig, slip: str) -> None:
    native = read_pages((FIXTURES / f"{slip}_native.pdf").read_bytes(), None)
    scanned = read_pages((FIXTURES / f"{slip}_scanned.pdf").read_bytes(), ocr)
    assert [p.source for p in native] == ["native"] * len(native) and [p.source for p in scanned] == ["ocr"] * len(scanned)
    assert all(p.ocr_ms and p.ocr_ms > 0 and p.native_chars == 0 for p in scanned)
    for n, s in zip(native, scanned):
        want = [l.text.replace(" | ", " ") for l in reconstruct(n.page_number, n.words)]
        got = [l.text.replace(" | ", " ") for l in reconstruct(s.page_number, s.words)]
        assert got == want, render_lines(reconstruct(s.page_number, s.words))
    print(f"{slip}: OCR {sum(p.ocr_ms for p in scanned):.0f} ms over {len(scanned)} page(s)")


def test_blank_scan_yields_no_words_not_an_error(ocr: OCRConfig) -> None:
    pages = read_pages(build_pdf(scanned_page()), ocr)
    assert pages[0].source == "ocr" and pages[0].words == ()


def test_endpoint_runs_the_scanned_variant_end_to_end(ocr: OCRConfig) -> None:
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                     reranker_loader=lambda: fake_reranker()[0], llm_loader=lambda: FakeLLM(), ocr_loader=lambda: ocr)
    with TestClient(app, client=conftest.LOOPBACK_CLIENT) as client:
        llm: FakeLLM = client.app.state.llm

        def respond(prompt):
            lines = {}
            for raw in prompt.evidence.splitlines():
                if raw.startswith("p") and ":L" in raw.split(" ", 1)[0]:
                    r, text = raw.split(": ", 1)
                    lines[r] = text
            return s01_output(lines)

        llm.responses.append(respond)
        r = post(client, (FIXTURES / "s01_scanned.pdf").read_bytes())
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "extracted" and body["document"]["pages_ocr"] == 1 and body["document"]["ocr_ms_total"] > 0
        assert body["reconciliation"]["reconciled"] and body["fields"]["net_salary"]["verified"]
        # Mixed document: a native page and a scanned page in one PDF.
        llm.responses.append({"document_type": "other", "document_type_reason": "notes", **{n: {"value": None, "line": None} for n in
                              ("employer_name", "employee_name", "employee_id", "pay_period", "currency", "gross_salary", "total_deductions", "net_salary")}, "earnings": [], "deductions": []})
        r = post(client, build_pdf(text_page("Notes page"), scanned_page()))
        assert r.status_code == 200 and [p["source"] for p in r.json()["document"]["page_details"]] == ["native", "ocr"]
