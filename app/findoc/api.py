"""Financial endpoints: POST /financial/salary-slip/extract, GET /financial/status
(POST /financial/bank-statement/extract lives in app/findoc/bank_api.py).

Stateless: nothing is persisted. Flow per request:

  upload checks (shared with /documents) → page reader in a worker thread under
  the OCR gate (bounded queue) and the global PyMuPDF lock → layout
  reconstruction (pure) → no words → 200 no_text without a provider call →
  prompt → provider call through the same bounded, cancellation-safe
  `generate_bounded` as /rag/answer (its own schema and output allowance) →
  parse → verify every value on its cited line → Decimal reconciliation →
  response.

Resource ownership: the reader slot is acquired and released inside the worker
thread (InferenceGate), the provider slot by the future's done-callback
(generate_bounded); a cancelled request can free neither early."""

from __future__ import annotations

import time
from typing import Annotated

from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api import generate_bounded
from app import config
from app.config import FINDOC_MAX_OUTPUT_TOKENS, FINDOC_MAX_PAGES, MAX_UPLOAD_BYTES
from app.errors import OCRBusyError
from app.findoc import salary_slip
from app.findoc.layout import Line, reconstruct, render_lines
from app.findoc.ocr import OCRConfig, PageWords, read_pages
from app.findoc.schemas import (
    BankStatementLimitsModel,
    CheckModel,
    DocumentReadModel,
    FieldModel,
    FinancialStatusResponse,
    FindocTimingsModel,
    LineItemModel,
    OCRStatusModel,
    PageReadModel,
    PageTextModel,
    ReconciliationModel,
    SalarySlipExtractionResponse,
    SourceModel,
)
from app.inference import InferenceGate, InferenceQueueFullError, InferenceQueueTimeoutError
from app.llm import LLMClient, LLMUnavailableError
from app.schemas import ErrorResponse, GenerationModel, UsageModel
from app.upload import check_declared_content_type, check_pdf_signature, read_upload_limited

router = APIRouter(prefix="/financial", tags=["financial"])

_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    400: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 415: {"model": ErrorResponse},
    422: {"model": ErrorResponse, "description": "corrupted_pdf, encrypted_pdf, too_many_pages."},
    502: {"model": ErrorResponse, "description": "ocr_failed, or the LLM provider failed / answered badly."},
    503: {"model": ErrorResponse, "description": "ocr_unavailable, ocr_busy, llm_unavailable, llm_quota_exceeded."},
    504: {"model": ErrorResponse, "description": "llm_timeout."},
}

PdfUpload = Annotated[UploadFile, File(description=f"A single PDF file, max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB and {FINDOC_MAX_PAGES} pages.")]


def _ocr(request: Request) -> OCRConfig | None:
    return request.app.state.ocr


def _ocr_gate(request: Request) -> InferenceGate:
    return request.app.state.ocr_gate


def _llm(request: Request) -> LLMClient:
    llm = request.app.state.llm
    if llm is None:
        raise LLMUnavailableError("no LLM provider configured (LLM_PROVIDER=none or no API key)")
    return llm


def _read_under_gate(gate: InferenceGate, data: bytes, ocr: OCRConfig | None) -> tuple[list[PageWords], float]:
    """Worker thread: wait for the reader slot (bounded), then read under the PyMuPDF lock."""
    started = time.perf_counter()
    queue_ms = 0.0

    def work() -> list[PageWords]:
        nonlocal queue_ms
        queue_ms = (time.perf_counter() - started) * 1000
        return read_pages(data, ocr, FINDOC_MAX_PAGES)

    try:
        pages = gate.run(work)
    except (InferenceQueueFullError, InferenceQueueTimeoutError) as exc:
        raise OCRBusyError("The document reader is busy; retry shortly.") from exc
    return pages, queue_ms


def _source(s: salary_slip.Source | None) -> SourceModel | None:
    return None if s is None else SourceModel(page=s.page, line=s.line, ref=s.ref, text=s.text)


def _field(f: salary_slip.FieldResult) -> FieldModel:
    return FieldModel(value=f.value, normalized=f.normalized, source=_source(f.source), verified=f.verified, issue=f.issue, missing=f.missing)


def _item(i: salary_slip.LineItemResult) -> LineItemModel:
    return LineItemModel(kind=i.kind, label=i.label, amount=i.amount, normalized=i.normalized, source=_source(i.source),
                         label_verified=i.label_verified, amount_verified=i.amount_verified, issue=i.issue)


def _document(pages: list[PageWords], lines: list[list[Line]]) -> DocumentReadModel:
    return DocumentReadModel(
        pages=len(pages), pages_native=sum(1 for p in pages if p.source == "native"), pages_ocr=sum(1 for p in pages if p.source == "ocr"),
        ocr_ms_total=sum(p.ocr_ms or 0.0 for p in pages),
        page_details=[PageReadModel(page_number=p.page_number, source=p.source, words=len(p.words), lines=len(ls), native_chars=p.native_chars, ocr_ms=p.ocr_ms)
                      for p, ls in zip(pages, lines)],
    )


@router.post("/salary-slip/extract", response_model=SalarySlipExtractionResponse, responses=_ERROR_RESPONSES)
async def extract_salary_slip(
    request: Request,
    file: PdfUpload,
    include_text: Annotated[bool, Query(description="Return the reconstructed lines exactly as shown to the model.")] = False,
) -> SalarySlipExtractionResponse:
    t0 = time.perf_counter()
    check_declared_content_type(file.content_type)
    data = await read_upload_limited(file, MAX_UPLOAD_BYTES)
    check_pdf_signature(data)
    llm = _llm(request)  # 503 before any OCR work: a document reader without a model to feed is wasted time

    pages, queue_ms = await run_in_threadpool(_read_under_gate, _ocr_gate(request), data, _ocr(request))
    t_read = time.perf_counter()
    lines = [reconstruct(p.page_number, p.words) for p in pages]
    t_layout = time.perf_counter()
    text = [PageTextModel(page_number=p.page_number, lines=render_lines(ls).splitlines()) for p, ls in zip(pages, lines)] if include_text else None

    def timings(**kw: float) -> FindocTimingsModel:
        return FindocTimingsModel(read_queue=queue_ms, read=(t_read - t0) * 1000 - queue_ms, layout=(t_layout - t_read) * 1000,
                                  total=(time.perf_counter() - t0) * 1000, **{k: kw.get(k, 0.0) for k in ("generation_queue", "generation", "verification")})

    if not any(lines):
        return SalarySlipExtractionResponse(
            filename=file.filename, status="no_text", document_type=None, document_type_reason=None, document=_document(pages, lines), text=text,
            fields={}, earnings=[], deductions=[], reconciliation=None, missing_fields=[], issues=["no text on any page"], generation=None, timings_ms=timings(),
        )

    prompt = salary_slip.build_prompt(lines)
    t_queue = time.perf_counter()
    result, gen_queue_ms = await generate_bounded(request.app.state, llm, prompt, response_schema=salary_slip.OUTPUT_SCHEMA, max_output_tokens=FINDOC_MAX_OUTPUT_TOKENS)
    t_generated = time.perf_counter()
    extraction = salary_slip.assemble(salary_slip.parse_generated(result.text), lines)
    t_verified = time.perf_counter()

    recon = extraction.reconciliation
    return SalarySlipExtractionResponse(
        filename=file.filename, status=extraction.status, document_type=extraction.document_type, document_type_reason=extraction.document_type_reason,
        document=_document(pages, lines), text=text,
        fields={name: _field(f) for name, f in extraction.fields.items()},
        earnings=[_item(i) for i in extraction.earnings], deductions=[_item(i) for i in extraction.deductions],
        reconciliation=ReconciliationModel(checks=[CheckModel(**vars(c)) for c in recon.checks], reconciled=recon.reconciled, note=recon.note) if recon else None,
        missing_fields=list(extraction.missing_fields), issues=list(extraction.issues),
        generation=GenerationModel(provider=llm.identity.provider, model=result.model, finish_reason=result.finish_reason, usage=UsageModel(**vars(result.usage)), latency_ms=result.latency_ms),
        timings_ms=timings(generation_queue=gen_queue_ms, generation=(t_generated - t_queue) * 1000 - gen_queue_ms, verification=(t_verified - t_generated) * 1000),
    )


@router.get("/status", response_model=FinancialStatusResponse)
async def financial_status(request: Request) -> FinancialStatusResponse:
    ocr, gate, llm = _ocr(request), _ocr_gate(request), request.app.state.llm
    stats = gate.stats
    return FinancialStatusResponse(
        ocr=OCRStatusModel(available=ocr is not None, language=ocr.language if ocr else None, dpi=ocr.dpi if ocr else None,
                           active=stats["active"], waiting=stats["waiting"], max_waiting=gate.max_waiting),
        llm_configured=llm is not None, llm_provider=llm.identity.provider if llm else None, llm_model=llm.identity.model if llm else None,
        max_pages=FINDOC_MAX_PAGES, max_output_tokens=FINDOC_MAX_OUTPUT_TOKENS,
        bank_statement=BankStatementLimitsModel(
            max_pages=config.BANKSTMT_MAX_PAGES, max_ocr_pages=config.BANKSTMT_MAX_OCR_PAGES, read_batch_pages=config.BANKSTMT_READ_BATCH,
            max_transactions=config.BANKSTMT_MAX_TRANSACTIONS, deadline_seconds=config.BANKSTMT_REQUEST_DEADLINE_SECONDS, deadline_soft=True,
            max_fallback_pages=config.BANKSTMT_MAX_FALLBACK_PAGES, classify_batch=config.BANKSTMT_CLASSIFY_BATCH,
            max_provider_calls=config.BANKSTMT_MAX_PROVIDER_CALLS, max_output_tokens=config.BANKSTMT_MAX_OUTPUT_TOKENS),
    )
