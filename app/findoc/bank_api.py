"""POST /financial/bank-statement/extract. Stateless.

Flow per request:

  upload checks → inspect (one short lock hold: page count, OCR need, pixel
  limit, OCR-page cap, OCR availability; nothing rendered) → pages read in
  batches of BANKSTMT_READ_BATCH, each batch one worker-thread slot of the OCR
  gate and one lock hold, the soft deadline checked between batches → layout
  reconstruction → deterministic parse (dates, column maps, transactions,
  balances, coverage) → optional verified LLM fallback, page by page →
  optional classification, batch by batch → Decimal reconciliation →
  aggregates → response.

The deadline is SOFT: it is checked before every stage and batch and never
interrupts an OCR render or a provider call. When it expires the response is
200 with status "partial" and `unfinished` names what was not done; coverage
and reconciliation describe only what was read. Provider calls (fallback +
classification) are capped per request; a cap or budget hit is reported the
same way, never silently. Resource ownership is the salary-slip endpoint's:
reader slot acquired/released in the worker thread, provider slot released by
the future's done-callback (a cancelled request frees neither early)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool

from app import config
from app.api import generate_bounded
from app.errors import OCRBusyError, TooManyTransactionsError
from app.findoc import aggregate as agg
from app.findoc import bank_fallback, bank_reconcile, bank_statement, classify
from app.findoc.api import PdfUpload, _document, _llm, _ocr, _ocr_gate
from app.findoc.bank_schemas import (
    AggregatesModel,
    BalanceModel,
    BankReconciliationModel,
    BankStatementExtractionResponse,
    BankTimingsModel,
    ClassificationModel,
    ColumnModel,
    CoverageModel,
    DeadlineModel,
    ExtremeModel,
    FallbackModel,
    FallbackPageModel,
    GlobalCheckModel,
    HeaderFieldModel,
    LevelModel,
    PageParseModel,
    PeriodModel,
    ProviderCallModel,
    StepModel,
    TotalsModel,
    TransactionModel,
    UnfinishedModel,
    UnparsedRowModel,
)
from app.findoc.layout import Line, reconstruct, render_lines
from app.findoc.ocr import Inspection, OCRConfig, PageWords, inspect, read_pages_range
from app.findoc.schemas import PageTextModel
from app.inference import InferenceGate, InferenceQueueFullError, InferenceQueueTimeoutError
from app.llm import LLMClient, LLMError
from app.schemas import ErrorResponse, UsageModel
from app.upload import check_declared_content_type, check_pdf_signature, read_upload_limited

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/financial", tags=["financial"])

_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    400: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 415: {"model": ErrorResponse},
    422: {"model": ErrorResponse, "description": "corrupted_pdf, encrypted_pdf, too_many_pages, too_many_ocr_pages, page_too_large, too_many_transactions."},
    502: {"model": ErrorResponse, "description": "ocr_failed."},
    503: {"model": ErrorResponse, "description": "ocr_unavailable, ocr_busy, llm_unavailable (only with classify or allow_fallback)."},
}


class Deadline:
    """Soft processing deadline: callers ask `expired` at stage and batch boundaries."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.started = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    @property
    def expired(self) -> bool:
        return time.perf_counter() - self.started >= self.seconds


@dataclass
class CallLog:
    max_calls: int
    calls: list[ProviderCallModel] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return self.max_calls - len(self.calls)


def _gate_run(gate: InferenceGate, work):
    try:
        return gate.run(work)
    except (InferenceQueueFullError, InferenceQueueTimeoutError) as exc:
        raise OCRBusyError("The document reader is busy; retry shortly.") from exc


def _inspect_under_gate(gate: InferenceGate, data: bytes, ocr: OCRConfig | None) -> tuple[Inspection, float]:
    started = time.perf_counter()
    queue_ms = 0.0

    def work() -> Inspection:
        nonlocal queue_ms
        queue_ms = (time.perf_counter() - started) * 1000
        return inspect(data, config.BANKSTMT_MAX_PAGES, config.BANKSTMT_MAX_OCR_PAGES, ocr)

    return _gate_run(gate, work), queue_ms


def _read_batch_under_gate(gate: InferenceGate, data: bytes, ocr: OCRConfig | None, first: int, last: int) -> tuple[list[PageWords], float]:
    started = time.perf_counter()
    queue_ms = 0.0

    def work() -> list[PageWords]:
        nonlocal queue_ms
        queue_ms = (time.perf_counter() - started) * 1000
        return read_pages_range(data, ocr, first, last)

    return _gate_run(gate, work), queue_ms


async def _call(state, llm: LLMClient, prompt, schema, purpose: str, target: str, log: CallLog):
    """One provider call recorded in the log; returns the LLMResult or None after a provider failure
    (logged with class + HTTP code, never the prompt)."""
    try:
        result, _ = await generate_bounded(state, llm, prompt, response_schema=schema, max_output_tokens=config.BANKSTMT_MAX_OUTPUT_TOKENS)
    except LLMError as exc:
        logger.warning("bank statement %s %s: %s: %s", purpose, target, type(exc).__name__, exc)
        log.calls.append(ProviderCallModel(purpose=purpose, target=target, model=None, usage=None, latency_ms=None, error=type(exc).__name__))  # type: ignore[arg-type]
        return None
    log.calls.append(ProviderCallModel(purpose=purpose, target=target, model=result.model, usage=UsageModel(**vars(result.usage)), latency_ms=result.latency_ms, error=None))  # type: ignore[arg-type]
    return result


def _fmt(value) -> str | None:
    return None if value is None else f"{value:.2f}"


def _transaction_model(t: bank_statement.Transaction, c: classify.Classification | None) -> TransactionModel:
    return TransactionModel(index=t.index, page=t.page, lines=list(t.lines), date_raw=t.date_raw, date=t.date.isoformat() if t.date else None,
                            description=t.description, reference=t.reference, debit=_fmt(t.debit), credit=_fmt(t.credit), amount=_fmt(t.amount),
                            balance=_fmt(t.balance), direction=t.direction, status=t.status, issue=t.issue, source=t.source, extended_by_fallback=t.extended_by_fallback,
                            category=c.category if c else None, category_confidence=c.confidence if c else None, category_status=c.status if c else None,
                            category_reason=c.reason if c else None)


def _level(level: bank_reconcile.LevelSummary) -> LevelModel:
    return LevelModel(checked=level.checked, passed=level.passed, failed=[StepModel(**vars(s)) for s in level.failed], not_checked=[StepModel(**vars(s)) for s in level.not_checked])


def _totals(t: agg.Totals) -> TotalsModel:
    return TotalsModel(**vars(t))


@router.post("/bank-statement/extract", response_model=BankStatementExtractionResponse, responses=_ERROR_RESPONSES)
async def extract_bank_statement(
    request: Request,
    file: PdfUpload,
    include_text: Annotated[bool, Query(description="Return the reconstructed lines of every page.")] = False,
    classify_transactions: Annotated[bool, Query(alias="classify", description="Label parsed transactions with the LLM, in batches (opt-in, costs provider calls).")] = False,
    allow_fallback: Annotated[bool, Query(description="Let the LLM transcribe rows the parser could not read, verified against the page (opt-in, costs provider calls).")] = False,
    deadline_seconds: Annotated[float, Query(gt=0, le=config.BANKSTMT_REQUEST_DEADLINE_SECONDS, description="Soft processing deadline.")] = config.BANKSTMT_REQUEST_DEADLINE_SECONDS,
    max_provider_calls: Annotated[int, Query(ge=1, le=config.BANKSTMT_MAX_PROVIDER_CALLS, description="Cap on fallback + classification calls for this request.")] = config.BANKSTMT_MAX_PROVIDER_CALLS,
) -> BankStatementExtractionResponse:
    t0 = time.perf_counter()
    deadline = Deadline(deadline_seconds)
    check_declared_content_type(file.content_type)
    data = await read_upload_limited(file, config.MAX_UPLOAD_BYTES)
    check_pdf_signature(data)
    llm: LLMClient | None = _llm(request) if (classify_transactions or allow_fallback) else None  # 503 before any reading when the model is needed
    gate, ocr = _ocr_gate(request), _ocr(request)
    log = CallLog(max_provider_calls)
    unfinished: list[UnfinishedModel] = []
    timings = {"read_queue": 0.0, "read": 0.0, "layout": 0.0, "parse": 0.0, "fallback": 0.0, "classify": 0.0, "reconcile": 0.0}

    # --- read ---------------------------------------------------------------------------------------
    t = time.perf_counter()
    inspection, queue_ms = await run_in_threadpool(_inspect_under_gate, gate, data, ocr)
    timings["read_queue"] += queue_ms
    pages: list[PageWords] = []
    for first in range(1, inspection.page_count + 1, config.BANKSTMT_READ_BATCH):
        if deadline.expired:
            unfinished.append(UnfinishedModel(stage="read", detail=f"pages {first}-{inspection.page_count} not read: deadline"))
            break
        batch, queue_ms = await run_in_threadpool(_read_batch_under_gate, gate, data, ocr, first, min(first + config.BANKSTMT_READ_BATCH - 1, inspection.page_count))
        timings["read_queue"] += queue_ms
        pages.extend(batch)
    fully_read = len(pages) == inspection.page_count
    timings["read"] = (time.perf_counter() - t) * 1000 - timings["read_queue"]

    t = time.perf_counter()
    lines: list[list[Line]] = [reconstruct(p.page_number, p.words) for p in pages]
    timings["layout"] = (time.perf_counter() - t) * 1000
    text = [PageTextModel(page_number=p.page_number, lines=render_lines(ls).splitlines()) for p, ls in zip(pages, lines)] if include_text else None

    def finish(status: str, statement: bank_statement.Statement | None, recon=None, aggregates=None, classifications=None, fallback_model=None, class_model=None):
        total = (time.perf_counter() - t0) * 1000
        is_statement = statement is not None and statement.is_statement
        return BankStatementExtractionResponse(
            filename=file.filename, status="partial" if unfinished else status, unfinished=unfinished, document=_document(pages, lines), text=text,
            layout=statement.layout if statement else None, date_format=statement.date_format if statement else "undetermined",
            period=PeriodModel(start=statement.period.start.isoformat(), end=statement.period.end.isoformat()) if statement and statement.period else None,
            currency=statement.currency if statement else None,
            fields={k: HeaderFieldModel(value=v.value, ref=v.ref) for k, v in statement.fields.items()} if statement else {},
            pages=[PageParseModel(page_number=p.page, column_map=p.map_status, map_reason=p.map_reason,
                                  columns=[ColumnModel(role=c.role, x0=c.x0, x1=c.x1, header=c.header) for c in p.column_map.columns] if p.column_map else None,
                                  table_rows=p.table_rows, date_rows=p.date_rows, transactions=len(p.transactions), continuation_rows=p.continuation_rows, unparsed_rows=len(p.unparsed))
                   for p in statement.pages if p.page] if statement else [],
            balances=[BalanceModel(kind=b.kind, page=b.page, ref=b.ref, value=_fmt(b.value)) for b in statement.balances] if statement else [],
            transactions=[_transaction_model(tx, (classifications or {}).get(tx.index)) for tx in statement.transactions] if statement else [],
            coverage=CoverageModel(**{**vars(statement.coverage), "unparsed_rows": [UnparsedRowModel(**vars(u)) for u in statement.coverage.unparsed_rows]}) if is_statement else None,
            reconciliation=BankReconciliationModel(running=_level(recon.running), page_transitions=_level(recon.page_transitions),
                                                   global_check=GlobalCheckModel(**vars(recon.global_check)), consistent=recon.consistent, note=recon.note) if recon else None,
            aggregates=AggregatesModel(basis=_totals(aggregates.basis), excluded_ambiguous=aggregates.excluded_ambiguous, excluded_unparsed_rows=aggregates.excluded_unparsed_rows,
                                       by_month={k: _totals(v) for k, v in aggregates.by_month.items()}, undated=aggregates.undated,
                                       by_category={k: _totals(v) for k, v in aggregates.by_category.items()} if aggregates.by_category is not None else None,
                                       unclassified=aggregates.unclassified,
                                       largest_credit=ExtremeModel(**vars(aggregates.largest_credit)) if aggregates.largest_credit else None,
                                       largest_debit=ExtremeModel(**vars(aggregates.largest_debit)) if aggregates.largest_debit else None, note=aggregates.note) if aggregates else None,
            fallback=fallback_model or FallbackModel(requested=allow_fallback, pages_eligible=[], pages_attempted=[], pages_skipped=[], accepted=0, extended=0, rejected=0, pages=[]),
            classification=class_model or ClassificationModel(requested=classify_transactions, eligible=0, batches_total=0, batches_done=0, classified=0, uncertain=0, unclassified=0,
                                                              budget_exhausted=False, categories=list(classify.CATEGORIES)),
            provider_calls=log.calls, provider_calls_max=log.max_calls,
            deadline=DeadlineModel(seconds=deadline.seconds, soft=True, expired=deadline.expired, elapsed_ms=deadline.elapsed_ms),
            timings_ms=BankTimingsModel(**timings, total=total),
        )

    if not any(lines):
        return finish("no_text", None)  # "partial" when the deadline stopped the reading before any page

    # --- parse --------------------------------------------------------------------------------------
    t = time.perf_counter()
    statement = bank_statement.parse(lines, [inspection.widths[p.page_number - 1] for p in pages])
    timings["parse"] = (time.perf_counter() - t) * 1000
    if not statement.is_statement:
        return finish("not_a_bank_statement", statement)
    if len(statement.transactions) > config.BANKSTMT_MAX_TRANSACTIONS:
        raise TooManyTransactionsError(f"{len(statement.transactions)} transactions parsed; this endpoint accepts at most {config.BANKSTMT_MAX_TRANSACTIONS}.")

    # --- fallback -----------------------------------------------------------------------------------
    t = time.perf_counter()
    eligible = [p for p in statement.pages if p.page and bank_fallback.candidates(p)]
    fb_pages: list[FallbackPageModel] = []
    attempted: list[int] = []
    skipped: list[int] = []
    if allow_fallback and eligible:
        for i, page in enumerate(eligible):
            if i >= config.BANKSTMT_MAX_FALLBACK_PAGES:
                skipped.append(page.page)
                continue
            if deadline.expired:
                skipped.append(page.page)
                unfinished.append(UnfinishedModel(stage="fallback", detail=f"page {page.page} not attempted: deadline"))
                continue
            if log.remaining <= 0:
                skipped.append(page.page)
                unfinished.append(UnfinishedModel(stage="fallback", detail=f"page {page.page} not attempted: provider call budget exhausted"))
                continue
            cands = bank_fallback.candidates(page)
            attempted.append(page.page)
            page_lines = lines[page.page - 1]
            result = await _call(request.app.state, llm, bank_fallback.build_prompt(page_lines, cands), bank_fallback.OUTPUT_SCHEMA, "fallback", f"page {page.page}", log)
            if result is None:
                fb_pages.append(FallbackPageModel(page=page.page, candidates=cands, accepted=0, extended=0, rejected=[], error=log.calls[-1].error))
                continue
            try:
                generated = bank_fallback.parse_generated(result.text)
            except LLMError as exc:
                fb_pages.append(FallbackPageModel(page=page.page, candidates=cands, accepted=0, extended=0, rejected=[], error=type(exc).__name__))
                continue
            outcome = bank_fallback.apply(generated, page, page_lines, statement.date_format, statement.period)
            fb_pages.append(FallbackPageModel(page=page.page, candidates=cands, accepted=len(outcome.accepted), extended=len(outcome.extended),
                                              rejected=[{"lines": list(r.lines), "reason": r.reason} for r in outcome.rejected], error=None))
        if len(eligible) > config.BANKSTMT_MAX_FALLBACK_PAGES:
            unfinished.append(UnfinishedModel(stage="fallback", detail=f"{len(eligible) - config.BANKSTMT_MAX_FALLBACK_PAGES} eligible page(s) beyond the {config.BANKSTMT_MAX_FALLBACK_PAGES}-page cap"))
        bank_statement.refresh(statement, fully_read)
    fallback_model = FallbackModel(requested=allow_fallback, pages_eligible=[p.page for p in eligible], pages_attempted=attempted, pages_skipped=skipped,
                                   accepted=sum(p.accepted for p in fb_pages), extended=sum(p.extended for p in fb_pages), rejected=sum(len(p.rejected) for p in fb_pages), pages=fb_pages)
    timings["fallback"] = (time.perf_counter() - t) * 1000
    if not fully_read:
        statement.coverage = bank_statement.coverage(statement.pages, fully_read)

    # --- classification -----------------------------------------------------------------------------
    t = time.perf_counter()
    classifications: dict[int, classify.Classification] | None = None
    batches = classify.batches(statement.transactions, config.BANKSTMT_CLASSIFY_BATCH) if classify_transactions else []
    done = 0
    budget_exhausted = False
    if classify_transactions:
        classifications = {}
        for n, batch in enumerate(batches, start=1):
            if deadline.expired:
                classifications.update(classify.failed(batch, "deadline"))
                continue
            if log.remaining <= 0:
                classifications.update(classify.failed(batch, "provider call budget exhausted"))
                budget_exhausted = True
                continue
            result = await _call(request.app.state, llm, classify.build_prompt(batch), classify.OUTPUT_SCHEMA, "classify", f"batch {n}", log)
            if result is None:
                classifications.update(classify.failed(batch, f"batch failed: {log.calls[-1].error}"))
                continue
            try:
                classifications.update(classify.apply(classify.parse_generated(result.text), batch))
            except LLMError as exc:
                classifications.update(classify.failed(batch, f"batch failed: {type(exc).__name__}"))
                continue
            done += 1
        if done < len(batches):
            unfinished.append(UnfinishedModel(stage="classify", detail=f"{len(batches) - done} of {len(batches)} batch(es) not classified"
                                              + (": provider call budget exhausted" if budget_exhausted else "")))
    counts = {s: sum(1 for c in (classifications or {}).values() if c.status == s) for s in ("classified", "uncertain", "unclassified")}
    class_model = ClassificationModel(requested=classify_transactions, eligible=sum(len(b) for b in batches), batches_total=len(batches), batches_done=done,
                                      budget_exhausted=budget_exhausted, categories=list(classify.CATEGORIES), **counts)
    timings["classify"] = (time.perf_counter() - t) * 1000

    # --- reconciliation and aggregates ------------------------------------------------------------
    t = time.perf_counter()
    recon = bank_reconcile.reconcile(statement, fully_read)
    aggregates = agg.aggregate(statement.transactions, len(statement.coverage.unparsed_rows), classifications)
    timings["reconcile"] = (time.perf_counter() - t) * 1000

    if unfinished:
        status = "partial"
    elif statement.coverage.completeness == "complete" and recon.consistent:
        status = "extracted"
    else:
        status = "extracted_with_issues"
    return finish(status, statement, recon, aggregates, classifications, fallback_model, class_model)
