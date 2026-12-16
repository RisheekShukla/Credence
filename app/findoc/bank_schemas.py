"""Response models of POST /financial/bank-statement/extract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.findoc.schemas import DocumentReadModel, PageTextModel
from app.schemas import UsageModel


class HeaderFieldModel(BaseModel):
    value: str
    ref: str = Field(description="Line reference the value was read from.")


class PeriodModel(BaseModel):
    start: str
    end: str


class ColumnModel(BaseModel):
    role: Literal["date", "description", "reference", "debit", "credit", "amount", "balance"]
    x0: float
    x1: float
    header: str


class PageParseModel(BaseModel):
    page_number: int
    column_map: Literal["detected", "inherited", "none"]
    map_reason: str | None = Field(description="Why the page has no usable column map.")
    columns: list[ColumnModel] | None
    table_rows: int
    date_rows: int
    transactions: int
    continuation_rows: int
    unparsed_rows: int


class TransactionModel(BaseModel):
    index: int = Field(description="1-based position in document order.")
    page: int
    lines: list[str] = Field(description="Line references, the dated row first.")
    date_raw: str | None = Field(description="The date as printed.")
    date: str | None = Field(description="ISO date under the established format; null when the format is undetermined or the token does not fit it.")
    description: str
    reference: str | None
    debit: str | None
    credit: str | None
    amount: str | None = Field(description="Signed layout only: the printed signed amount.")
    balance: str | None
    direction: Literal["debit", "credit"] | None
    status: Literal["ok", "ambiguous"]
    issue: str | None
    source: Literal["deterministic", "fallback"]
    extended_by_fallback: bool = Field(description="Adjacent narration lines were attached by the verified fallback; date, amounts and balance are the parser's.")
    category: str | None = Field(description="Only with classify=true and a classified or uncertain result.")
    category_confidence: Literal["low", "medium", "high"] | None
    category_status: Literal["classified", "uncertain", "unclassified"] | None
    category_reason: str | None


class UnparsedRowModel(BaseModel):
    page: int
    ref: str
    text: str
    reason: str
    suspected_skipped_row: bool


class CoverageModel(BaseModel):
    pages_read: int
    pages_with_table: int
    pages_without_column_map: list[int]
    table_rows: int
    transactions_ok: int
    transactions_ambiguous: int
    continuation_rows: int
    unparsed_rows: list[UnparsedRowModel]
    suspected_skipped_rows: int
    completeness: Literal["complete", "partial"]
    reasons: list[str]
    note: str


class BalanceModel(BaseModel):
    kind: str
    page: int
    ref: str
    value: str | None


class StepModel(BaseModel):
    transaction: int
    ref: str
    result: Literal["pass", "fail", "not_checked"]
    expected: str | None
    reported: str | None
    difference: str | None
    reason: str | None


class LevelModel(BaseModel):
    checked: int
    passed: int
    failed: list[StepModel]
    not_checked: list[StepModel]


class GlobalCheckModel(BaseModel):
    result: Literal["pass", "fail", "not_checked"]
    opening: str | None
    total_credits: str | None
    total_debits: str | None
    computed_closing: str | None
    reported_closing: str | None
    difference: str | None
    reason: str | None
    transactions_summed: int


class BankReconciliationModel(BaseModel):
    running: LevelModel
    page_transitions: LevelModel
    global_check: GlobalCheckModel
    consistent: bool = Field(description="Every check that ran passed and the global check ran. Consistency of the printed figures, not completeness.")
    note: str


class TotalsModel(BaseModel):
    transactions: int
    credits: int
    debits: int
    total_credits: str
    total_debits: str
    net: str


class ExtremeModel(BaseModel):
    index: int
    amount: str
    description: str


class AggregatesModel(BaseModel):
    basis: TotalsModel
    excluded_ambiguous: int
    excluded_unparsed_rows: int
    by_month: dict[str, TotalsModel]
    undated: int
    by_category: dict[str, TotalsModel] | None
    unclassified: int | None
    largest_credit: ExtremeModel | None
    largest_debit: ExtremeModel | None
    note: str


class ProviderCallModel(BaseModel):
    purpose: Literal["fallback", "classify"]
    target: str = Field(description="page <n> or batch <n>.")
    model: str | None
    usage: UsageModel | None
    latency_ms: float | None
    error: str | None = Field(description="Error class when the call failed; the request continued.")


class FallbackPageModel(BaseModel):
    page: int
    candidates: list[str]
    accepted: int
    extended: int = Field(description="Parsed transactions whose narration gained adjacent lines (values unchanged).")
    rejected: list[dict[str, object]]
    error: str | None


class FallbackModel(BaseModel):
    requested: bool
    pages_eligible: list[int]
    pages_attempted: list[int]
    pages_skipped: list[int] = Field(description="Eligible pages not attempted: cap, deadline or call budget.")
    accepted: int
    extended: int
    rejected: int
    pages: list[FallbackPageModel]


class ClassificationModel(BaseModel):
    requested: bool
    eligible: int
    batches_total: int
    batches_done: int
    classified: int
    uncertain: int
    unclassified: int
    budget_exhausted: bool
    categories: list[str]


class UnfinishedModel(BaseModel):
    stage: Literal["read", "fallback", "classify"]
    detail: str


class DeadlineModel(BaseModel):
    seconds: float
    soft: bool = Field(description="Always true: checked between stages and batches, never mid-OCR or mid-provider-call. Not a wall-clock guarantee.")
    expired: bool
    elapsed_ms: float


class BankTimingsModel(BaseModel):
    read_queue: float
    read: float
    layout: float
    parse: float
    fallback: float
    classify: float
    reconcile: float
    total: float


class BankStatementExtractionResponse(BaseModel):
    filename: str | None
    status: Literal["extracted", "extracted_with_issues", "partial", "not_a_bank_statement", "no_text"]
    unfinished: list[UnfinishedModel] = Field(description="Stages the soft deadline, a cap or the call budget cut short; non-empty only for status partial.")
    document: DocumentReadModel
    text: list[PageTextModel] | None
    layout: Literal["split", "signed"] | None
    date_format: str
    period: PeriodModel | None
    currency: str | None
    fields: dict[str, HeaderFieldModel]
    pages: list[PageParseModel]
    balances: list[BalanceModel]
    transactions: list[TransactionModel]
    coverage: CoverageModel | None
    reconciliation: BankReconciliationModel | None
    aggregates: AggregatesModel | None
    fallback: FallbackModel
    classification: ClassificationModel
    provider_calls: list[ProviderCallModel]
    provider_calls_max: int
    deadline: DeadlineModel
    timings_ms: BankTimingsModel
