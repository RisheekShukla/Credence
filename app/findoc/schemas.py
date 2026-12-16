"""Response models of the financial endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas import GenerationModel


class SourceModel(BaseModel):
    page: int
    line: int = Field(description="1-based line number within the page (as reconstructed, see text).")
    ref: str = Field(description="p<page>:L<line>, the reference the model cited.")
    text: str = Field(description="The reconstructed line the value was checked against.")


class FieldModel(BaseModel):
    value: str | None = Field(description="As the model transcribed it (printed form); null when not on the slip.")
    normalized: str | None = Field(description="Amount as 85000.00, period as YYYY-MM, currency as ISO code; null when it could not be parsed.")
    source: SourceModel | None
    verified: bool | None = Field(description="True: the value is on the cited line (complete monetary value for amounts). False: it is not. Null: no value.")
    issue: str | None = Field(description="no_source_line | unknown_line | not_on_line | unparsed_amount | unparsed_period | unparsed_currency.")
    missing: bool


class LineItemModel(BaseModel):
    kind: Literal["earning", "deduction"]
    label: str
    amount: str = Field(description="As printed.")
    normalized: str | None
    source: SourceModel | None
    label_verified: bool
    amount_verified: bool
    issue: str | None


class CheckModel(BaseModel):
    name: str
    result: Literal["pass", "fail", "not_checked"]
    computed: str | None
    reported: str | None
    difference: str | None = Field(description="computed − reported; present only when both sides exist.")
    reason: str | None


class ReconciliationModel(BaseModel):
    checks: list[CheckModel]
    reconciled: bool = Field(description="Every check passed. Consistency of the printed figures, not proof of completeness.")
    note: str


class PageReadModel(BaseModel):
    page_number: int
    source: Literal["native", "ocr"]
    words: int
    lines: int
    native_chars: int
    ocr_ms: float | None


class DocumentReadModel(BaseModel):
    pages: int
    pages_native: int
    pages_ocr: int
    ocr_ms_total: float
    page_details: list[PageReadModel]


class PageTextModel(BaseModel):
    page_number: int
    lines: list[str] = Field(description="Reconstructed lines, `p<page>:L<n>: text`, exactly as shown to the model (before fencing).")


class FindocTimingsModel(BaseModel):
    read_queue: float = Field(description="Wait for the page-reader slot (OCR gate).")
    read: float = Field(description="Open, native extraction and OCR, under the global PyMuPDF lock.")
    layout: float
    generation_queue: float
    generation: float
    verification: float
    total: float


class SalarySlipExtractionResponse(BaseModel):
    filename: str | None
    status: Literal["extracted", "extracted_with_issues", "not_a_salary_slip", "no_text"]
    document_type: str | None = Field(description="The model's classification; null when the model was not called (no text).")
    document_type_reason: str | None
    document: DocumentReadModel
    text: list[PageTextModel] | None = Field(description="Only with include_text=true.")
    fields: dict[str, FieldModel]
    earnings: list[LineItemModel]
    deductions: list[LineItemModel]
    reconciliation: ReconciliationModel | None
    missing_fields: list[str]
    issues: list[str]
    generation: GenerationModel | None = Field(description="Null when the model was not called.")
    timings_ms: FindocTimingsModel


class OCRStatusModel(BaseModel):
    available: bool
    language: str | None
    dpi: int | None
    active: int
    waiting: int
    max_waiting: int


class BankStatementLimitsModel(BaseModel):
    max_pages: int
    max_ocr_pages: int
    read_batch_pages: int
    max_transactions: int
    deadline_seconds: float
    deadline_soft: bool = Field(description="Checked between stages and batches only; not a wall-clock guarantee.")
    max_fallback_pages: int
    classify_batch: int
    max_provider_calls: int
    max_output_tokens: int


class FinancialStatusResponse(BaseModel):
    ocr: OCRStatusModel
    llm_configured: bool
    llm_provider: str | None
    llm_model: str | None
    max_pages: int
    max_output_tokens: int
    bank_statement: BankStatementLimitsModel
