"""Request and response models for POST /financial/salary-credit-match (Phase 16)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.config import SALARY_MATCH_DAYS_AFTER, SALARY_MATCH_DAYS_BEFORE, SALARY_MATCH_MAX_DAYS_AFTER, SALARY_MATCH_MAX_DAYS_BEFORE
from app.findoc.bank_schemas import BankStatementExtractionResponse
from app.findoc.schemas import SalarySlipExtractionResponse


class SalaryCreditMatchRequest(BaseModel):
    salary_slip: SalarySlipExtractionResponse = Field(description="The body returned by POST /financial/salary-slip/extract, unchanged.")
    bank_statement: BankStatementExtractionResponse = Field(description="The body returned by POST /financial/bank-statement/extract, unchanged.")
    days_before: int = Field(SALARY_MATCH_DAYS_BEFORE, ge=0, le=SALARY_MATCH_MAX_DAYS_BEFORE,
                             description="Window start = last day of the pay period minus this many days. Experimental default.")
    days_after: int = Field(SALARY_MATCH_DAYS_AFTER, ge=0, le=SALARY_MATCH_MAX_DAYS_AFTER,
                            description="Window end = last day of the pay period plus this many days. Experimental default.")


class ProvenanceModel(BaseModel):
    salary_slip: Literal["caller_submitted"]
    bank_statement: Literal["caller_submitted"]
    independently_verified: Literal[False] = Field(description="Always false: the documents were not re-read by this endpoint.")
    note: str


class WindowModel(BaseModel):
    anchor: str = Field(description="Last day of the pay period.")
    start: str
    end: str
    days_before: int
    days_after: int


class UnreadableRowModel(BaseModel):
    ref: str
    kind: Literal["ambiguous_transaction", "undated_transaction", "unparsed_row"]
    detail: str


class WindowCoverageModel(BaseModel):
    status: Literal["complete", "incomplete"] = Field(description="Whether every day of the window lies inside the statement and no unreadable row sits in it. Says nothing about rows the statement itself omits.")
    reasons: list[str]
    statement_start: str | None
    statement_end: str | None
    period_source: Literal["printed", "observed", "none"]
    unreadable_in_window: list[UnreadableRowModel]


class SlipFactsModel(BaseModel):
    employee_name: str | None
    employer_name: str | None
    pay_period: str | None
    net_salary: str | None
    gross_salary: str | None
    currency: str | None


class StatementFactsModel(BaseModel):
    account_holder: str | None
    period_start: str | None
    period_end: str | None
    currency: str | None
    status: str
    completeness: str | None


class CandidateModel(BaseModel):
    transaction: int = Field(description="Transaction index in the submitted statement.")
    date: str
    description: str
    credit: str
    balance: str | None
    lines: list[str]
    amount_kind: Literal["net", "gross"]
    employer_evidence: Literal["present", "partial", "absent", "unknown"] = Field(description="Only present counts as evidence; partial (some of the employer's words) is diagnostic, partial matching is deferred.")
    salary_keyword: bool
    period_label: Literal["same_month", "other_month", "mixed", "absent"]
    balance_continuity: Literal["pass", "fail", "not_checked"] = Field(description="Previous balance + credit = this balance, recomputed from the submission.")
    balance_continuity_detail: str | None
    rank: list[int] = Field(description="(net, employer present, salary word, no other month), higher first.")
    discrepancies: list[str]


class AmountOnlyCreditModel(BaseModel):
    transaction: int
    date: str
    description: str
    credit: str
    amount_kind: Literal["net", "gross"]


class SubmissionCheckModel(BaseModel):
    name: str
    result: Literal["pass", "fail", "not_checked"]
    detail: str


class IdentityModel(BaseModel):
    verified: Literal[False] = Field(description="Always false: this endpoint matches a transaction, it does not verify who the applicant is.")
    name_comparison: Literal["same", "partial", "different", "unknown"] = Field(description="Employee name vs account holder as word tokens of the submitted strings.")
    employee_name: str | None
    account_holder: str | None
    note: str


class SalaryCreditMatchResponse(BaseModel):
    outcome: Literal["matched", "matched_with_discrepancy", "provisional_match", "ambiguous", "not_found", "inconclusive", "not_checkable"]
    reasons: list[str]
    provenance: ProvenanceModel
    window: WindowModel | None
    window_coverage: WindowCoverageModel | None
    salary_slip: SlipFactsModel
    statement: StatementFactsModel
    identity: IdentityModel = Field(description="Applicant identity is NOT verified; reported apart from the transaction outcome and never decides it.")
    match: CandidateModel | None = Field(description="Set for matched, matched_with_discrepancy and provisional_match.")
    candidates: list[CandidateModel] = Field(description="Every candidate in the window, best rank first.")
    amount_only_credits: list[AmountOnlyCreditModel] = Field(description="Exact net/gross credits in the window without employer or salary-word evidence. Never matched.")
    submission_checks: list[SubmissionCheckModel]
    reviewer_flags: list[str]
    note: str
