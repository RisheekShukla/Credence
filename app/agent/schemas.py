"""Request / response models for POST /agent/assess (Phase 17)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app import config
from app.findoc.bank_schemas import BankStatementExtractionResponse
from app.findoc.salary_match_schemas import SalaryCreditMatchResponse
from app.findoc.schemas import SalarySlipExtractionResponse


class AgentAssessRequest(BaseModel):
    question: str = Field(min_length=1, max_length=config.AGENT_QUESTION_MAX_CHARS)
    salary_slip: SalarySlipExtractionResponse | None = Field(None, description="The body of POST /financial/salary-slip/extract, unchanged.")
    bank_statement: BankStatementExtractionResponse | None = Field(None, description="The body of POST /financial/bank-statement/extract, unchanged.")
    days_before: int = Field(config.SALARY_MATCH_DAYS_BEFORE, ge=0, le=config.SALARY_MATCH_MAX_DAYS_BEFORE,
                             description="Salary-match window, set by the caller; the model cannot change it.")
    days_after: int = Field(config.SALARY_MATCH_DAYS_AFTER, ge=0, le=config.SALARY_MATCH_MAX_DAYS_AFTER)

    @model_validator(mode="after")
    def _documents(self) -> "AgentAssessRequest":
        if self.salary_slip is None and self.bank_statement is None:
            raise ValueError("provide at least one of salary_slip, bank_statement")
        if not self.question.strip():
            raise ValueError("question is blank")
        return self


class FindingModel(BaseModel):
    id: str
    claim: str = Field(description="Written by the model; checked, never rewritten.")
    topic: Literal["salary_credit", "cashflow", "transactions", "data_gap", "policy"]
    evidence: list[str] = Field(description="Evidence ids (see `evidence`) the claim cites; all exist. T = applicant tools, P = policy passages.")
    salary_outcome: str | None = Field(description="Conclusions: copied by the server from the cited salary_credit_match result, never from the model. Facts and requirements: null.")
    kind: Literal["fact", "conclusion", "requirement"] = Field(
        description="fact / conclusion: about the applicant's documents (T evidence only). requirement: what the lending policy says (P evidence only).")
    values: list[dict[str, Any]] = Field(description="{evidence, field, value} for every amount and date in the claim; value resolved by the server.")
    quote: str | None = Field(None, description="Requirements: the policy words the claim relies on, as submitted by the model.")
    quote_check: Literal["found_in_source"] | None = Field(None, description="Requirements: the quote occurs (normalized) in `source`.")
    interpretation: Literal["not_verified"] | None = Field(
        None, description="Requirements: a quote that exists does not prove the claim reads it correctly, or that the passage applies; the reviewer compares claim and quote.")
    source: dict[str, Any] | None = Field(None, description="Requirements: the cited passage containing the quote (evidence id, document, section, pages, chunk).")


class DroppedFindingModel(BaseModel):
    claim: str
    evidence: list[str]
    reason: Literal["unknown_evidence", "salary_outcome_mismatch", "salary_outcome_without_evidence", "outcome_in_fact", "unknown_field",
                    "unsupported_value", "overstated_certainty", "decision_language", "policy_comparison", "policy_in_applicant_finding",
                    "mixed_evidence", "quote_missing", "quote_not_in_source", "unsupported_policy_value"]


class EvidenceModel(BaseModel):
    id: str
    tool: str
    args: dict[str, Any] = Field(description="Validated arguments.")
    result: dict[str, Any] = Field(description="Exactly what the model was shown (without the budget counters).")


class TraceStepModel(BaseModel):
    turn: int
    kind: Literal["model", "tool", "submit", "notice"]
    detail: dict[str, Any]


class AgentLimitsModel(BaseModel):
    max_turns: int
    turns_used: int
    max_tool_calls: int
    tool_calls_used: int
    tool_calls_refused: int
    max_policy_lookups: int
    policy_lookups_used: int
    deadline_seconds: float
    deadline_soft: Literal[True] = True


class AgentVerificationModel(BaseModel):
    findings_submitted: int
    findings_kept: int
    findings_dropped: int
    open_questions_dropped: int
    requirements_kept: int = Field(description="Kept findings of kind requirement (policy text, quote found; interpretation not verified).")
    policy_available: bool = Field(description="Whether policy_lookup was offered in this request.")
    submit_rejections: list[str] = Field(description="submit_findings calls refused before validation (shape, not alone in its turn).")


class AgentProvenanceModel(BaseModel):
    documents: Literal["caller_submitted"] = "caller_submitted"
    independently_verified: Literal[False] = False
    note: str


class AgentAssessResponse(BaseModel):
    status: Literal["completed", "incomplete"]
    stopped_reason: Literal["completed", "turn_limit", "deadline", "provider_error", "no_progress"]
    error_code: str | None = Field(description="The provider error code when stopped_reason is provider_error.")
    findings: list[FindingModel]
    dropped_findings: list[DroppedFindingModel]
    open_questions: list[str]
    salary_credit_match: SalaryCreditMatchResponse | None = Field(
        description="The deterministic result of the last salary_credit_match call, exactly as computed. Authoritative over any finding text.")
    evidence: list[EvidenceModel]
    trace: list[TraceStepModel]
    verification: AgentVerificationModel
    limits: AgentLimitsModel
    usage: dict[str, int]
    model: str
    provenance: AgentProvenanceModel
    elapsed_ms: float
    note: str


# --- persistent assessments with human review (Phase 20) ------------------------------------------------

AssessmentStatus = Literal["queued", "running", "awaiting_review", "resuming", "released", "failed"]


class AssessmentCreateRequest(AgentAssessRequest):
    synthetic_data: Literal[True] = Field(
        description="Required attestation: the documents are synthetic. Persistent assessments store them (up to the retention "
                    "period) and are for synthetic data and local development only.")


class AssessmentReviewRequest(BaseModel):
    decision: Literal["release", "revise"] = Field(
        description="release: file the evidence report as it is (no model call). revise: send the comment back to the agent for a "
                    "revised report. Neither is a loan decision.")
    comment: str | None = Field(None, max_length=config.ASSESSMENT_COMMENT_MAX_CHARS, description="Required for revise.")
    reviewer: str = Field(min_length=1, max_length=80, description="A label for the review history; not authenticated.")
    expected_version: int = Field(ge=1, description="The `version` the reviewer saw; another value means someone else acted first (409).")

    @model_validator(mode="after")
    def _comment(self) -> "AssessmentReviewRequest":
        if self.decision == "revise" and not (self.comment or "").strip():
            raise ValueError("a revision needs a comment")
        return self


class AssessmentReviewModel(BaseModel):
    id: str
    report_version: int
    decision: Literal["release", "revise"]
    comment: str | None
    reviewer: str
    created_at: str
    applied_at: str | None = Field(description="revise: when the revised report was stored; null while the agent works on it.")


class AssessmentSummaryModel(BaseModel):
    assessment_id: str
    status: AssessmentStatus
    version: int
    report_version: int
    revisions: int
    attempts: int
    error_code: str | None
    created_at: str
    updated_at: str
    released_at: str | None
    expires_at: str


class AssessmentModel(AssessmentSummaryModel):
    max_revisions: int
    report: AgentAssessResponse | None = Field(description="The latest report, in the POST /agent/assess response shape.")
    reviews: list[AssessmentReviewModel]
    note: str


class AssessmentListModel(BaseModel):
    assessments: list[AssessmentSummaryModel]
