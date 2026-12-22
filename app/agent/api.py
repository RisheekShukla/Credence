"""POST /agent/assess (Phase 17): a bounded tool-calling loop over the financial tools.

Stateless. The caller submits a question and the extraction results it already
holds; the model may only call the registered tools on those documents and must
finish with structured, evidence-cited findings that are validated
deterministically. No persistence, no policy lookup, no framework."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app import config
from app.agent import loop
from app.agent.schemas import (
    AgentAssessRequest,
    AgentAssessResponse,
    AgentLimitsModel,
    AgentProvenanceModel,
    AgentVerificationModel,
    DroppedFindingModel,
    EvidenceModel,
    FindingModel,
    TraceStepModel,
)
from app.agent.tools import DocumentContext, Registry
from app.llm import LLMUnavailableError
from app.schemas import ErrorResponse

router = APIRouter(prefix="/agent", tags=["agent"])

PROVENANCE_NOTE = ("The documents are extraction results submitted by the caller; the tools compute over them deterministically but did "
                   "not re-read the PDFs, and the applicant's identity is not verified.")
DECISION_NOTE = ("Findings are evidence summaries for a human reviewer, written by a model and checked deterministically against the tool "
                 "results. The salary_credit_match block is authoritative. Nothing here approves, rejects or scores a loan application.")


@router.post("/assess", response_model=AgentAssessResponse,
             responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse, "description": "llm_unavailable (no provider, or no tool calling)."}},
             summary="Answer a reviewer's question about a salary slip and bank statement with a bounded tool-calling loop.")
async def agent_assess(body: AgentAssessRequest, request: Request) -> AgentAssessResponse:
    llm = request.app.state.llm
    if llm is None or not hasattr(llm, "generate_with_tools"):
        raise LLMUnavailableError("no LLM provider with tool calling configured")
    ctx = DocumentContext(body.salary_slip, body.bank_statement, body.days_before, body.days_after)
    r = await loop.run(request.app.state, llm, Registry(), ctx, body.question.strip())
    v = r.validated
    submitted = len(v.findings) + len(v.dropped) if v else 0
    return AgentAssessResponse(
        status=r.status, stopped_reason=r.stopped_reason, error_code=r.error_code,
        findings=[FindingModel(**vars(f)) for f in v.findings] if v else [],
        dropped_findings=[DroppedFindingModel(**vars(d)) for d in v.dropped] if v else [],
        open_questions=v.open_questions if v else [],
        salary_credit_match=r.salary_match,
        evidence=[EvidenceModel(**vars(e)) for e in r.evidence],
        trace=[TraceStepModel(**vars(t)) for t in r.trace],
        verification=AgentVerificationModel(findings_submitted=submitted, findings_kept=len(v.findings) if v else 0, findings_dropped=len(v.dropped) if v else 0,
                                            open_questions_dropped=v.open_questions_dropped if v else 0, submit_rejections=r.submit_rejections),
        limits=AgentLimitsModel(max_turns=config.AGENT_MAX_TURNS, turns_used=r.turns_used, max_tool_calls=config.AGENT_MAX_TOOL_CALLS,
                                tool_calls_used=r.tool_calls_used, tool_calls_refused=r.tool_calls_refused, deadline_seconds=config.AGENT_DEADLINE_SECONDS),
        usage=r.usage, model=llm.identity.model, provenance=AgentProvenanceModel(note=PROVENANCE_NOTE), elapsed_ms=round(r.elapsed_ms, 1), note=DECISION_NOTE,
    )
