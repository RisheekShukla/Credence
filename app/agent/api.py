"""POST /agent/assess (Phase 17): a bounded tool-calling loop over the financial tools.

Stateless. The caller submits a question and the extraction results it already
holds; the model may only call the registered tools on those documents and must
finish with structured, evidence-cited findings that are validated
deterministically. With a database configured, policy_lookup searches the committed
fictional lending policy (retrieval only, no extra generation call); requirement
findings quote it and are kept apart from facts about the applicant. No persistence.

Two orchestrators sequence the same steps: the manual loop (app/agent/loop.py,
the baseline) and a LangGraph StateGraph (app/agent/graph.py). AGENT_ORCHESTRATOR
picks one at startup; request and response are identical for both."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable

from fastapi import APIRouter, Request

from app import config
from app.agent import loop
from app.agent.policy import PolicyLookup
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

Runner = Callable[..., Awaitable[loop.AgentRun]]


def runner_for(name: str) -> Runner:
    """The run function of an orchestrator. The LangGraph module (and langgraph/langsmith with it) is imported
    only when that orchestrator is chosen."""
    if name == "manual":
        return loop.run
    if name == "langgraph":
        from app.agent import graph
        return graph.run
    raise ValueError(f"{config.AGENT_ORCHESTRATOR_ENV}={name!r} is not supported ({' | '.join(config.AGENT_ORCHESTRATORS)})")


def orchestrator_from_env() -> str:
    """The app's default: AGENT_ORCHESTRATOR from the environment, then .env; config.AGENT_DEFAULT_ORCHESTRATOR when unset."""
    from app.db import load_dotenv  # local: keeps this module free of psycopg at import
    load_dotenv()
    return os.environ.get(config.AGENT_ORCHESTRATOR_ENV, "").strip().lower() or config.AGENT_DEFAULT_ORCHESTRATOR

PROVENANCE_NOTE = ("The documents are extraction results submitted by the caller; the tools compute over them deterministically but did "
                   "not re-read the PDFs, and the applicant's identity is not verified.")
DECISION_NOTE = ("Findings are evidence summaries for a human reviewer, written by a model and checked deterministically against the tool "
                 "results. The salary_credit_match block is authoritative. Requirements restate policy text; their quotes were found in the "
                 "policy, but whether a claim reads its quote correctly, and whether the applicant meets it, is not checked. Nothing here "
                 "approves, rejects or scores a loan application.")


@router.post("/assess", response_model=AgentAssessResponse,
             responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse, "description": "llm_unavailable (no provider, or no tool calling)."}},
             summary="Answer a reviewer's question about a salary slip and bank statement with a bounded tool-calling loop.")
async def agent_assess(body: AgentAssessRequest, request: Request) -> AgentAssessResponse:
    llm = request.app.state.llm
    if llm is None or not hasattr(llm, "generate_with_tools"):
        raise LLMUnavailableError("no LLM provider with tool calling configured")
    source = getattr(request.app.state, "policy_source", None)
    ctx = DocumentContext(body.salary_slip, body.bank_statement, body.days_before, body.days_after,
                          PolicyLookup(source) if source is not None else None)
    r = await request.app.state.agent_runner(request.app.state, llm, Registry(), ctx, body.question.strip())
    return build_response(r, policy_available=ctx.policy is not None, policy_lookups_used=ctx.policy.calls if ctx.policy else 0,
                          model=llm.identity.model)


def build_response(r: loop.AgentRun, *, policy_available: bool, policy_lookups_used: int, model: str) -> AgentAssessResponse:
    """The /agent/assess response for one run; also the stored report of a persistent assessment."""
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
                                            open_questions_dropped=v.open_questions_dropped if v else 0,
                                            requirements_kept=sum(1 for f in v.findings if f.kind == "requirement") if v else 0,
                                            policy_available=policy_available, submit_rejections=r.submit_rejections),
        limits=AgentLimitsModel(max_turns=config.AGENT_MAX_TURNS, turns_used=r.turns_used, max_tool_calls=config.AGENT_MAX_TOOL_CALLS,
                                tool_calls_used=r.tool_calls_used, tool_calls_refused=r.tool_calls_refused,
                                max_policy_lookups=config.AGENT_POLICY_MAX_LOOKUPS, policy_lookups_used=policy_lookups_used,
                                deadline_seconds=config.AGENT_DEADLINE_SECONDS),
        usage=r.usage, model=model, provenance=AgentProvenanceModel(note=PROVENANCE_NOTE), elapsed_ms=round(r.elapsed_ms, 1), note=DECISION_NOTE,
    )
