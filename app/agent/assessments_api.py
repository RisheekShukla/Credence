"""Persistent assessments with human review (Phase 20): /agent/assessments.

POST /agent/assess is unchanged (stateless, synchronous). These routes store an assessment, run it in the
background, pause it for a human reviewer and accept exactly two decisions: release the evidence report, or
request a revision. Synthetic data and local development only (see app/agent/assessments.py)."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app import config
from app.agent.schemas import (
    AssessmentCreateRequest,
    AssessmentListModel,
    AssessmentModel,
    AssessmentReviewRequest,
    AssessmentStatus,
    AssessmentSummaryModel,
)
from app.errors import IngestionError
from app.schemas import ErrorResponse

router = APIRouter(prefix="/agent/assessments", tags=["agent"])

REVIEW_NOTE = ("Releasing files the evidence report for the case file; it does not decide the loan. The report was written by a "
               "model over caller-submitted synthetic documents and checked deterministically; requirement interpretations are "
               "not verified.")


class AssessmentsUnavailableError(IngestionError):
    status_code, code = 503, "assessments_unavailable"


class AssessmentNotFoundError(IngestionError):
    status_code, code = 404, "assessment_not_found"


class AssessmentExpiredError(IngestionError):
    status_code, code = 410, "assessment_expired"


class AssessmentConflictError(IngestionError):
    status_code, code = 409, "assessment_state_conflict"


class RevisionLimitError(IngestionError):
    status_code, code = 409, "revision_limit_reached"


_PROBLEMS = {"assessment_not_found": AssessmentNotFoundError, "assessment_expired": AssessmentExpiredError,
             "assessment_state_conflict": AssessmentConflictError, "revision_limit_reached": RevisionLimitError}
_ERRORS: dict[int | str, dict[str, Any]] = {404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}, 410: {"model": ErrorResponse},
                                            503: {"model": ErrorResponse, "description": "assessments_unavailable (no local database / checkpointer)."}}


def _asm():
    """Imported on first use: it pulls in LangGraph, which the rest of the app loads only when it needs it."""
    from app.agent import assessments
    return assessments


def _runner(request: Request):
    runner = getattr(request.app.state, "assessments", None)
    if runner is None:
        raise AssessmentsUnavailableError(getattr(request.app.state, "assessments_disabled_reason", None) or "persistent assessments are not enabled")
    return runner


async def _db(runner, fn, *args):
    def work():
        with runner.db.connection() as conn:
            return fn(conn, *args)
    return await run_in_threadpool(work)


def _summary(row: dict) -> dict:
    out = _asm().public_row(row)
    return {**out, "assessment_id": str(out["assessment_id"]),
            **{k: (out[k].isoformat() if out[k] else None) for k in ("created_at", "updated_at", "released_at", "expires_at")}}


def _full(row: dict, reviews: list[dict]) -> AssessmentModel:
    return AssessmentModel(**_summary(row), max_revisions=config.ASSESSMENT_MAX_REVISIONS, report=row["report"],
                           reviews=[{**r, "id": str(r["id"]), "created_at": r["created_at"].isoformat(),
                                     "applied_at": r["applied_at"].isoformat() if r["applied_at"] else None} for r in reviews],
                           note=REVIEW_NOTE)


@router.post("", status_code=202, response_model=AssessmentSummaryModel, responses=_ERRORS,
             summary="Store an assessment and run it in the background until it pauses for human review.")
async def create_assessment(body: AssessmentCreateRequest, request: Request) -> AssessmentSummaryModel:
    runner = _runner(request)
    llm = request.app.state.llm
    if llm is None or not hasattr(llm, "generate_with_tools"):
        from app.llm import LLMUnavailableError
        raise LLMUnavailableError("no LLM provider with tool calling configured")
    stored = body.model_dump(mode="json", exclude={"synthetic_data"})
    row = await _db(runner, _asm().create, stored, _asm().retention_days())
    if runner.autostart:
        runner.spawn(row["id"])
    return AssessmentSummaryModel(**_summary(row))


@router.get("", response_model=AssessmentListModel, responses=_ERRORS)
async def list_assessments(request: Request, status: AssessmentStatus | None = None,
                           limit: int = Query(50, ge=1, le=200)) -> AssessmentListModel:
    rows = await _db(_runner(request), _asm().listing, status, limit)
    return AssessmentListModel(assessments=[AssessmentSummaryModel(**_summary(r)) for r in rows])


@router.get("/{assessment_id}", response_model=AssessmentModel, responses=_ERRORS)
async def get_assessment(assessment_id: uuid.UUID, request: Request) -> AssessmentModel:
    row, reviews = await _db(_runner(request), _asm().get, assessment_id)
    if row is None:
        raise AssessmentNotFoundError(f"no assessment {assessment_id}")
    if row["expired"]:
        raise AssessmentExpiredError(f"assessment {assessment_id} passed its retention period and is being deleted")
    return _full(row, reviews)


@router.post("/{assessment_id}/review", response_model=AssessmentModel, responses={**_ERRORS, 202: {"model": AssessmentModel}},
             summary="Release the evidence report, or request a revision (not a loan decision).")
async def review_assessment(assessment_id: uuid.UUID, body: AssessmentReviewRequest, request: Request):
    runner = _runner(request)
    comment = body.comment.strip() if body.comment else None
    outcome = await _db(runner, _asm().review, assessment_id, body.expected_version, body.decision, comment, body.reviewer.strip())
    if outcome.problem is not None:
        row = outcome.row
        detail = f" (status {row['status']}, version {row['version']})" if row else ""
        raise _PROBLEMS[outcome.problem](f"{outcome.problem.replace('_', ' ')}{detail}")
    if body.decision == "revise" and runner.autostart:
        runner.spawn(assessment_id)
    row, reviews = await _db(runner, _asm().get, assessment_id)
    full = _full(row, reviews)
    return JSONResponse(status_code=202 if body.decision == "revise" else 200, content=full.model_dump(mode="json"))
