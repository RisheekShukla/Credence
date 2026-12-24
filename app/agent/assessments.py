"""Persistent agent assessments with human review (Phase 20).

TWO STORES, ONE TRUTH EACH.
  agent_assessments (+ agent_assessment_reviews)  the lifecycle: status, version, lease, reports, reviews.
  LangGraph checkpoints (thread_id = assessment id) the graph state after every node.
Status lives in our table because the checkpointer knows nothing about ownership, leases or review rules.

STATUS MACHINE (every transition is ONE guarded UPDATE; 0 rows = someone else got there first):

    queued ──claim──► running ──review pause──► awaiting_review ──release──► released
                        ▲                            │
                        └──── resuming ◄───revise────┘          (≤ ASSESSMENT_MAX_REVISIONS)
    running / resuming with an expired lease → claimed again (≤ ASSESSMENT_MAX_ATTEMPTS) → else failed

ONE DRIVER FOR START, RESUME AND RECOVERY (`Runner.advance`). It never trusts the status alone; it reads the
checkpoint and decides:
  no checkpoint                         → start the graph from the stored request
  paused at review, revision pending    → resume with that review's comment, unless the checkpoint shows
                                          the review already applied (then: just record the report)
  paused at review, nothing pending     → record the report (the run finished; the status update was lost)
  stopped between nodes                 → continue from the checkpoint (the interrupted node runs again)
then stores the report and moves to awaiting_review in one transaction that also marks applied reviews.

So a revision persisted before a crash is resumed exactly once (the pending review row survives; the
checkpoint's applied_reviews tells whether its comment is already in the conversation), and a checkpoint
saved before a crash is finished from, not recomputed. Re-running the interrupted node means a model call
can repeat after a crash (at-least-once per step); tools are deterministic.

RELEASE never resumes the graph and makes no model call: it is a status transition. Nothing here decides a
loan; the review decisions are release | revise.

Synthetic data and local development only: the routes answer the loopback peer only, the database host must
be a loopback address, and every create request must attest synthetic_data = true."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

from fastapi.concurrency import run_in_threadpool
from langgraph.types import Command
from langsmith import tracing_context
from psycopg.types.json import Jsonb

from app import config
from app.agent import graph, loop
from app.agent.api import build_response
from app.agent.policy import PolicyLookup, lookups_in
from app.agent.schemas import AgentAssessRequest
from app.agent.tools import DocumentContext, Registry

log = logging.getLogger("credence.assessments")

OPEN = ("queued", "running", "resuming")
_RECORD_ONLY = object()


class SimulatedCrash(BaseException):
    """Tests only: stands for the process dying at a named point. A BaseException so no `except Exception` absorbs it."""


def retention_days() -> int:
    raw = os.environ.get(config.ASSESSMENT_RETENTION_DAYS_ENV, "").strip()
    days = int(raw) if raw else config.ASSESSMENT_RETENTION_DAYS_DEFAULT
    if not 1 <= days <= 365:
        raise ValueError(f"{config.ASSESSMENT_RETENTION_DAYS_ENV} must be 1..365 days, got {days}")
    return days


# --- repository (sync; called through run_in_threadpool) --------------------------------------------------

_COLUMNS = ("id, status, version, request, report, report_version, revisions, attempts, claim_token, lease_owner, "
            "lease_expires_at, error_code, created_at, updated_at, released_at, expires_at, expires_at <= now() AS expired")


@dataclass
class ReviewOutcome:
    row: dict | None
    problem: str | None
    """None, or assessment_not_found | assessment_expired | assessment_state_conflict | revision_limit_reached."""


def create(conn, request: dict, days: int) -> dict:
    with conn.transaction():
        return conn.execute(f"INSERT INTO agent_assessments (status, request, expires_at) VALUES ('queued', %s, now() + make_interval(days => %s)) "
                            f"RETURNING {_COLUMNS}", (Jsonb(request), days)).fetchone()


def get(conn, aid: uuid.UUID) -> tuple[dict | None, list[dict]]:
    with conn.transaction():
        row = conn.execute(f"SELECT {_COLUMNS} FROM agent_assessments WHERE id = %s", (aid,)).fetchone()
        reviews = conn.execute("SELECT id, report_version, decision, comment, reviewer, created_at, applied_at FROM agent_assessment_reviews "
                               "WHERE assessment_id = %s ORDER BY created_at, id", (aid,)).fetchall() if row else []
    return row, reviews


def listing(conn, status: str | None, limit: int) -> list[dict]:
    with conn.transaction():
        return conn.execute(f"SELECT {_COLUMNS} FROM agent_assessments WHERE (%(s)s::text IS NULL OR status = %(s)s) "
                            "ORDER BY created_at DESC, id LIMIT %(n)s", {"s": status, "n": limit}).fetchall()


def claim(conn, aid: uuid.UUID, owner: str) -> dict | None:
    """queued, or running/resuming whose lease is absent or expired, not expired, with attempts left → owned by us."""
    with conn.transaction():
        return conn.execute(
            f"""UPDATE agent_assessments SET status = CASE WHEN status = 'queued' THEN 'running' ELSE status END,
                       attempts = attempts + 1, claim_token = gen_random_uuid(), lease_owner = %(owner)s,
                       lease_expires_at = now() + make_interval(secs => %(lease)s), version = version + 1, updated_at = now()
                WHERE id = %(id)s AND status IN ('queued', 'running', 'resuming') AND expires_at > now()
                  AND (lease_expires_at IS NULL OR lease_expires_at <= now()) AND attempts < %(max)s
                RETURNING {_COLUMNS}""",
            {"id": aid, "owner": owner, "lease": config.ASSESSMENT_LEASE_SECONDS, "max": config.ASSESSMENT_MAX_ATTEMPTS}).fetchone()


def renew(conn, aid: uuid.UUID, token: uuid.UUID) -> bool:
    with conn.transaction():
        return conn.execute("UPDATE agent_assessments SET lease_expires_at = now() + make_interval(secs => %s) "
                            "WHERE id = %s AND claim_token = %s AND status IN ('running', 'resuming')",
                            (config.ASSESSMENT_LEASE_SECONDS, aid, token)).rowcount == 1


def to_review(conn, aid: uuid.UUID, token: uuid.UUID, report: dict, report_version: int, applied: list[str]) -> bool:
    """running/resuming (still ours) → awaiting_review with the report; reviews whose comment is in the run are marked applied."""
    with conn.transaction():
        row = conn.execute(
            """UPDATE agent_assessments SET status = 'awaiting_review', report = %s, report_version = %s, attempts = 0,
                      claim_token = NULL, lease_owner = NULL, lease_expires_at = NULL, error_code = NULL,
                      version = version + 1, updated_at = now()
               WHERE id = %s AND claim_token = %s AND status IN ('running', 'resuming') RETURNING id""",
            (Jsonb(report), report_version, aid, token)).fetchone()
        if row is None:
            return False
        if applied:
            conn.execute("UPDATE agent_assessment_reviews SET applied_at = now() WHERE assessment_id = %s AND id = ANY(%s::uuid[]) AND applied_at IS NULL",
                         (aid, applied))
        return True


def fail(conn, aid: uuid.UUID, token: uuid.UUID, code: str) -> bool:
    with conn.transaction():
        return conn.execute("UPDATE agent_assessments SET status = 'failed', error_code = %s, claim_token = NULL, lease_owner = NULL, "
                            "lease_expires_at = NULL, version = version + 1, updated_at = now() "
                            "WHERE id = %s AND claim_token = %s AND status IN ('running', 'resuming')", (code, aid, token)).rowcount == 1


def fail_exhausted(conn) -> list[uuid.UUID]:
    with conn.transaction():
        rows = conn.execute("UPDATE agent_assessments SET status = 'failed', error_code = 'recovery_attempts_exhausted', claim_token = NULL, "
                            "lease_owner = NULL, lease_expires_at = NULL, version = version + 1, updated_at = now() "
                            "WHERE status IN ('queued', 'running', 'resuming') AND attempts >= %s "
                            "AND (lease_expires_at IS NULL OR lease_expires_at <= now()) RETURNING id",
                            (config.ASSESSMENT_MAX_ATTEMPTS,)).fetchall()
    return [r["id"] for r in rows]


def recoverable(conn) -> list[uuid.UUID]:
    with conn.transaction():
        rows = conn.execute("SELECT id FROM agent_assessments WHERE status IN ('queued', 'running', 'resuming') AND expires_at > now() "
                            "AND (lease_expires_at IS NULL OR lease_expires_at <= now()) AND attempts < %s ORDER BY created_at",
                            (config.ASSESSMENT_MAX_ATTEMPTS,)).fetchall()
    return [r["id"] for r in rows]


def pending_review(conn, aid: uuid.UUID) -> dict | None:
    with conn.transaction():
        return conn.execute("SELECT id, comment FROM agent_assessment_reviews WHERE assessment_id = %s AND decision = 'revise' "
                            "AND applied_at IS NULL", (aid,)).fetchone()


def review(conn, aid: uuid.UUID, expected_version: int, decision: str, comment: str | None, reviewer: str) -> ReviewOutcome:
    """awaiting_review at expected_version → released | resuming, and the review row, in ONE transaction."""
    with conn.transaction():
        if decision == "release":
            row = conn.execute(f"""UPDATE agent_assessments SET status = 'released', released_at = now(), version = version + 1, updated_at = now()
                                  WHERE id = %s AND status = 'awaiting_review' AND version = %s AND expires_at > now() RETURNING {_COLUMNS}""",
                               (aid, expected_version)).fetchone()
        else:
            row = conn.execute(f"""UPDATE agent_assessments SET status = 'resuming', revisions = revisions + 1, attempts = 0,
                                         version = version + 1, updated_at = now()
                                  WHERE id = %s AND status = 'awaiting_review' AND version = %s AND expires_at > now()
                                    AND revisions < %s RETURNING {_COLUMNS}""",
                               (aid, expected_version, config.ASSESSMENT_MAX_REVISIONS)).fetchone()
        if row is not None:
            conn.execute("INSERT INTO agent_assessment_reviews (assessment_id, report_version, decision, comment, reviewer) VALUES (%s, %s, %s, %s, %s)",
                         (aid, row["report_version"], decision, comment, reviewer))
            return ReviewOutcome(row, None)
        current = conn.execute(f"SELECT {_COLUMNS} FROM agent_assessments WHERE id = %s", (aid,)).fetchone()
    if current is None:
        return ReviewOutcome(None, "assessment_not_found")
    if current["expired"]:
        return ReviewOutcome(current, "assessment_expired")
    if (decision == "revise" and current["status"] == "awaiting_review" and current["version"] == expected_version
            and current["revisions"] >= config.ASSESSMENT_MAX_REVISIONS):
        return ReviewOutcome(current, "revision_limit_reached")
    return ReviewOutcome(current, "assessment_state_conflict")


def expired_ids(conn) -> list[uuid.UUID]:
    with conn.transaction():
        return [r["id"] for r in conn.execute("SELECT id FROM agent_assessments WHERE expires_at <= now() ORDER BY id").fetchall()]


def delete(conn, ids: list[uuid.UUID]) -> int:
    with conn.transaction():
        return conn.execute("DELETE FROM agent_assessments WHERE id = ANY(%s::uuid[])", (ids,)).rowcount


# --- the driver ----------------------------------------------------------------------------------------------


class Runner:
    """In-process: drives assessments as asyncio tasks, renews their leases, recovers and purges in a sweep."""

    def __init__(self, app_state, db, saver) -> None:
        self.app_state, self.db, self.saver = app_state, db, saver
        self.graph = graph.compile_persistent(saver)
        self.owner = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.tasks: dict[uuid.UUID, asyncio.Task] = {}
        self.slots = asyncio.Semaphore(config.ASSESSMENT_MAX_RUNNING)
        self.autostart = True
        """Tests: False leaves created/reviewed assessments without a task, as if the process died right after the commit."""
        self.faults: set[str] = set()
        """Tests: names of points where SimulatedCrash is raised (before_status_update)."""
        self._sweeper: asyncio.Task | None = None
        self._last_purge = 0.0

    async def _db(self, fn, *args):
        def work():
            with self.db.connection() as conn:
                return fn(conn, *args)
        return await run_in_threadpool(work)

    # lifecycle

    async def start(self) -> None:
        await self.sweep_once()  # recovery after a restart, before any new request
        self._sweeper = asyncio.create_task(self._sweep_forever())

    async def stop(self) -> None:
        tasks = [t for t in [self._sweeper, *self.tasks.values()] if t and not t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _sweep_forever(self) -> None:
        while True:
            await asyncio.sleep(config.ASSESSMENT_SWEEP_SECONDS)
            try:
                await self.sweep_once()
            except Exception:
                log.exception("assessment sweep failed")

    async def sweep_once(self) -> list[uuid.UUID]:
        for aid in await self._db(fail_exhausted):
            log.warning("assessment %s failed: recovery attempts exhausted", aid)
        started = []
        for aid in await self._db(recoverable):
            if self.spawn(aid):
                started.append(aid)
        if time.monotonic() - self._last_purge >= config.ASSESSMENT_PURGE_SECONDS or not self._last_purge:
            await self.purge()
        return started

    async def purge(self) -> int:
        """Checkpoints first, then the rows: a crash in between leaves rows that the next purge deletes again."""
        self._last_purge = time.monotonic()
        ids = await self._db(expired_ids)
        for aid in ids:
            await self.saver.adelete_thread(str(aid))
        return await self._db(delete, ids) if ids else 0

    def spawn(self, aid: uuid.UUID) -> bool:
        running = self.tasks.get(aid)
        if running is not None and not running.done():
            return False
        self.tasks[aid] = asyncio.create_task(self.drive(aid))
        return True

    async def wait(self, aid: uuid.UUID) -> None:
        task = self.tasks.get(aid)
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    # one assessment

    async def drive(self, aid: uuid.UUID) -> None:
        async with self.slots:
            row = await self._db(claim, aid, self.owner)
            if row is None:
                return  # someone else holds it, it is not open, or it expired
            token = row["claim_token"]
            beat = asyncio.create_task(self._heartbeat(aid, token))
            try:
                await self.advance(row)
            except Exception:
                log.exception("assessment %s failed", aid)
                await self._db(fail, aid, token, "assessment_error")
            finally:
                beat.cancel()

    async def _heartbeat(self, aid: uuid.UUID, token: uuid.UUID) -> None:
        while True:
            await asyncio.sleep(config.ASSESSMENT_LEASE_SECONDS / 3)
            if not await self._db(renew, aid, token):
                log.warning("assessment %s: lease lost", aid)
                return

    def _deps(self, request: AgentAssessRequest, trace: list) -> graph.AgentDeps:
        """Request-scoped dependencies, never checkpointed: rebuilt from the stored request and the current server."""
        source = getattr(self.app_state, "policy_source", None)
        ctx = DocumentContext(request.salary_slip, request.bank_statement, request.days_before, request.days_after,
                              PolicyLookup(source, calls=lookups_in(trace)) if source is not None else None)
        llm = self.app_state.llm
        registry = Registry()
        return graph.AgentDeps(self.app_state, llm, registry, ctx, loop.declarations_for(registry, ctx),
                               config.AGENT_MAX_TURNS, config.AGENT_MAX_TOOL_CALLS, config.AGENT_DEADLINE_SECONDS, time.perf_counter())

    async def advance(self, row: dict) -> None:
        aid, token = row["id"], row["claim_token"]
        llm = self.app_state.llm
        if llm is None or not hasattr(llm, "generate_with_tools"):
            await self._db(fail, aid, token, "llm_unavailable")
            return
        request = AgentAssessRequest.model_validate(row["request"])
        cfg = {"configurable": {"thread_id": str(aid)}, "recursion_limit": graph.recursion_limit(config.AGENT_MAX_TURNS) + 2, "callbacks": []}
        snap = await self.graph.aget_state(cfg)
        values = snap.values or {}
        if not values:  # never started
            inp: Any = graph.initial_state(request.question.strip(), self._deps(request, []).ctx, config.AGENT_MAX_TURNS, config.AGENT_MAX_TOOL_CALLS)
        elif snap.interrupts:  # paused at review
            pending = await self._db(pending_review, aid)
            if pending is not None and str(pending["id"]) not in values.get("applied_reviews", []):
                inp = Command(resume={"review_id": str(pending["id"]), "comment": pending["comment"]})
            else:
                inp = _RECORD_ONLY  # the run is at the pause and nothing new is pending: only the status update is missing
        elif snap.next:
            inp = None  # stopped between nodes: ainvoke(None) continues from the last checkpoint
        else:
            raise RuntimeError("checkpoint has neither a next node nor a pause")
        segment_started = time.perf_counter()
        if inp is not _RECORD_ONLY:
            with tracing_context(enabled=False):
                await self.graph.ainvoke(inp, cfg, context=self._deps(request, values.get("trace", [])))
            snap = await self.graph.aget_state(cfg)
        if not snap.interrupts:
            raise RuntimeError("the run ended without reaching the review pause")
        final = snap.values
        if "before_status_update" in self.faults:
            raise SimulatedCrash("before_status_update")
        report = build_response(graph.agent_run(final, (time.perf_counter() - segment_started) * 1000),
                                policy_available=getattr(self.app_state, "policy_source", None) is not None,
                                policy_lookups_used=lookups_in(final["trace"]), model=llm.identity.model)
        ok = await self._db(to_review, aid, token, report.model_dump(mode="json"), len(final["applied_reviews"]) + 1, list(final["applied_reviews"]))
        if not ok:
            log.warning("assessment %s: lease lost before the report was stored", aid)


def public_row(row: dict) -> dict[str, Any]:
    out = {k: row[k] for k in ("id", "status", "version", "report_version", "revisions", "attempts", "error_code",
                               "created_at", "updated_at", "released_at", "expires_at")}
    out["assessment_id"] = out.pop("id")
    return out
