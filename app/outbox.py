"""The index outbox: plain SQL over `index_outbox` plus the retry policy.

    python -m app.outbox run [--once]      # the polling worker (see app/outbox_worker.py)
    python -m app.outbox status            # counts per status, oldest pending, failed events
    python -m app.outbox retry ID [ID...]  # failed -> pending (or --all-failed)
    python -m app.outbox backfill [--all]  # enqueue stored documents that have no event

Every function takes an open connection and runs one statement, so callers
hold a connection for milliseconds and never across an Elasticsearch call.
Every claim issues a fresh `claim_token`, and every outcome update made by a
worker is guarded by that token and `status = 'processing'`: a worker whose
lease expired and whose event was claimed again (by anyone, itself included)
cannot overwrite the newer state (the UPDATE matches no row, the function
returns False, the caller logs "lease lost"). An expired lease whose event has
already used up OUTBOX_MAX_ATTEMPTS is marked failed instead of being claimed
again, so a worker that crashes on one event every time cannot loop forever.
"""

from __future__ import annotations

import random
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

import psycopg
from psycopg.errors import UniqueViolation

from app import config

EVENT_INDEX_DOCUMENT = "index_document"
STATUSES = ("pending", "processing", "done", "failed")
OPEN_STATUSES = ("pending", "processing")


class OutboxError(Exception):
    """A manual outbox operation could not be applied (reported, never hidden)."""


@dataclass(frozen=True)
class OutboxEvent:
    id: int
    document_id: uuid.UUID
    event_type: str
    status: str
    attempts: int
    available_at: datetime
    lease_expires_at: datetime | None
    claimed_by: str | None
    claim_token: uuid.UUID | None
    last_error: str | None
    created_at: datetime
    processed_at: datetime | None


@dataclass(frozen=True)
class ClaimedEvent:
    id: int
    document_id: uuid.UUID
    attempts: int  # including this claim
    claim_token: uuid.UUID  # unique to this claim; the only key that may record its outcome


_COLUMNS = (
    "id, document_id, event_type, status, attempts, available_at, lease_expires_at, claimed_by, claim_token, "
    "last_error, created_at, processed_at"
)


def _event(row: dict[str, Any]) -> OutboxEvent:
    return OutboxEvent(**row)


# --- Writing events ----------------------------------------------------------------------------


def enqueue(conn: psycopg.Connection, document_id: uuid.UUID) -> int:
    """Insert the event. Meant to run inside the caller's transaction, right
    after the document and its chunks, so all three commit or none do."""
    row = conn.execute(
        "INSERT INTO index_outbox (document_id, event_type) VALUES (%s, %s) RETURNING id",
        (document_id, EVENT_INDEX_DOCUMENT),
    ).fetchone()
    return int(row["id"])


def latest_event(conn: psycopg.Connection, document_id: uuid.UUID) -> OutboxEvent | None:
    row = conn.execute(
        f"SELECT {_COLUMNS} FROM index_outbox WHERE document_id = %s ORDER BY id DESC LIMIT 1", (document_id,)
    ).fetchone()
    return _event(row) if row else None


def get_event(conn: psycopg.Connection, event_id: int) -> OutboxEvent | None:
    row = conn.execute(f"SELECT {_COLUMNS} FROM index_outbox WHERE id = %s", (event_id,)).fetchone()
    return _event(row) if row else None


# --- Claiming ------------------------------------------------------------------------------------

_EXHAUST_EXPIRED_SQL = """
UPDATE index_outbox
SET status = 'failed', processed_at = now(), lease_expires_at = NULL,
    last_error = 'attempts exhausted (' || attempts || '/' || %(max)s || ') after a lost lease: '
                 || 'the worker crashed or the lease was shorter than the bulk; last claimed by ' || coalesce(claimed_by, '?')
WHERE status = 'processing' AND lease_expires_at <= now() AND attempts >= %(max)s
RETURNING id
"""

_CLAIM_SQL = """
WITH candidate AS (
    SELECT id FROM index_outbox
    WHERE ((status = 'pending'    AND available_at     <= now())
        OR (status = 'processing' AND lease_expires_at <= now()))
      AND attempts < %(max)s
    ORDER BY available_at, id
    LIMIT %(batch)s
    FOR UPDATE SKIP LOCKED
)
UPDATE index_outbox o
SET status = 'processing',
    attempts = o.attempts + 1,
    claimed_by = %(worker)s,
    claim_token = gen_random_uuid(),
    lease_expires_at = now() + make_interval(secs => %(lease)s),
    last_error = NULL
FROM candidate
WHERE o.id = candidate.id
RETURNING o.id, o.document_id, o.attempts, o.claim_token
"""


def claim(
    conn: psycopg.Connection, worker_id: str, batch: int, lease_seconds: float, max_attempts: int = config.OUTBOX_MAX_ATTEMPTS
) -> list[ClaimedEvent]:
    """Reserve up to `batch` claimable events for `worker_id`. Claimable:
    pending and due, or processing with an expired lease (its worker died), and
    in both cases with attempts left. Expired leases that have used up their
    attempts are marked failed first (bounded attempts also for crash loops).
    `FOR UPDATE SKIP LOCKED` lets concurrent workers claim disjoint rows without
    blocking each other. Every claim gets a fresh `claim_token`; attempts count
    the claim, so a worker that keeps crashing on one event still exhausts it."""
    with conn.transaction():
        conn.execute(_EXHAUST_EXPIRED_SQL, {"max": max_attempts})
        rows = conn.execute(
            _CLAIM_SQL, {"batch": batch, "worker": worker_id, "lease": lease_seconds, "max": max_attempts}
        ).fetchall()
    return [
        ClaimedEvent(id=int(r["id"]), document_id=r["document_id"], attempts=int(r["attempts"]), claim_token=r["claim_token"])
        for r in rows
    ]


# --- Outcomes (all guarded by the claim token + processing) -----------------------------------------


def _guarded_update(conn: psycopg.Connection, set_clause: str, params: dict[str, Any]) -> bool:
    with conn.transaction():
        cur = conn.execute(
            f"UPDATE index_outbox SET {set_clause} "
            "WHERE id = %(id)s AND claim_token = %(token)s AND status = 'processing'",
            params,
        )
    return cur.rowcount == 1


def mark_done(conn: psycopg.Connection, event_id: int, claim_token: uuid.UUID, note: str | None = None) -> bool:
    return _guarded_update(
        conn,
        "status = 'done', processed_at = now(), lease_expires_at = NULL, last_error = %(note)s",
        {"id": event_id, "token": claim_token, "note": note},
    )


def reschedule(conn: psycopg.Connection, event_id: int, claim_token: uuid.UUID, delay_seconds: float, error: str) -> bool:
    """Back to pending, claimable again after `delay_seconds`."""
    return _guarded_update(
        conn,
        "status = 'pending', available_at = now() + make_interval(secs => %(delay)s), "
        "lease_expires_at = NULL, claimed_by = NULL, claim_token = NULL, last_error = %(error)s",
        {"id": event_id, "token": claim_token, "delay": delay_seconds, "error": error},
    )


def mark_failed(conn: psycopg.Connection, event_id: int, claim_token: uuid.UUID, error: str) -> bool:
    return _guarded_update(
        conn,
        "status = 'failed', processed_at = now(), lease_expires_at = NULL, last_error = %(error)s",
        {"id": event_id, "token": claim_token, "error": error},
    )


# --- Retry policy (pure) -------------------------------------------------------------------------


def backoff_seconds(attempts: int, rng: random.Random | Any = random) -> float:
    """min(cap, base * 2^(attempts-1)) with equal jitter: uniform in [delay/2, delay]."""
    exponent = max(0, attempts - 1)
    delay = min(config.OUTBOX_BACKOFF_CAP_SECONDS, config.OUTBOX_BACKOFF_BASE_SECONDS * (2**exponent))
    return delay / 2 + rng.uniform(0, delay / 2)


def classify_failures(failures: Sequence[dict[str, Any]]) -> str:
    """'retryable' when every rejected item carries a back-pressure / node
    status (429, 502, 503, 504); 'permanent' as soon as one item was rejected
    for a deterministic reason (strict mapping, bad value: retrying cannot help)."""
    if not failures:
        return "ok"
    for f in failures:
        status = f.get("status")
        if status is None or int(status) not in config.OUTBOX_RETRYABLE_HTTP_STATUSES:
            return "permanent"
    return "retryable"


def describe_failures(failures: Sequence[dict[str, Any]], limit: int = 5) -> str:
    shown = "; ".join(f"{f.get('id')}: HTTP {f.get('status')} {_error_summary(f.get('error'))}" for f in failures[:limit])
    more = f" (+{len(failures) - limit} more)" if len(failures) > limit else ""
    return f"{len(failures)} bulk item(s) rejected: {shown}{more}"


def _error_summary(error: Any) -> str:
    if isinstance(error, dict):
        return str(error.get("type") or error.get("reason") or error)[:200]
    return str(error)[:200]


@dataclass(frozen=True)
class Outcome:
    kind: str  # 'done' | 'retry' | 'failed'
    error: str | None = None
    note: str | None = None
    delay_seconds: float | None = None


def decide(kind: str, error: str | None, attempts: int, rng: random.Random | Any = random) -> Outcome:
    """Turn a processing result into the event's next state. `kind` is 'ok',
    'retryable' or 'permanent'. A retryable error on the last allowed attempt
    becomes 'failed' (bounded attempts)."""
    if kind == "ok":
        return Outcome("done")
    if kind == "permanent":
        return Outcome("failed", error=error)
    if attempts >= config.OUTBOX_MAX_ATTEMPTS:
        return Outcome("failed", error=f"attempts exhausted ({attempts}/{config.OUTBOX_MAX_ATTEMPTS}); last error: {error}")
    return Outcome("retry", error=error, delay_seconds=backoff_seconds(attempts, rng))


# --- Observability and manual recovery ---------------------------------------------------------


@dataclass(frozen=True)
class OutboxCounts:
    pending: int
    processing: int
    done: int
    failed: int
    oldest_pending_age_seconds: float | None  # of a pending event, by created_at
    due_now: int  # pending and available, or processing with an expired lease


def counts(conn: psycopg.Connection) -> OutboxCounts:
    row = conn.execute(
        "SELECT count(*) FILTER (WHERE status = 'pending') AS pending, "
        "       count(*) FILTER (WHERE status = 'processing') AS processing, "
        "       count(*) FILTER (WHERE status = 'done') AS done, "
        "       count(*) FILTER (WHERE status = 'failed') AS failed, "
        "       EXTRACT(EPOCH FROM now() - min(created_at) FILTER (WHERE status = 'pending')) AS oldest_pending, "
        "       count(*) FILTER (WHERE (status = 'pending' AND available_at <= now()) "
        "                           OR (status = 'processing' AND lease_expires_at <= now())) AS due_now "
        "FROM index_outbox"
    ).fetchone()
    oldest = row["oldest_pending"]
    return OutboxCounts(
        pending=int(row["pending"]), processing=int(row["processing"]), done=int(row["done"]), failed=int(row["failed"]),
        oldest_pending_age_seconds=float(oldest) if oldest is not None else None, due_now=int(row["due_now"]),
    )


def list_events(conn: psycopg.Connection, status: str | None = None, limit: int = 50) -> list[OutboxEvent]:
    rows = conn.execute(
        f"SELECT {_COLUMNS} FROM index_outbox WHERE (%(status)s::text IS NULL OR status = %(status)s) "
        "ORDER BY id DESC LIMIT %(limit)s",
        {"status": status, "limit": limit},
    ).fetchall()
    return [_event(r) for r in rows]


@dataclass(frozen=True)
class RetryResult:
    reset: list[int]  # failed -> pending
    conflicting: list[int]  # failed, but the document already has an open event: left as they are


def retry(conn: psycopg.Connection, event_ids: Sequence[int] | None) -> RetryResult:
    """failed -> pending with attempts reset. `None` retries every failed
    event. Ids that are not failed are ignored. A failed event whose document
    already has an open (pending/processing) event is NOT reset (that newer
    event will index the document anyway); it is reported in `conflicting`
    and the rest of the batch still goes through."""
    ids = list(event_ids) if event_ids is not None else None
    try:
        with conn.transaction():
            conflicting = conn.execute(
                "SELECT f.id FROM index_outbox f WHERE f.status = 'failed' "
                "  AND (%(ids)s::bigint[] IS NULL OR f.id = ANY(%(ids)s::bigint[])) "
                "  AND EXISTS (SELECT 1 FROM index_outbox o WHERE o.document_id = f.document_id "
                "              AND o.status IN ('pending', 'processing')) ORDER BY f.id",
                {"ids": ids},
            ).fetchall()
            rows = conn.execute(
                "UPDATE index_outbox f SET status = 'pending', attempts = 0, available_at = now(), "
                "    lease_expires_at = NULL, claimed_by = NULL, claim_token = NULL, last_error = NULL, processed_at = NULL "
                "WHERE f.status = 'failed' AND (%(ids)s::bigint[] IS NULL OR f.id = ANY(%(ids)s::bigint[])) "
                "  AND NOT EXISTS (SELECT 1 FROM index_outbox o WHERE o.document_id = f.document_id "
                "                  AND o.status IN ('pending', 'processing')) "
                "RETURNING f.id",
                {"ids": ids},
            ).fetchall()
    except UniqueViolation as exc:  # two failed events of one document retried at once: the second insert-like reset collides
        raise OutboxError("two failed events of the same document cannot both be reset; retry one id at a time") from exc
    return RetryResult(reset=[int(r["id"]) for r in rows], conflicting=[int(r["id"]) for r in conflicting])


def backfill(conn: psycopg.Connection, include_done: bool) -> list[int]:
    """Enqueue stored documents that have no event at all (the rows ingested
    before the outbox existed). With `include_done`, every document without an
    OPEN event is enqueued again: the way to repopulate the index after
    `scripts/index_chunks.py --recreate`. Never deletes, idempotent."""
    open_only = "AND o.status IN ('pending', 'processing')" if include_done else ""
    with conn.transaction():
        rows = conn.execute(
            "INSERT INTO index_outbox (document_id, event_type) "
            "SELECT d.id, %(type)s FROM documents d "
            f"WHERE NOT EXISTS (SELECT 1 FROM index_outbox o WHERE o.document_id = d.id {open_only}) "
            "ORDER BY d.created_at, d.id "
            "ON CONFLICT (document_id) WHERE status IN ('pending', 'processing') DO NOTHING "
            "RETURNING id",
            {"type": EVENT_INDEX_DOCUMENT},
        ).fetchall()
    return [int(r["id"]) for r in rows]


if __name__ == "__main__":  # python -m app.outbox ...
    from app.outbox_worker import main

    sys.exit(main())
