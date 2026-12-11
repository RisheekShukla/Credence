"""The outbox worker: turns `index_outbox` events into Elasticsearch bulk
requests, and the command line for the outbox (`python -m app.outbox ...`).

One event = one document. Processing an event:

    1. borrow a connection, load the document's index rows into memory, return it
    2. with NO connection held: one bulk request (app/indexing.py: idempotent by chunk UUID)
    3. borrow a connection, record the outcome (done / pending with backoff / failed), return it

Any number of workers may run: claims use FOR UPDATE SKIP LOCKED and every
outcome update is guarded by the claim token issued with that claim, so a
worker that lost its lease (crashed, then came back late) cannot overwrite
what another worker did since. Transport failures and 429/5xx item rejections
are retried with exponential backoff and jitter up to OUTBOX_MAX_ATTEMPTS;
deterministic rejections (strict mapping) fail the event immediately.

Missing index: before every bulk the worker checks that the index exists and
creates it from the code's definition when it does not (Elasticsearch would
otherwise auto-create it with a guessed, non-strict mapping on the first bulk).
A recreated index is empty: `python -m app.outbox backfill --all` re-enqueues
every document. Unavailable node at startup: `run` waits and retries (bounded
backoff), `run --once` fails with a clear message.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import signal
import socket
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from app import config, outbox
from app.db import Database, database_url
from app.indexing import BulkResult, actions, bulk_index, ensure_index
from app.keyword_index import KeywordIndexConfigError, elasticsearch_index, elasticsearch_url
from app.outbox import ClaimedEvent, Outcome
from app.repository import get_document, load_index_rows

log = logging.getLogger("credence.outbox")


def new_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"


class Worker:
    """Owns nothing but references: the pool (`Database`), the Elasticsearch
    client and the index name. `run_once` drains what is claimable now."""

    def __init__(
        self,
        db: Database,
        client,
        index: str,
        worker_id: str | None = None,
        batch: int = config.OUTBOX_CLAIM_BATCH,
        lease_seconds: float = config.OUTBOX_LEASE_SECONDS,
        bulk_batch_size: int = config.KEYWORD_INDEX_BATCH_SIZE,
        rng: random.Random | Any = random,
    ) -> None:
        self.db = db
        self.client = client
        self.index = index
        self.worker_id = worker_id or new_worker_id()
        self.batch = batch
        self.lease_seconds = lease_seconds
        self.bulk_batch_size = bulk_batch_size
        self.rng = rng

    # --- one event ---------------------------------------------------------------------------

    def process(self, event: ClaimedEvent) -> Outcome:
        with self.db.connection() as conn:  # step 1: load, then release
            rows = load_index_rows(conn, event.document_id)
            document = get_document(conn, event.document_id) if not rows else None
        if not rows:
            note = "document deleted before indexing; nothing to do" if document is None else "document has no chunks; nothing to index"
            return self._record(event, Outcome("done", note=note), rows=0)

        started = time.perf_counter()
        kind, error, result = self._bulk(rows, event)  # step 2: no connection held
        elapsed = time.perf_counter() - started
        if result is not None:
            log.info("event %d document %s chunks %d bulk created=%d updated=%d failed=%d in %.2f s",
                     event.id, event.document_id, len(rows), result.created, result.updated, result.failed, elapsed)
        if kind == "ok" and result is not None and result.indexed != len(rows):  # defensive: never mark done on a short bulk
            kind, error = "retryable", f"bulk acknowledged {result.indexed} of {len(rows)} chunks"
        return self._record(event, outbox.decide(kind, error, event.attempts, self.rng), rows=len(rows))

    def _bulk(self, rows, event: ClaimedEvent) -> tuple[str, str | None, BulkResult | None]:
        from elastic_transport import TransportError
        from elasticsearch import ApiError

        indexed_at = datetime.now(timezone.utc).isoformat()
        try:
            self._ensure_index_present(event)
            result = bulk_index(self.client, self.index, actions(rows, self.index, indexed_at), self.bulk_batch_size)
        except ApiError as exc:  # whole request rejected (e.g. 404 index missing, 5xx)
            retryable = exc.status_code == 404 or exc.status_code in config.OUTBOX_RETRYABLE_HTTP_STATUSES
            return ("retryable" if retryable else "permanent"), f"{exc.__class__.__name__}: {exc}"[:500], None
        except TransportError as exc:  # unreachable, timeout, connection reset
            return "retryable", f"{exc.__class__.__name__}: {exc}"[:500], None
        kind = outbox.classify_failures(result.failures)
        error = outbox.describe_failures(result.failures) if result.failures else None
        return kind, error, result

    def _ensure_index_present(self, event: ClaimedEvent) -> None:
        """A bulk into a missing index would make Elasticsearch create it with
        a guessed mapping. Check first (one HEAD request) and create it from the
        code's definition when it is gone; a mapping drift raises
        KeywordIndexConfigError, which stops the worker (configuration problem)."""
        if self.client.indices.exists(index=self.index):
            return
        outcome = ensure_index(self.client, self.index, recreate=False)
        log.warning("event %d: index %s was missing and has been %s (empty, strict mapping). Other documents are no longer "
                    "indexed: run `python -m app.outbox backfill --all`", event.id, self.index, outcome)

    def _record(self, event: ClaimedEvent, outcome: Outcome, rows: int) -> Outcome:
        with self.db.connection() as conn:  # step 3; every update is keyed by this claim's token
            if outcome.kind == "done":
                applied = outbox.mark_done(conn, event.id, event.claim_token, outcome.note)
            elif outcome.kind == "retry":
                applied = outbox.reschedule(conn, event.id, event.claim_token, outcome.delay_seconds or 0.0, outcome.error or "")
            else:
                applied = outbox.mark_failed(conn, event.id, event.claim_token, outcome.error or "")
        if not applied:
            log.warning("event %d: lease lost (claimed again since, token %s stale); outcome %s not recorded", event.id, str(event.claim_token)[:8], outcome.kind)
        elif outcome.kind == "done":
            log.info("event %d -> done%s", event.id, f" ({outcome.note})" if outcome.note else "")
        elif outcome.kind == "retry":
            log.warning("event %d attempt %d -> retry in %.1f s: %s", event.id, event.attempts, outcome.delay_seconds or 0.0, outcome.error)
        else:
            log.error("event %d attempt %d -> FAILED: %s", event.id, event.attempts, outcome.error)
        return outcome

    # --- the loop -------------------------------------------------------------------------------

    def claim(self) -> list[ClaimedEvent]:
        with self.db.connection() as conn:
            return outbox.claim(conn, self.worker_id, self.batch, self.lease_seconds)

    def run_once(self) -> int:
        """Claim and process until nothing is claimable right now. Returns the
        number of events processed."""
        processed = 0
        while True:
            events = self.claim()
            if not events:
                return processed
            log.info("worker %s claimed %d event(s)", self.worker_id, len(events))
            for event in events:
                self.process(event)
                processed += 1

    def run_forever(self, poll_interval: float, stop) -> int:
        """Poll until `stop()` is true. Sleeps `poll_interval` when idle."""
        total = 0
        while not stop():
            n = self.run_once()
            total += n
            if n == 0:
                time.sleep(poll_interval)
        return total


# --- Command line ------------------------------------------------------------------------------------


def _connect_elasticsearch(url: str):
    from elasticsearch import Elasticsearch

    return Elasticsearch(url, request_timeout=30, max_retries=0)  # the outbox does the retrying


def wait_for_elasticsearch(client, url: str, stop, sleep=time.sleep, max_wait: float = config.OUTBOX_STARTUP_MAX_WAIT_SECONDS):
    """Keep asking the node for `info()` until it answers or `stop()` is true,
    sleeping 1, 2, 4 ... up to `max_wait` seconds between tries. Returns the
    info dict, or None when stopped. The worker is a daemon: a node that is
    down when it starts is an outage to wait out, not a reason to exit."""
    from elastic_transport import TransportError

    delay = 1.0
    while not stop():
        try:
            return client.info()
        except TransportError as exc:
            log.warning("elasticsearch at %s not reachable (%s); retrying in %.0f s", url, exc.__class__.__name__, delay)
        sleep(delay)
        delay = min(max_wait, delay * 2)
    return None


def _format_event(e: outbox.OutboxEvent) -> str:
    error = f" error={e.last_error!r}" if e.last_error else ""
    lease = f" lease_expires={e.lease_expires_at.astimezone():%H:%M:%S}" if e.lease_expires_at else ""
    return (f"#{e.id} {e.status:<10} document={e.document_id} attempts={e.attempts} "
            f"available={e.available_at.astimezone():%Y-%m-%d %H:%M:%S}{lease} by={e.claimed_by or '-'}{error}")  # local time


def cmd_run(args, db: Database) -> int:
    url = args.elasticsearch_url or elasticsearch_url()
    if not url:
        print(f"error: {config.ELASTICSEARCH_URL_ENV} is not set (see .env.example)", file=sys.stderr)
        return 1
    index = args.index or elasticsearch_index()
    client = _connect_elasticsearch(url)
    stopping = {"flag": False}

    def _stop(signum, frame):  # noqa: ARG001
        log.info("signal %s: stopping after the current event", signum)
        stopping["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        if args.once:
            from elastic_transport import TransportError

            try:
                info = client.info()  # a one-shot run cannot wait: report and exit non-zero
            except TransportError as exc:
                print(f"error: elasticsearch at {url} is not reachable ({exc.__class__.__name__}); pending events stay pending", file=sys.stderr)
                return 1
        else:
            info = wait_for_elasticsearch(client, url, lambda: stopping["flag"])
            if info is None:
                return 0  # stopped while waiting
        try:
            outcome = ensure_index(client, index, recreate=False)  # never destructive here
        except KeywordIndexConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        worker = Worker(db, client, index, worker_id=args.worker_id, batch=args.batch, lease_seconds=args.lease_seconds)
        log.info("worker %s: elasticsearch %s at %s, index %s (%s), lease %.0f s, batch %d",
                 worker.worker_id, info["version"]["number"], url, index, outcome, worker.lease_seconds, worker.batch)
        if args.once:
            n = worker.run_once()
            log.info("drained: %d event(s) processed", n)
            return 0
        worker.run_forever(args.poll_interval, lambda: stopping["flag"])
        return 0
    finally:
        client.close()


def cmd_status(args, db: Database) -> int:
    with db.connection() as conn:
        c = outbox.counts(conn)
        failed = outbox.list_events(conn, "failed", limit=args.limit)
        processing = outbox.list_events(conn, "processing", limit=args.limit)
        pending = outbox.list_events(conn, "pending", limit=args.limit)
    oldest = f"{c.oldest_pending_age_seconds:.0f} s" if c.oldest_pending_age_seconds is not None else "-"
    print(f"pending {c.pending}  processing {c.processing}  done {c.done}  failed {c.failed}  "
          f"(claimable now {c.due_now}, oldest pending {oldest})")
    for title, events in (("pending", pending), ("processing", processing), ("failed", failed)):
        if events:
            print(f"{title}:")
            for e in events:
                print("  " + _format_event(e))
    return 0


def cmd_retry(args, db: Database) -> int:
    if not args.ids and not args.all_failed:
        print("error: give event ids or --all-failed", file=sys.stderr)
        return 2
    with db.connection() as conn:
        try:
            result = outbox.retry(conn, None if args.all_failed else args.ids)
        except outbox.OutboxError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    print(f"reset to pending: {len(result.reset)} event(s)" + (f" {result.reset}" if result.reset else ""))
    if result.conflicting:
        print(f"left as failed (the document already has an open event that will index it): {result.conflicting}")
    skipped = sorted(set(args.ids) - set(result.reset) - set(result.conflicting)) if args.ids else []
    if skipped:
        print(f"skipped (not failed): {skipped}")
    return 0


def cmd_backfill(args, db: Database) -> int:
    with db.connection() as conn:
        ids = outbox.backfill(conn, include_done=args.all)
        c = outbox.counts(conn)
    scope = "every document without an open event" if args.all else "documents with no event at all"
    print(f"backfill ({scope}): enqueued {len(ids)} event(s); pending now {c.pending}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.outbox", description="PostgreSQL -> Elasticsearch index outbox")
    parser.add_argument("--database-url", default=None, help=f"default: ${config.DATABASE_URL_ENV} / .env")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="poll the outbox and index documents into Elasticsearch")
    run.add_argument("--once", action="store_true", help="process what is claimable now, then exit")
    run.add_argument("--elasticsearch-url", default=None, help=f"default: ${config.ELASTICSEARCH_URL_ENV} / .env")
    run.add_argument("--index", default=None, help=f"default: ${config.ELASTICSEARCH_INDEX_ENV} or {config.ELASTICSEARCH_DEFAULT_INDEX}")
    run.add_argument("--worker-id", default=None, help="default: host:pid:random")
    run.add_argument("--batch", type=int, default=config.OUTBOX_CLAIM_BATCH)
    run.add_argument("--lease-seconds", type=float, default=config.OUTBOX_LEASE_SECONDS)
    run.add_argument("--poll-interval", type=float, default=config.OUTBOX_POLL_INTERVAL_SECONDS)

    status = sub.add_parser("status", help="counts per status and the open / failed events")
    status.add_argument("--limit", type=int, default=20)

    retry = sub.add_parser("retry", help="reset failed events to pending")
    retry.add_argument("ids", type=int, nargs="*")
    retry.add_argument("--all-failed", action="store_true")

    backfill = sub.add_parser("backfill", help="enqueue stored documents that have no outbox event")
    backfill.add_argument("--all", action="store_true", help="also documents whose events are done/failed (after --recreate)")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s [outbox] %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("elastic_transport.transport").setLevel(logging.WARNING)  # one line per request is noise here

    db = Database(args.database_url or database_url(), min_size=1, max_size=2)
    db.open()  # connects, checks pgvector + schema version (fail fast)
    try:
        return {"run": cmd_run, "status": cmd_status, "retry": cmd_retry, "backfill": cmd_backfill}[args.command](args, db)
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
