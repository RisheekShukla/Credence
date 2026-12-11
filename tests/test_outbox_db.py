"""The index outbox against the real test database (pytest -m db): the event
is written in the ingest transaction and rolled back with it; claims are
exclusive across connections (FOR UPDATE SKIP LOCKED), count attempts and
respect leases; every outcome update is guarded by the claiming worker;
backfill and retry are idempotent; the worker reschedules with backoff when
Elasticsearch is unreachable (no node needed: a closed port)."""

import uuid
from datetime import timedelta

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.errors import DataException

from app import config, outbox
from app.db import Database
from app.outbox_worker import Worker
from app.repository import insert_document_with_chunks
from tests.test_persistence import TOKEN_PARAMS, new_chunk, new_document, policy_pdf, post_pdf
from tests.test_retrieval import basis, store

pytestmark = pytest.mark.db


def events(conn: psycopg.Connection) -> list[dict]:
    return conn.execute("SELECT * FROM index_outbox ORDER BY id").fetchall()


def shift_lease(conn: psycopg.Connection, event_id: int, seconds: float) -> None:
    conn.execute("UPDATE index_outbox SET lease_expires_at = now() + make_interval(secs => %s) WHERE id = %s", (seconds, event_id))


def make_due(conn: psycopg.Connection, event_id: int) -> None:
    conn.execute("UPDATE index_outbox SET available_at = now() - interval '1 second' WHERE id = %s", (event_id,))


@pytest.fixture
def pool(db_url: str):
    db = Database(db_url, min_size=1, max_size=2)
    db.open()
    yield db
    db.close()


# --- atomic creation ---------------------------------------------------------------------------------


def test_ingest_writes_one_pending_event_in_the_same_transaction(db_client: TestClient, db_conn: psycopg.Connection) -> None:
    pdf = policy_pdf()
    body = post_pdf(db_client, "/documents/ingest", pdf, **TOKEN_PARAMS).json()

    rows = events(db_conn)
    assert len(rows) == 1 and str(rows[0]["document_id"]) == body["document_id"]
    assert (rows[0]["status"], rows[0]["attempts"], rows[0]["event_type"]) == ("pending", 0, "index_document")
    assert body["indexing"] == {"event_id": rows[0]["id"], "status": "pending", "attempts": 0}

    # A duplicate upload stores nothing new and reports the existing document's latest event.
    again = post_pdf(db_client, "/documents/ingest", pdf, **TOKEN_PARAMS).json()  # same bytes = same sha256
    assert again["created"] is False and again["indexing"] == body["indexing"] and len(events(db_conn)) == 1


def test_a_failed_insert_leaves_no_document_and_no_event(db_url: str, db_conn: psycopg.Connection) -> None:
    with psycopg.connect(db_url, row_factory=psycopg.rows.dict_row) as conn:
        from pgvector.psycopg import register_vector

        register_vector(conn)
        with pytest.raises(DataException):  # 383 dimensions into VECTOR(384): the chunk insert fails
            insert_document_with_chunks(conn, new_document(), [new_chunk(1), new_chunk(2, dim=383)])
    assert db_conn.execute("SELECT count(*) AS n FROM documents").fetchone()["n"] == 0
    assert events(db_conn) == []


# --- claiming ---------------------------------------------------------------------------------------------


def test_claims_are_exclusive_across_connections_and_count_attempts(db_url: str, db_conn: psycopg.Connection) -> None:
    first = store(db_conn, "a" * 64, [basis(0)])
    second = store(db_conn, "b" * 64, [basis(1)])
    e1, e2 = [r["id"] for r in events(db_conn)]

    with psycopg.connect(db_url, row_factory=psycopg.rows.dict_row) as locker, psycopg.connect(db_url, row_factory=psycopg.rows.dict_row) as worker_b:
        with locker.transaction():
            locker.execute("SELECT id FROM index_outbox WHERE id = %s FOR UPDATE", (e1,))  # worker A is mid-claim on e1
            claimed = outbox.claim(worker_b, "B", batch=10, lease_seconds=300)
            assert [(c.id, c.document_id, c.attempts) for c in claimed] == [(e2, second, 1)]  # skipped the locked row, no waiting
        claimed = outbox.claim(worker_b, "B", batch=10, lease_seconds=300)
        assert [(c.id, c.document_id) for c in claimed] == [(e1, first)]
        assert outbox.claim(worker_b, "B", batch=10, lease_seconds=300) == []  # both leased now

    rows = events(db_conn)
    assert all(r["status"] == "processing" and r["claimed_by"] == "B" and r["attempts"] == 1 for r in rows)
    assert all(r["lease_expires_at"] > r["created_at"] + timedelta(seconds=290) for r in rows)


def test_an_expired_lease_is_claimable_again_and_a_live_one_is_not(db_conn: psycopg.Connection) -> None:
    store(db_conn, "a" * 64, [basis(0)])
    (event,) = outbox.claim(db_conn, "A", batch=1, lease_seconds=300)
    assert outbox.claim(db_conn, "B", batch=1, lease_seconds=300) == []  # A's lease is live

    shift_lease(db_conn, event.id, -1)  # A died; its lease ran out
    (reclaimed,) = outbox.claim(db_conn, "B", batch=1, lease_seconds=300)
    assert (reclaimed.id, reclaimed.attempts) == (event.id, 2)  # the crash counted as an attempt
    row = events(db_conn)[0]
    assert (row["status"], row["claimed_by"]) == ("processing", "B")


# --- outcomes -----------------------------------------------------------------------------------------------


def test_outcome_updates_are_guarded_by_the_claiming_worker(db_conn: psycopg.Connection) -> None:
    store(db_conn, "a" * 64, [basis(0)])
    (event,) = outbox.claim(db_conn, "A", batch=1, lease_seconds=300)

    assert outbox.mark_done(db_conn, event.id, uuid.uuid4()) is False  # not this claim's token
    assert events(db_conn)[0]["status"] == "processing"

    assert outbox.reschedule(db_conn, event.id, event.claim_token, delay_seconds=3600, error="ConnectionError") is True
    row = events(db_conn)[0]
    assert (row["status"], row["claimed_by"], row["claim_token"], row["lease_expires_at"], row["last_error"]) == ("pending", None, None, None, "ConnectionError")
    assert outbox.claim(db_conn, "A", batch=1, lease_seconds=300) == []  # not due for an hour

    make_due(db_conn, event.id)
    stale = event
    (event,) = outbox.claim(db_conn, "A", batch=1, lease_seconds=300)
    assert event.attempts == 2 and event.claim_token != stale.claim_token and events(db_conn)[0]["last_error"] is None
    assert outbox.mark_done(db_conn, event.id, stale.claim_token) is False  # same worker, previous attempt: still refused
    assert outbox.mark_failed(db_conn, event.id, event.claim_token, "1 bulk item(s) rejected") is True
    row = events(db_conn)[0]
    assert row["status"] == "failed" and row["processed_at"] is not None
    assert outbox.mark_done(db_conn, event.id, event.claim_token) is False  # no longer processing: nothing to overwrite

    # Manual recovery: failed -> pending with attempts reset; retrying a non-failed id is a no-op.
    assert outbox.retry(db_conn, [event.id, 999_999]) == outbox.RetryResult(reset=[event.id], conflicting=[])
    row = events(db_conn)[0]
    assert (row["status"], row["attempts"], row["last_error"], row["processed_at"], row["claim_token"]) == ("pending", 0, None, None, None)
    assert outbox.retry(db_conn, None) == outbox.RetryResult([], [])

    (event,) = outbox.claim(db_conn, "A", batch=1, lease_seconds=300)
    assert outbox.mark_done(db_conn, event.id, event.claim_token, note=None) is True
    assert events(db_conn)[0]["status"] == "done"


def test_an_expired_lease_with_no_attempts_left_is_failed_not_reclaimed(db_conn: psycopg.Connection) -> None:
    """A worker that crashes on one event every time: the lease expires, the
    event is reclaimed, attempts grow. Without a bound this loops forever."""
    store(db_conn, "a" * 64, [basis(0)])
    for expected in range(1, config.OUTBOX_MAX_ATTEMPTS + 1):
        (event,) = outbox.claim(db_conn, f"crasher-{expected}", batch=1, lease_seconds=300)
        assert event.attempts == expected
        shift_lease(db_conn, event.id, -1)  # ... and the worker dies without recording anything

    assert outbox.claim(db_conn, "survivor", batch=1, lease_seconds=300) == []  # 8 attempts used: not claimed a 9th time
    row = events(db_conn)[0]
    assert row["status"] == "failed" and row["attempts"] == config.OUTBOX_MAX_ATTEMPTS
    assert row["last_error"].startswith("attempts exhausted (8/8) after a lost lease") and "crasher-8" in row["last_error"]
    assert outbox.counts(db_conn).failed == 1

    # Manual retry still works afterwards (attempts reset), the normal path again.
    assert outbox.retry(db_conn, [row["id"]]).reset == [row["id"]]
    (event,) = outbox.claim(db_conn, "survivor", batch=1, lease_seconds=300)
    assert event.attempts == 1


def test_retry_skips_and_reports_events_whose_document_already_has_an_open_event(db_conn: psycopg.Connection) -> None:
    doc = store(db_conn, "a" * 64, [basis(0)])
    other = store(db_conn, "b" * 64, [basis(1)])
    for _ in range(2):  # both events fail once
        for event in outbox.claim(db_conn, "A", batch=10, lease_seconds=300):
            assert outbox.mark_failed(db_conn, event.id, event.claim_token, "boom")
        break
    failed_doc, failed_other = [e.id for e in sorted(outbox.list_events(db_conn, "failed"), key=lambda e: e.id)]
    newer = outbox.backfill(db_conn, include_done=True)  # `doc` and `other` get fresh pending events
    assert len(newer) == 2
    db_conn.execute("DELETE FROM index_outbox WHERE id = %s", (outbox.latest_event(db_conn, other).id,))  # only `doc` keeps an open one

    result = outbox.retry(db_conn, None)
    assert result == outbox.RetryResult(reset=[failed_other], conflicting=[failed_doc])  # the batch went through, the conflict is named
    assert outbox.get_event(db_conn, failed_doc).status == "failed" and outbox.get_event(db_conn, failed_other).status == "pending"
    assert outbox.latest_event(db_conn, doc).status == "pending"  # the open event that will index `doc` is untouched


def test_counts_and_listing(db_conn: psycopg.Connection) -> None:
    store(db_conn, "a" * 64, [basis(0)])
    store(db_conn, "b" * 64, [basis(1)])
    (claimed,) = outbox.claim(db_conn, "A", batch=1, lease_seconds=300)

    c = outbox.counts(db_conn)
    assert (c.pending, c.processing, c.done, c.failed, c.due_now) == (1, 1, 0, 0, 1)
    assert c.oldest_pending_age_seconds is not None and c.oldest_pending_age_seconds >= 0
    assert [e.id for e in outbox.list_events(db_conn, "processing")] == [claimed.id]
    assert len(outbox.list_events(db_conn)) == 2 and outbox.get_event(db_conn, claimed.id).claimed_by == "A"


# --- backfill -------------------------------------------------------------------------------------------------


def test_backfill_enqueues_documents_without_events_and_is_idempotent(db_conn: psycopg.Connection) -> None:
    legacy = store(db_conn, "a" * 64, [basis(0)])
    db_conn.execute("DELETE FROM index_outbox WHERE document_id = %s", (legacy,))  # a row from before the outbox existed
    synced = store(db_conn, "b" * 64, [basis(1)])
    (event,) = outbox.claim(db_conn, "A", batch=1, lease_seconds=300)
    assert event.document_id == synced and outbox.mark_done(db_conn, event.id, event.claim_token)
    pending_doc = store(db_conn, "c" * 64, [basis(2)])  # open event already

    new_ids = outbox.backfill(db_conn, include_done=False)
    assert len(new_ids) == 1 and outbox.get_event(db_conn, new_ids[0]).document_id == legacy
    assert outbox.backfill(db_conn, include_done=False) == []  # idempotent

    # --all: documents whose events are all closed are enqueued again (after an index --recreate);
    # the two with an open event are skipped by the partial unique index.
    again = outbox.backfill(db_conn, include_done=True)
    assert len(again) == 1 and outbox.get_event(db_conn, again[0]).document_id == synced
    assert outbox.backfill(db_conn, include_done=True) == []
    assert outbox.counts(db_conn).pending == 3 and outbox.latest_event(db_conn, pending_doc).status == "pending"


# --- the worker and the API without a reachable node ------------------------------------------------------------------


def test_api_starts_with_elasticsearch_unreachable_and_keyword_search_answers_503(db_url: str, db_conn: psycopg.Connection) -> None:
    from app.main import create_app
    from tests.conftest import LOOPBACK_CLIENT
    from tests.fake_embedding import fake_model

    model, _ = fake_model(dim=384, max_tokens=512)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch="http://127.0.0.1:9")
    pdf = policy_pdf()
    with TestClient(app, client=LOOPBACK_CLIENT) as http:
        assert app.state.keyword_index.degraded_reason is not None
        body = post_pdf(http, "/documents/ingest", pdf, **TOKEN_PARAMS).json()
        assert body["created"] is True and body["indexing"]["status"] == "pending"  # ingestion does not need the node
        response = http.post("/retrieval/keyword", json={"query": "payslips"})
        assert (response.status_code, response.json()["error"]["code"]) == (503, "keyword_search_unavailable")
        assert response.headers["retry-after"] == "1"
        assert http.post("/retrieval/search", json={"query": "payslips", "top_k": 1}).status_code == 200  # semantic search unaffected


def test_worker_reschedules_with_backoff_when_elasticsearch_is_unreachable(pool: Database, db_conn: psycopg.Connection) -> None:
    from elasticsearch import Elasticsearch

    store(db_conn, "a" * 64, [basis(0), basis(1)])
    dead = Elasticsearch("http://127.0.0.1:9", request_timeout=1, max_retries=0)  # nothing listens on port 9
    try:
        worker = Worker(pool, dead, "credence_chunks_test", worker_id="W1", lease_seconds=300)
        assert worker.run_once() == 1
    finally:
        dead.close()

    row = events(db_conn)[0]
    assert (row["status"], row["attempts"], row["claimed_by"]) == ("pending", 1, None)
    assert row["last_error"].startswith(("ConnectionError", "ConnectionTimeout"))  # transport failure, named
    assert row["available_at"] > row["created_at"] + timedelta(seconds=config.OUTBOX_BACKOFF_BASE_SECONDS / 2 - 0.5)
    assert outbox.claim(db_conn, "W2", batch=1, lease_seconds=300) == []  # backing off: not claimable yet


def test_worker_marks_a_deleted_document_done_with_a_note(pool: Database, db_conn: psycopg.Connection) -> None:
    class Exploding:
        def __getattr__(self, item):
            raise AssertionError("Elasticsearch must not be called for a document without chunks")

    doc = store(db_conn, "a" * 64, [basis(0)])
    db_conn.execute("DELETE FROM documents WHERE id = %s", (doc,))  # event survives: no foreign key, on purpose
    worker = Worker(pool, Exploding(), "credence_chunks_test", worker_id="W1")
    assert worker.run_once() == 1
    row = events(db_conn)[0]
    assert row["status"] == "done" and row["last_error"] == "document deleted before indexing; nothing to do"


def test_a_worker_that_lost_its_lease_cannot_overwrite_the_new_owner(pool: Database, db_conn: psycopg.Connection) -> None:
    store(db_conn, "a" * 64, [basis(0)])
    worker_a = Worker(pool, object(), "credence_chunks_test", worker_id="A", lease_seconds=300)
    (event,) = worker_a.claim()
    shift_lease(db_conn, event.id, -1)
    (reclaimed,) = outbox.claim(db_conn, "B", batch=1, lease_seconds=300)  # B took over
    assert reclaimed.claim_token != event.claim_token

    outcome = worker_a._record(event, outbox.Outcome("done"), rows=1)  # A comes back late with its result
    assert outcome.kind == "done"
    row = events(db_conn)[0]
    assert (row["status"], row["claimed_by"], row["attempts"], row["claim_token"]) == ("processing", "B", 2, reclaimed.claim_token)  # untouched by A

    # Same for the SAME worker reclaiming its own expired event: the old token is stale.
    shift_lease(db_conn, event.id, -1)
    (again,) = worker_a.claim()
    assert again.attempts == 3 and again.claim_token not in (event.claim_token, reclaimed.claim_token)
    assert worker_a._record(reclaimed, outbox.Outcome("done"), rows=1).kind == "done" and events(db_conn)[0]["status"] == "processing"
    assert worker_a._record(again, outbox.Outcome("done"), rows=1).kind == "done" and events(db_conn)[0]["status"] == "done"
