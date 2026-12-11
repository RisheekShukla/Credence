"""Outbox worker against the real Elasticsearch node and the test database
(pytest -m es): an ingested PDF becomes keyword-searchable after one worker
pass; a partial bulk rejection fails the event and keeps the accepted chunks;
a worker that crashed after claiming is recovered by another worker once the
lease expires; a lost "mark done" is recovered idempotently; backfill
synchronizes documents that predate the outbox."""

import time

import psycopg
import pytest
from fastapi.testclient import TestClient

import app.outbox_worker as worker_module
from app import outbox
from app.db import Database
from app.keyword_index import KeywordIndex
from app.main import create_app
from app.outbox_worker import Worker
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.test_keyword_index_es import es, ids_of, policy_corpus, resolve_test_index  # noqa: F401  (fixture)
from tests.test_persistence import TOKEN_PARAMS, policy_pdf, post_pdf

pytestmark = pytest.mark.es


@pytest.fixture
def pool(db_url: str):
    db = Database(db_url, min_size=1, max_size=2)
    db.open()
    yield db
    db.close()


def event_row(conn: psycopg.Connection, event_id: int) -> dict:
    return conn.execute("SELECT * FROM index_outbox WHERE id = %s", (event_id,)).fetchone()


def test_ingest_then_one_worker_pass_makes_the_document_keyword_searchable(es, db_url, db_conn) -> None:
    client, index = es
    url, _ = resolve_test_index()
    model, _ = fake_model(dim=384, max_tokens=512)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=KeywordIndex.connect(url, index))

    pdf = policy_pdf()
    with TestClient(app, client=LOOPBACK_CLIENT) as http:
        body = post_pdf(http, "/documents/ingest", pdf, **TOKEN_PARAMS).json()
        assert body["created"] is True and body["indexing"]["status"] == "pending"
        search = {"query": "payslips audited accounts", "top_k": 5, "document_ids": [body["document_id"]]}

        assert http.post("/retrieval/keyword", json=search).status_code == 503  # index does not exist yet: nothing indexed
        worker = Worker(app.state.db, client, index, worker_id="W1")
        worker_module.ensure_index(client, index, recreate=False)
        assert worker.run_once() == 1

        found = http.post("/retrieval/keyword", json=search).json()
        assert found["results"] and "payslips" in found["results"][0]["text"]
        assert found["corpus"]["stored_chunks"] == body["chunk_count"] == found["corpus"]["indexed_chunks"] == found["corpus"]["index_total_chunks"]
        assert found["corpus"]["stale_hits_dropped"] == 0

        row = event_row(db_conn, body["indexing"]["event_id"])
        assert (row["status"], row["attempts"], row["claimed_by"], row["last_error"]) == ("done", 1, "W1", None)
        assert worker.run_once() == 0  # nothing left

        again = post_pdf(http, "/documents/ingest", pdf, **TOKEN_PARAMS).json()  # same bytes = same sha256
        assert again["created"] is False and again["indexing"]["status"] == "done"


def test_partial_bulk_rejection_fails_the_event_and_keeps_the_accepted_chunks(es, pool, db_conn, monkeypatch) -> None:
    client, index = es
    fees, _ = policy_corpus(db_conn)
    worker_module.ensure_index(client, index, recreate=False)
    bad_id = ids_of(db_conn, fees)[0]
    real_actions = worker_module.actions

    def poisoned(rows, index_name, indexed_at):
        for action in real_actions(rows, index_name, indexed_at):
            if action["_id"] == bad_id:
                action["_source"]["not_in_mapping"] = "boom"
            yield action

    monkeypatch.setattr(worker_module, "actions", poisoned)
    worker = Worker(pool, client, index, worker_id="W1")
    assert worker.run_once() == 2  # both documents' events

    fees_event = outbox.latest_event(db_conn, fees)
    assert fees_event.status == "failed" and fees_event.attempts == 1  # deterministic rejection: no retries wasted
    assert "1 bulk item(s) rejected" in fees_event.last_error and "strict_dynamic_mapping_exception" in fees_event.last_error
    assert client.count(index=index)["count"] == 2  # the other fees chunk and the kyc chunk went in
    assert outbox.counts(db_conn).done == 1

    # Manual recovery after the cause is fixed: retry -> pending -> done; the earlier chunk is overwritten in place.
    monkeypatch.setattr(worker_module, "actions", real_actions)
    assert outbox.retry(db_conn, [fees_event.id]).reset == [fees_event.id]
    assert worker.run_once() == 1
    assert outbox.latest_event(db_conn, fees).status == "done" and client.count(index=index)["count"] == 3


def test_a_crashed_worker_is_recovered_by_another_after_the_lease_expires(es, pool, db_conn) -> None:
    client, index = es
    fees, _ = policy_corpus(db_conn)
    worker_module.ensure_index(client, index, recreate=False)

    # Worker A claims with a short lease and dies before indexing (nothing else happens on its behalf).
    (crashed,) = outbox.claim(db_conn, "A-crashed", batch=1, lease_seconds=1.0)
    other = outbox.claim(db_conn, "B", batch=10, lease_seconds=300)
    assert [c.document_id for c in other] != [crashed.document_id] and len(other) == 1

    worker_b = Worker(pool, client, index, worker_id="B", lease_seconds=300)
    assert worker_b.run_once() == 0  # A's lease is still live: B must not touch the event
    row = event_row(db_conn, crashed.id)
    assert (row["status"], row["claimed_by"]) == ("processing", "A-crashed")

    time.sleep(1.2)
    assert worker_b.run_once() == 1  # lease expired: reclaimed and processed by B
    row = event_row(db_conn, crashed.id)
    assert (row["status"], row["claimed_by"], row["attempts"]) == ("done", "B", 2)
    assert set(h["_id"] for h in client.search(index=index, query={"term": {"document_id": str(crashed.document_id)}}, _source=False)["hits"]["hits"]) == set(ids_of(db_conn, crashed.document_id))


def test_a_lost_mark_done_is_recovered_idempotently(es, pool, db_conn, monkeypatch) -> None:
    client, index = es
    fees, _ = policy_corpus(db_conn)
    worker_module.ensure_index(client, index, recreate=False)
    real_mark_done = outbox.mark_done
    calls = {"n": 0}

    def flaky_mark_done(conn, event_id, worker_id, note=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("database connection lost right after the bulk succeeded")
        return real_mark_done(conn, event_id, worker_id, note)

    monkeypatch.setattr(outbox, "mark_done", flaky_mark_done)
    worker = Worker(pool, client, index, worker_id="W1", batch=1, lease_seconds=300)
    with pytest.raises(RuntimeError, match="connection lost"):
        worker.run_once()  # the bulk went through, the status change did not: the worker crashes
    processing = [e for e in outbox.list_events(db_conn, "processing")]
    assert len(processing) == 1 and processing[0].attempts == 1
    chunk_ids = ids_of(db_conn, processing[0].document_id)
    assert all(client.get(index=index, id=i)["_version"] == 1 for i in chunk_ids)  # indexed once so far

    db_conn.execute("UPDATE index_outbox SET lease_expires_at = now() - interval '1 second' WHERE id = %s", (processing[0].id,))
    assert worker.run_once() == 2  # the reclaimed event, then the other document's event
    row = event_row(db_conn, processing[0].id)
    assert (row["status"], row["attempts"]) == ("done", 2)
    assert all(client.get(index=index, id=i)["_version"] == 2 for i in chunk_ids)  # overwritten in place, never duplicated
    assert client.count(index=index)["count"] == 3


def test_a_deleted_index_is_recreated_with_the_strict_mapping_before_the_bulk(es, pool, db_conn) -> None:
    """Without the check, the first bulk would make Elasticsearch auto-create
    the index with a guessed (dynamic) mapping and no fingerprint."""
    from app.keyword_index import MAPPING_FINGERPRINT

    client, index = es
    fees, kyc = policy_corpus(db_conn)
    worker = Worker(pool, client, index, worker_id="W1", batch=1)
    worker_module.ensure_index(client, index, recreate=False)
    assert worker.run_once() == 2 and client.count(index=index)["count"] == 3

    client.indices.delete(index=index)  # someone wiped the index while the worker runs
    assert outbox.backfill(db_conn, include_done=True) and worker.run_once() == 2

    mapping = client.indices.get_mapping(index=index)[index]["mappings"]
    assert mapping["dynamic"] == "strict" and mapping["_meta"]["mapping_fingerprint"] == MAPPING_FINGERPRINT
    assert mapping["properties"]["text"]["analyzer"] == "english"
    assert client.count(index=index)["count"] == 3 and {e.status for e in outbox.list_events(db_conn)} == {"done"}


def test_backfill_synchronizes_documents_that_predate_the_outbox(es, pool, db_conn) -> None:
    client, index = es
    fees, kyc = policy_corpus(db_conn)
    db_conn.execute("DELETE FROM index_outbox")  # as if both documents were ingested before the outbox existed
    worker_module.ensure_index(client, index, recreate=False)
    worker = Worker(pool, client, index, worker_id="W1")
    assert worker.run_once() == 0 and client.count(index=index)["count"] == 0  # nothing asks for indexing

    ids = outbox.backfill(db_conn, include_done=False)
    assert len(ids) == 2 and outbox.backfill(db_conn, include_done=False) == []
    assert worker.run_once() == 2
    assert client.count(index=index)["count"] == 3
    assert {e.status for e in outbox.list_events(db_conn)} == {"done"}
