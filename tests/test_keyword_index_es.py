"""Against the real Elasticsearch node (pytest -m es): index creation with the
strict mapping and fingerprint, idempotent bulk indexing from the test
database, stale-id detection, per-document bulk failures, the english
analyzer, deterministic tie-breaking and one end-to-end /retrieval/keyword
request. Uses only the index named by TEST_ELASTICSEARCH_INDEX, which must end
in _test: it is deleted and recreated here."""

import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from app.db import load_dotenv
from app.keyword_index import MAPPING_FINGERPRINT, KeywordIndex, KeywordIndexConfigError, elasticsearch_url, search_body
from app.main import create_app
from scripts import index_chunks as script
from tests.conftest import LOOPBACK_CLIENT
from tests.fake_embedding import fake_model
from tests.test_retrieval import basis, store

pytestmark = pytest.mark.es


def resolve_test_index() -> tuple[str, str]:
    load_dotenv()
    url = elasticsearch_url()
    if not url:
        pytest.skip("ELASTICSEARCH_URL not set (see .env.example)")
    index = os.environ.get("TEST_ELASTICSEARCH_INDEX", "").strip() or "credence_chunks_test"
    if not index.endswith("_test"):
        pytest.fail(f"TEST_ELASTICSEARCH_INDEX is {index!r}; es tests only use an index ending in _test (they delete it)")
    return url, index


@pytest.fixture
def es(db_url: str) -> Iterator[tuple[object, str]]:
    from elasticsearch import Elasticsearch

    url, index = resolve_test_index()
    client = Elasticsearch(url, request_timeout=10)
    try:
        client.info()
    except Exception as exc:  # noqa: BLE001
        client.close()
        pytest.skip(f"Elasticsearch unreachable at {url} ({exc.__class__.__name__}); run: docker compose up -d es")
    if client.indices.exists(index=index):
        client.indices.delete(index=index)
    yield client, index
    if client.indices.exists(index=index):
        client.indices.delete(index=index)
    client.close()


def set_text(conn: psycopg.Connection, document_id: uuid.UUID, chunk_index: int, text: str, headings: list[str]) -> None:
    conn.execute(
        "UPDATE document_chunks SET text = %s, headings = %s WHERE document_id = %s AND chunk_index = %s",
        (text, Jsonb([{"text": h, "level": i + 1, "page_number": 1, "start": 0, "end": len(h), "method": "font_size"} for i, h in enumerate(headings)]),
         document_id, chunk_index),
    )


def policy_corpus(conn: psycopg.Connection) -> tuple[uuid.UUID, uuid.UUID]:
    """Two small 'policy parts' with distinctive vocabulary."""
    fees = store(conn, "a" * 64, [basis(0), basis(1)], filename="03_fees.pdf")
    set_text(conn, fees, 1, "Interest rates depend on the applicant's risk band. Band C pays the highest premium.", ["Manual Part 3", "3.1 Base Rate"])
    set_text(conn, fees, 2, "A processing fee of 1.5 percent of the principal applies to every disbursed loan.", ["Manual Part 3", "3.2 Processing Fee"])
    kyc = store(conn, "b" * 64, [basis(2)], filename="06_kyc.pdf")
    set_text(conn, kyc, 1, "Applicants must present a government identity document and a proof of address.", ["Manual Part 6", "6.1 Identity Documents"])
    return fees, kyc


def ids_of(conn: psycopg.Connection, document_id: uuid.UUID) -> list[str]:
    return [str(r["id"]) for r in conn.execute("SELECT id FROM document_chunks WHERE document_id = %s ORDER BY chunk_index", (document_id,)).fetchall()]


# --- index lifecycle ----------------------------------------------------------------------------------


def test_ensure_index_creates_the_strict_mapping_and_refuses_drift(es) -> None:
    client, index = es

    assert script.ensure_index(client, index, recreate=False) == "created"
    mapping = client.indices.get_mapping(index=index)[index]["mappings"]
    settings = client.indices.get_settings(index=index)[index]["settings"]["index"]

    assert mapping["_meta"]["mapping_fingerprint"] == MAPPING_FINGERPRINT and mapping["dynamic"] == "strict"
    assert mapping["properties"]["text"]["analyzer"] == "english" and mapping["properties"]["text"]["fields"]["standard"]["analyzer"] == "standard"
    assert (settings["number_of_shards"], settings["number_of_replicas"]) == ("1", "0")
    assert script.ensure_index(client, index, recreate=False) == "kept"  # same fingerprint: untouched

    # An unexpected field is rejected by the strict mapping, never guessed.
    from elasticsearch import BadRequestError
    with pytest.raises(BadRequestError, match="strict_dynamic_mapping_exception"):
        client.index(index=index, id="x", document={"chunk_id": "x", "unexpected": 1})

    # Drift: another definition built this index -> refuse, unless --recreate.
    client.indices.put_mapping(index=index, meta={"mapping_fingerprint": "0" * 64})
    with pytest.raises(KeywordIndexConfigError, match="another mapping"):
        script.ensure_index(client, index, recreate=False)
    assert script.ensure_index(client, index, recreate=True) == "recreated"
    assert client.indices.get_mapping(index=index)[index]["mappings"]["_meta"]["mapping_fingerprint"] == MAPPING_FINGERPRINT


def test_the_script_never_touches_an_index_outside_the_credence_prefix(es) -> None:
    client, _ = es
    for name in ("loan_policies", "loan_policies_english", "chunks_test"):
        with pytest.raises(KeywordIndexConfigError, match="refusing"):
            script.ensure_index(client, name, recreate=True)
        assert not client.indices.exists(index=name)


# --- bulk indexing ------------------------------------------------------------------------------------


def test_bulk_indexing_is_idempotent_and_reports_stale_and_missing_ids(es, db_conn) -> None:
    client, index = es
    fees, kyc = policy_corpus(db_conn)
    script.ensure_index(client, index, recreate=False)

    first = script.index_chunks(db_conn, client, index, None, batch_size=2)
    second = script.index_chunks(db_conn, client, index, None, batch_size=500)

    assert first["counts"] == {"created": 3, "updated": 0, "failed": 0} and first["failures"] == []
    assert second["counts"] == {"created": 0, "updated": 3, "failed": 0}  # same _ids: overwritten, not duplicated
    assert client.count(index=index)["count"] == 3
    doc = client.get(index=index, id=ids_of(db_conn, fees)[1])["_source"]
    assert doc["headings"] == ["Manual Part 3", "3.2 Processing Fee"] and doc["heading_path"] == "Manual Part 3 › 3.2 Processing Fee"
    assert (doc["document_id"], doc["chunk_index"], doc["filename"], doc["sha256"], doc["chunker_version"]) == (str(fees), 2, "03_fees.pdf", "a" * 64, "2")
    assert script.stale_ids(db_conn, client, index, None) == (set(), set())

    # Deleting in PostgreSQL does not delete in the index: the ids become stale.
    kyc_ids = set(ids_of(db_conn, kyc))
    db_conn.execute("DELETE FROM documents WHERE id = %s", (kyc,))
    extra = store(db_conn, "c" * 64, [basis(3)], filename="07.pdf")  # stored, not yet indexed
    stale, missing = script.stale_ids(db_conn, client, index, None)
    assert stale == kyc_ids and missing == set(ids_of(db_conn, extra))

    # Scoped to one document's hash, the comparison ignores everything else.
    assert script.stale_ids(db_conn, client, index, ["a" * 64]) == (set(), set())

    # --recreate is the way to a clean index: the stale ids are gone.
    assert script.ensure_index(client, index, recreate=True) == "recreated"
    script.index_chunks(db_conn, client, index, None, batch_size=500)
    assert client.count(index=index)["count"] == 3 and script.stale_ids(db_conn, client, index, None) == (set(), set())


def test_one_rejected_document_is_reported_and_the_rest_are_indexed(es, db_conn, monkeypatch) -> None:
    client, index = es
    fees, _ = policy_corpus(db_conn)
    script.ensure_index(client, index, recreate=False)
    bad_id = ids_of(db_conn, fees)[0]
    real_actions = script.actions

    def poisoned(rows, index_name, indexed_at):
        for action in real_actions(rows, index_name, indexed_at):
            if action["_id"] == bad_id:
                action["_source"]["not_in_mapping"] = "boom"  # strict mapping rejects this one document
            yield action

    monkeypatch.setattr(script, "actions", poisoned)
    result = script.index_chunks(db_conn, client, index, None, batch_size=500)

    assert result["counts"] == {"created": 2, "updated": 0, "failed": 1}
    assert [f["id"] for f in result["failures"]] == [bad_id] and result["failures"][0]["status"] == 400
    assert result["failures"][0]["error"]["type"] == "strict_dynamic_mapping_exception"
    assert client.count(index=index)["count"] == 2


# --- ranking ----------------------------------------------------------------------------------------------


def test_english_analyzer_matches_inflections_and_the_heading_boost_and_explain_shows_bm25(es, db_conn) -> None:
    client, index = es
    fees, kyc = policy_corpus(db_conn)
    script.ensure_index(client, index, recreate=False)
    script.index_chunks(db_conn, client, index, None, batch_size=500)
    ki = KeywordIndex(client, index)

    hits = ki.search("processing fees", 5, None)  # "fees" -> stem "fee"; appears in heading (x2) and body
    assert [str(r.chunk_id) for r in hits.ranked] == [ids_of(db_conn, fees)[1]] and hits.total == 1

    assert ki.search("identity documents", 5, None).ranked[0].chunk_id == uuid.UUID(ids_of(db_conn, kyc)[0])
    assert ki.search("the of and", 5, None).ranked == []  # english stop words: nothing left to match
    assert ki.count(None) == 3 and ki.count([fees]) == 2

    explanation = client.explain(index=index, id=ids_of(db_conn, fees)[1], query=search_body("processing fee", 5, None)["query"])
    assert explanation["matched"] is True
    text = str(explanation["explanation"])
    assert "weight(" in text and "idf" in text and "tf" in text
    print("\n_explain for 'processing fee' on the 3.2 chunk:", explanation["explanation"]["description"], explanation["explanation"]["value"])


def test_equal_scores_are_ordered_by_document_id_then_chunk_index(es, db_conn) -> None:
    client, index = es
    first = store(db_conn, "a" * 64, [basis(0), basis(1)], filename="a.pdf")
    second = store(db_conn, "b" * 64, [basis(2)], filename="b.pdf")
    for doc, n in ((first, 2), (second, 1)):
        for i in range(1, n + 1):
            set_text(db_conn, doc, i, "Collateral valuation rules apply to secured loans.", ["Manual", "5.1 Valuation"])
    script.ensure_index(client, index, recreate=False)
    script.index_chunks(db_conn, client, index, None, batch_size=500)
    expected = [uuid.UUID(i) for d in sorted([first, second], key=str) for i in ids_of(db_conn, d)]

    ki = KeywordIndex(client, index)
    for _ in range(3):
        ranked = ki.search("collateral valuation", 3, None).ranked
        assert len({r.score for r in ranked}) == 1  # identical text, identical BM25
        assert [r.chunk_id for r in ranked] == expected


def test_end_to_end_request_hydrates_from_postgres(es, db_url, db_conn) -> None:
    client, index = es
    fees, _ = policy_corpus(db_conn)
    script.ensure_index(client, index, recreate=False)
    script.index_chunks(db_conn, client, index, None, batch_size=500)
    url, _ = resolve_test_index()
    model, _ = fake_model(dim=384, max_tokens=512)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=KeywordIndex.connect(url, index))

    with TestClient(app, client=LOOPBACK_CLIENT) as http:
        assert app.state.keyword_index.version is not None
        body = http.post("/retrieval/keyword", json={"query": "processing fee", "top_k": 3, "document_ids": [str(fees)]}).json()

    assert body["results"][0]["text"].startswith("A processing fee") and body["results"][0]["heuristic_headings"][1]["text"] == "3.2 Processing Fee"
    assert body["results"][0]["document"]["filename"] == "03_fees.pdf" and body["results"][0]["score"] > 0
    assert body["corpus"] == {"documents": 1, "stored_chunks": 2, "indexed_chunks": 2, "index_total_chunks": 3, "matching_hits": 1, "stale_hits_dropped": 0}
