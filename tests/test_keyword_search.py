"""Keyword retrieval without an Elasticsearch node or a database: the index
definition, the Query DSL, the error translation, the optional wiring."""

import uuid

import pytest
from elastic_transport import ApiResponseMeta, ConnectionError as EsConnectionError, HttpHeaders, NodeConfig
from elasticsearch import ApiError, NotFoundError
from fastapi.testclient import TestClient

from app import config
from app.keyword_index import (
    INDEX_MAPPING,
    INDEX_SETTINGS,
    MAPPING_FINGERPRINT,
    KeywordIndex,
    KeywordIndexConfigError,
    KeywordIndexMissingError,
    KeywordSearchError,
    KeywordSearchUnavailableError,
    check_index_name,
    count_body,
    elasticsearch_url,
    index_body,
    mapping_fingerprint,
    search_body,
    stored_mapping_fingerprint,
)
from app.main import create_app
from tests.fake_embedding import fake_model


def api_error(cls, status: int, message: str):
    meta = ApiResponseMeta(status=status, http_version="1.1", headers=HttpHeaders(), duration=0.0, node=NodeConfig("http", "127.0.0.1", 9201))
    return cls(message, meta, {"error": {"type": message}})


class FakeSearchClient:
    """The slice of the official client the app uses, with canned answers."""

    def __init__(self, hits: list[tuple[str, float]] = (), total: int | None = None, counts: dict | None = None, fail: Exception | None = None) -> None:
        self.hits, self.total, self.counts, self.fail = list(hits), total, counts or {}, fail
        self.calls: list[tuple] = []
        self.closed = False

    def info(self):
        if self.fail:
            raise self.fail
        return {"version": {"number": "9.6.0", "lucene_version": "10.5.2"}, "cluster_name": "fake"}

    def search(self, *, index, body):
        self.calls.append(("search", index, body))
        if self.fail:
            raise self.fail
        total = self.total if self.total is not None else len(self.hits)
        return {"hits": {"total": {"value": total, "relation": "eq"}, "hits": [{"_id": i, "_score": s} for i, s in self.hits]}}

    def count(self, *, index, body):
        self.calls.append(("count", index, body))
        if self.fail:
            raise self.fail
        key = "filtered" if "terms" in body["query"] else "all"
        return {"count": self.counts.get(key, len(self.hits))}

    def close(self):
        self.closed = True


# --- index definition ----------------------------------------------------------------------------


def test_mapping_is_strict_english_analyzed_and_fingerprinted() -> None:
    props = INDEX_MAPPING["properties"]
    assert INDEX_MAPPING["dynamic"] == "strict"
    assert props["text"]["analyzer"] == "english" and props["text"]["fields"]["standard"]["analyzer"] == "standard"
    assert props["headings"]["analyzer"] == "english"
    assert props["chunk_id"]["type"] == props["document_id"]["type"] == "keyword"
    assert props["chunk_index"]["type"] == "integer"
    assert INDEX_SETTINGS == {"number_of_shards": 1, "number_of_replicas": 0}

    body = index_body()
    assert body["mappings"]["_meta"] == {"mapping_fingerprint": MAPPING_FINGERPRINT, "analyzer": "english"}
    assert body["settings"] == {"index": INDEX_SETTINGS}
    assert len(MAPPING_FINGERPRINT) == 64 and mapping_fingerprint() == MAPPING_FINGERPRINT
    changed = {**INDEX_MAPPING, "properties": {**INDEX_MAPPING["properties"], "extra": {"type": "keyword"}}}
    assert mapping_fingerprint(mapping=changed) != MAPPING_FINGERPRINT
    assert stored_mapping_fingerprint({"idx": {"mappings": body["mappings"]}}, "idx") == MAPPING_FINGERPRINT
    assert stored_mapping_fingerprint({"idx": {"mappings": {"properties": {}}}}, "idx") is None


def test_query_dsl_matches_the_documented_shape() -> None:
    a, b = uuid.uuid4(), uuid.uuid4()
    body = search_body("processing fee", 7, [a, b])

    assert body == {
        "query": {"bool": {
            "must": [{"multi_match": {"query": "processing fee", "fields": ["text", "headings^2"], "type": "best_fields"}}],
            "filter": [{"terms": {"document_id": [str(a), str(b)]}}],
        }},
        "size": 7,
        "track_total_hits": True,
        "_source": False,
        "sort": [{"_score": "desc"}, {"document_id": "asc"}, {"chunk_index": "asc"}],
    }
    assert "filter" not in search_body("x", 1, None)["query"]["bool"]
    assert count_body(None) == {"query": {"match_all": {}}}
    assert count_body([a]) == {"query": {"terms": {"document_id": [str(a)]}}}
    assert config.KEYWORD_SEARCH_FIELDS == ("text", "headings^2")


def test_destructive_operations_are_scoped_to_credence_indices() -> None:
    check_index_name("credence_chunks")
    check_index_name("credence_chunks_test")
    for name in ("loan_policies", "loan_policies_english", "chunks", ""):
        with pytest.raises(KeywordIndexConfigError, match="refusing"):
            check_index_name(name)


# --- client wrapper ----------------------------------------------------------------------------------


def test_search_parses_hits_in_order_and_verify_records_versions() -> None:
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    fake = FakeSearchClient(hits=[(a, 7.5), (b, 7.5)], total=12)
    index = KeywordIndex(fake, "credence_chunks_test")

    info = index.verify()
    hits = index.search("fee", 2, None)

    assert (index.version, index.lucene_version, info["cluster_name"]) == ("9.6.0", "10.5.2", "fake")
    assert [(str(r.chunk_id), r.score) for r in hits.ranked] == [(a, 7.5), (b, 7.5)] and hits.total == 12
    assert fake.calls[0] == ("search", "credence_chunks_test", search_body("fee", 2, None))
    index.close()
    assert fake.closed


@pytest.mark.parametrize("exc,expected", [
    (api_error(NotFoundError, 404, "index_not_found_exception"), KeywordIndexMissingError),
    (EsConnectionError("connection refused"), KeywordSearchUnavailableError),
    (api_error(ApiError, 500, "search_phase_execution_exception"), KeywordSearchError),
])
def test_client_failures_become_keyword_search_errors(exc, expected) -> None:
    index = KeywordIndex(FakeSearchClient(fail=exc), "credence_chunks_test")
    with pytest.raises(expected):
        index.search("fee", 5, None)
    with pytest.raises(expected):
        index.count(None)


def test_unrelated_exceptions_propagate_unchanged() -> None:
    index = KeywordIndex(FakeSearchClient(fail=ZeroDivisionError("bug")), "credence_chunks_test")
    with pytest.raises(ZeroDivisionError):
        index.search("fee", 5, None)


# --- wiring ---------------------------------------------------------------------------------------


def test_keyword_search_is_optional_and_reports_not_configured(client: TestClient) -> None:
    response = client.post("/retrieval/keyword", json={"query": "processing fee"})

    assert response.status_code == 503
    assert response.json() == {"error": {"code": "keyword_search_unavailable", "message": "Keyword search is not configured (ELASTICSEARCH_URL unset)."}}
    assert response.headers["retry-after"] == "1"
    assert "/retrieval/keyword" in client.get("/openapi.json").json()["paths"]


def test_blank_query_is_rejected_before_any_dependency_is_touched(client: TestClient) -> None:
    response = client.post("/retrieval/keyword", json={"query": "   "})
    assert (response.status_code, response.json()["error"]["code"]) == (422, "empty_query")
    assert client.post("/retrieval/keyword", json={"query": "x", "document_ids": []}).status_code == 422
    assert client.post("/retrieval/keyword", json={"query": "x", "top_k": 51}).status_code == 422


def test_startup_is_degraded_not_refused_when_elasticsearch_is_set_but_unreachable() -> None:
    """Ingestion never needs the node (the outbox worker indexes later), so an
    outage at startup must not keep the API down: keyword search answers 503
    per request until the node is back."""
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch="http://127.0.0.1:9")
    with TestClient(app) as client:
        ki = app.state.keyword_index
        assert ki is not None and ki.version is None and "unavailable" in ki.degraded_reason
        assert client.get("/embeddings/model").status_code == 200  # the API is up
        with pytest.raises(KeywordSearchUnavailableError):  # what /retrieval/keyword turns into a 503 (see the db suite)
            ki.search("processing fee", 5, None)
        with pytest.raises(KeywordSearchUnavailableError):
            ki.verify()  # still down; a later successful verify() clears degraded_reason


def test_elasticsearch_url_is_none_when_unset(monkeypatch) -> None:
    monkeypatch.setattr("app.keyword_index.load_dotenv", lambda path=None: {})
    monkeypatch.delenv("ELASTICSEARCH_URL", raising=False)
    assert elasticsearch_url() is None
    monkeypatch.setenv("ELASTICSEARCH_URL", " http://127.0.0.1:9201 ")
    assert elasticsearch_url() == "http://127.0.0.1:9201"
