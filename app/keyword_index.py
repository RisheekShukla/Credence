"""Elasticsearch keyword (BM25) retrieval over the chunks stored in PostgreSQL.

PostgreSQL stays the source of truth. The index holds, per chunk, only what
ranking needs (text, headings) plus identifiers and small metadata for
filtering and inspection; a hit is hydrated from PostgreSQL by chunk id
before it is returned, so the response carries exactly the stored chunk
(text, segments, headings, document fields). Indexing is a separate,
idempotent script (scripts/index_chunks.py); nothing is indexed at ingest
time, and deleting a document in PostgreSQL does NOT remove its chunks from
the index (re-run the script with --recreate for a clean index). Hits whose
chunk no longer exists in PostgreSQL are dropped and counted
(`stale_hits_dropped`).

Index identity: `mapping_fingerprint` is a SHA-256 over the canonical JSON of
the settings and mapping below and is stored in the mapping's `_meta`, so the
API and the scripts can tell an index built from another definition apart.

Connection lifecycle: one `Elasticsearch` client per process (it owns a
urllib3 connection pool and is thread-safe), opened in the FastAPI lifespan
when ELASTICSEARCH_URL is set, verified with `info()` so a wrong URL fails
the startup, and closed on shutdown. Request handlers call it from the
threadpool; every transport failure becomes a 503, a missing index a 503
`keyword_index_missing`, anything else a 500 without leaking detail.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

from app import config
from app.db import load_dotenv

log = logging.getLogger("credence.keyword_index")

# --- Errors ------------------------------------------------------------------------------


class KeywordSearchError(Exception):
    """Base of every keyword-search failure surfaced to a request (HTTP 5xx)."""

    status_code: int = 500
    code: str = "keyword_search_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class KeywordSearchUnavailableError(KeywordSearchError):
    """Not configured (ELASTICSEARCH_URL unset), unreachable, or timed out."""

    status_code = 503
    code = "keyword_search_unavailable"


class KeywordIndexMissingError(KeywordSearchError):
    """The node answered but the configured index does not exist (run scripts/index_chunks.py)."""

    status_code = 503
    code = "keyword_index_missing"


class KeywordIndexConfigError(RuntimeError):
    """Refused destructive operation or mapping drift. Scripts only, never a request."""


# --- Configuration -----------------------------------------------------------------------


def elasticsearch_url() -> str | None:
    """ELASTICSEARCH_URL from the environment, then .env; None when unset (optional)."""
    load_dotenv()
    url = os.environ.get(config.ELASTICSEARCH_URL_ENV, "").strip()
    return url or None


def elasticsearch_index() -> str:
    load_dotenv()
    return os.environ.get(config.ELASTICSEARCH_INDEX_ENV, "").strip() or config.ELASTICSEARCH_DEFAULT_INDEX


def check_index_name(name: str) -> None:
    """Guard for destructive operations: only indices we own by naming convention."""
    if not name.startswith(config.ELASTICSEARCH_INDEX_PREFIX):
        raise KeywordIndexConfigError(
            f"refusing to touch index {name!r}: Credence indices must start with {config.ELASTICSEARCH_INDEX_PREFIX!r}"
        )


# --- Index definition ------------------------------------------------------------------------

INDEX_SETTINGS: dict[str, Any] = {
    "number_of_shards": 1,  # one local node; BM25 statistics are per shard, so one shard = one consistent IDF
    "number_of_replicas": 0,  # nothing to replicate to; keeps the index green
}

_TEXT_FIELD: dict[str, Any] = {
    "type": "text",
    "analyzer": config.KEYWORD_ANALYZER,
    "fields": {"standard": {"type": "text", "analyzer": "standard"}},  # indexed, not queried in v1
}

INDEX_MAPPING: dict[str, Any] = {
    "dynamic": "strict",  # an unexpected field is an error, never a silently guessed type
    "properties": {
        "chunk_id": {"type": "keyword"},  # = PostgreSQL document_chunks.id = the ES _id
        "document_id": {"type": "keyword"},  # filter + tie-break
        "chunk_index": {"type": "integer"},  # tie-break: document order
        "text": _TEXT_FIELD,
        "headings": {"type": "text", "analyzer": config.KEYWORD_ANALYZER},  # heading path, outermost first
        "heading_path": {"type": "keyword"},  # same path joined with " › ", exact value for inspection
        "filename": {"type": "keyword"},
        "sha256": {"type": "keyword"},
        "chunker_version": {"type": "keyword"},
        "model_fingerprint": {"type": "keyword"},  # which embedding model's rows this came from (not used for ranking)
        "token_count": {"type": "integer"},
        "page_start": {"type": "integer"},
        "page_end": {"type": "integer"},
        "indexed_at": {"type": "date"},
    },
}


def mapping_fingerprint(settings: dict[str, Any] = INDEX_SETTINGS, mapping: dict[str, Any] = INDEX_MAPPING) -> str:
    """SHA-256 of the canonical JSON of settings + mapping (without _meta)."""
    body = {"settings": settings, "mappings": {k: v for k, v in mapping.items() if k != "_meta"}}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


MAPPING_FINGERPRINT: str = mapping_fingerprint()


def index_body() -> dict[str, Any]:
    """The create-index request: settings, mapping and our fingerprint in _meta."""
    return {
        "settings": {"index": dict(INDEX_SETTINGS)},
        "mappings": {**INDEX_MAPPING, "_meta": {"mapping_fingerprint": MAPPING_FINGERPRINT, "analyzer": config.KEYWORD_ANALYZER}},
    }


def stored_mapping_fingerprint(get_mapping_response: dict[str, Any], index: str) -> str | None:
    """Pull `_meta.mapping_fingerprint` out of a GET /<index>/_mapping answer."""
    return (get_mapping_response.get(index, {}).get("mappings", {}).get("_meta") or {}).get("mapping_fingerprint")


# --- Query -----------------------------------------------------------------------------------


def search_body(
    query: str, top_k: int, document_ids: list[uuid.UUID] | None, model_fingerprint: str | None = None
) -> dict[str, Any]:
    """The Query DSL for one keyword search.

    multi_match best_fields: each field is scored with BM25 separately and the
    best field's score wins (with headings weighted x2). The document filter is
    a `filter` clause: it narrows candidates without contributing to the score.
    Sorting by _score then (document_id, chunk_index) makes equal BM25 scores
    come back in a deterministic order, like the SQL search. `_source: false`
    because hits are hydrated from PostgreSQL. track_total_hits gives the exact
    number of matching chunks (ES otherwise stops counting at 10,000).
    `model_fingerprint` (hybrid search only) additionally filters to chunks of
    documents embedded by that model, so the keyword candidates come from the
    same documents the semantic search can see; /retrieval/keyword alone does
    not filter by vector space (BM25 does not care)."""
    bool_query: dict[str, Any] = {
        "must": [{"multi_match": {"query": query, "fields": list(config.KEYWORD_SEARCH_FIELDS), "type": "best_fields"}}],
    }
    filters: list[dict[str, Any]] = []
    if document_ids is not None:
        filters.append({"terms": {"document_id": [str(i) for i in document_ids]}})
    if model_fingerprint is not None:
        filters.append({"term": {"model_fingerprint": model_fingerprint}})
    if filters:
        bool_query["filter"] = filters
    return {
        "query": {"bool": bool_query},
        "size": top_k,
        "track_total_hits": True,
        "_source": False,
        "sort": [{"_score": "desc"}, {"document_id": "asc"}, {"chunk_index": "asc"}],
    }


def count_body(document_ids: list[uuid.UUID] | None) -> dict[str, Any]:
    if document_ids is None:
        return {"query": {"match_all": {}}}
    return {"query": {"terms": {"document_id": [str(i) for i in document_ids]}}}


# --- Client -------------------------------------------------------------------------------------


class SearchClient(Protocol):
    """The slice of `elasticsearch.Elasticsearch` this module uses (so tests can fake it)."""

    def info(self) -> Any: ...
    def search(self, *, index: str, body: dict[str, Any]) -> Any: ...
    def count(self, *, index: str, body: dict[str, Any]) -> Any: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class RankedId:
    chunk_id: uuid.UUID
    score: float


@dataclass(frozen=True)
class KeywordHits:
    total: int  # chunks matching the query (within the filter), before top_k
    ranked: list[RankedId]  # in Elasticsearch order


def _wrap(exc: Exception) -> KeywordSearchError:
    """Map client exceptions to our errors without importing the client at module import."""
    from elastic_transport import ConnectionError as EsConnectionError, ConnectionTimeout
    from elasticsearch import ApiError, NotFoundError

    if isinstance(exc, NotFoundError):
        return KeywordIndexMissingError("keyword index not found; start the outbox worker (python -m app.outbox run) and run backfill --all")
    if isinstance(exc, (EsConnectionError, ConnectionTimeout)):
        return KeywordSearchUnavailableError(f"elasticsearch unavailable: {exc.__class__.__name__}")
    if isinstance(exc, ApiError):
        return KeywordSearchError(f"elasticsearch error: {exc.__class__.__name__}")
    raise exc


class KeywordIndex:
    """One index on one client. `connect()` verifies the node but tolerates an
    unreachable one (degraded start: `version` stays None until `verify()` or a
    request succeeds); `search()` and `count()` translate client failures into
    KeywordSearchError subclasses, so an outage is a 503 per request."""

    def __init__(self, client: SearchClient, index: str, url: str | None = None) -> None:
        self.client = client
        self.index = index
        self.url = url
        self.version: str | None = None
        self.lucene_version: str | None = None
        self.degraded_reason: str | None = None  # set when connect() could not reach the node

    @classmethod
    def connect(cls, url: str, index: str, timeout: float = config.ELASTICSEARCH_REQUEST_TIMEOUT_SECONDS) -> "KeywordIndex":
        from elasticsearch import Elasticsearch

        client = Elasticsearch(url, request_timeout=timeout, max_retries=0, retry_on_timeout=False)
        me = cls(client, index, url)
        try:
            me.verify()
        except KeywordSearchUnavailableError as exc:
            # Node down or not yet up: start anyway. Ingestion never needs Elasticsearch (the outbox
            # worker indexes later) and /retrieval/keyword answers 503 until the node is back.
            log.warning("elasticsearch at %s is not reachable (%s); keyword search answers 503 until it is", url, exc)
            me.degraded_reason = str(exc)
        except KeywordSearchError:  # anything else on info() is a configuration problem: fail fast
            client.close()
            raise
        return me

    def verify(self) -> dict[str, Any]:
        try:
            info = dict(self.client.info())
        except Exception as exc:  # noqa: BLE001 - translated below
            raise _wrap(exc) from exc
        version = info.get("version", {})
        self.version = version.get("number")
        self.lucene_version = version.get("lucene_version")
        self.degraded_reason = None
        return info

    def close(self) -> None:
        self.client.close()

    def search(
        self, query: str, top_k: int, document_ids: list[uuid.UUID] | None, model_fingerprint: str | None = None
    ) -> KeywordHits:
        try:
            raw = self.client.search(index=self.index, body=search_body(query, top_k, document_ids, model_fingerprint))
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc
        hits = raw["hits"]
        total = hits["total"]["value"] if isinstance(hits["total"], dict) else int(hits["total"])
        ranked = [RankedId(uuid.UUID(h["_id"]), float(h["_score"])) for h in hits["hits"]]
        return KeywordHits(total=int(total), ranked=ranked)

    def count(self, document_ids: list[uuid.UUID] | None) -> int:
        try:
            return int(self.client.count(index=self.index, body=count_body(document_ids))["count"])
        except Exception as exc:  # noqa: BLE001
            raise _wrap(exc) from exc
