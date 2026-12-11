"""Putting stored chunks into the Elasticsearch keyword index: index creation
from the code's definition, one bulk action per chunk, and the bulk run itself.

Shared by scripts/index_chunks.py (manual, streams the whole table) and
app/outbox_worker.py (one document per outbox event). Both are idempotent:
the Elasticsearch _id is the PostgreSQL chunk UUID, so indexing a chunk again
overwrites it in place (`updated`) instead of duplicating it.

Nothing here touches PostgreSQL: the caller loads the rows first and releases
its connection, then calls `bulk_index` with no transaction open.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from app.keyword_index import (
    MAPPING_FINGERPRINT,
    KeywordIndexConfigError,
    check_index_name,
    index_body,
    stored_mapping_fingerprint,
)
from app.repository import IndexRow


def ensure_index(client, index: str, recreate: bool) -> str:
    """Create the index from the code's definition, or verify an existing one
    carries the same mapping fingerprint. Returns 'created' / 'kept' / 'recreated'.
    Refuses (before anything else) an index name outside the credence_ prefix."""
    check_index_name(index)
    exists = client.indices.exists(index=index)
    if exists and recreate:
        client.indices.delete(index=index)
        exists = False
        outcome = "recreated"
    else:
        outcome = "kept" if exists else "created"
    if exists:
        stored = stored_mapping_fingerprint(dict(client.indices.get_mapping(index=index)), index)
        if stored != MAPPING_FINGERPRINT:
            raise KeywordIndexConfigError(
                f"index {index!r} was created from another mapping (stored fingerprint {stored}, code {MAPPING_FINGERPRINT[:12]}...); "
                "re-run with --recreate to rebuild it"
            )
        return outcome
    body = index_body()
    client.indices.create(index=index, settings=body["settings"], mappings=body["mappings"])
    return outcome


def actions(rows: Iterable[IndexRow], index: str, indexed_at: str) -> Iterable[dict[str, Any]]:
    for r in rows:
        yield {
            "_op_type": "index",  # index = create or overwrite; the _id makes it idempotent
            "_index": index,
            "_id": str(r.chunk_id),
            "_source": {
                "chunk_id": str(r.chunk_id),
                "document_id": str(r.document_id),
                "chunk_index": r.chunk_index,
                "text": r.text,
                "headings": r.headings,
                "heading_path": " › ".join(r.headings),
                "filename": r.filename,
                "sha256": r.sha256,
                "chunker_version": r.chunker_version,
                "model_fingerprint": r.model_fingerprint,
                "token_count": r.token_count,
                "page_start": r.page_start,
                "page_end": r.page_end,
                "indexed_at": indexed_at,
            },
        }


@dataclass
class BulkResult:
    created: int = 0
    updated: int = 0
    failed: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)  # {id, status, error} per rejected item

    @property
    def counts(self) -> dict[str, int]:
        return {"created": self.created, "updated": self.updated, "failed": self.failed}

    @property
    def indexed(self) -> int:
        return self.created + self.updated


def bulk_index(client, index: str, bulk_actions: Iterable[dict[str, Any]], batch_size: int) -> BulkResult:
    """Run the actions through `streaming_bulk(raise_on_error=False)`: one
    (ok, item) pair per document, so a single rejected document is recorded
    with its id and reason while the rest still go in. Transport failures
    (node unreachable, timeout) still raise. Refreshes the index afterwards so
    the writes are searchable now, not after the 1 s refresh interval."""
    from elasticsearch import helpers

    result = BulkResult()
    for ok, item in helpers.streaming_bulk(client, bulk_actions, chunk_size=batch_size, raise_on_error=False):
        op = item["index"]
        if ok and op.get("result") == "created":
            result.created += 1
        elif ok:
            result.updated += 1
        else:
            result.failed += 1
            result.failures.append({"id": op.get("_id"), "status": op.get("status"), "error": op.get("error")})
    client.indices.refresh(index=index)
    return result
