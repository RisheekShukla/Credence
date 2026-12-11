"""Index the chunks stored in PostgreSQL into the Elasticsearch keyword index.

    python scripts/index_chunks.py                 # create the index if missing, (re)index every chunk
    python scripts/index_chunks.py --only-corpus   # only the eight synthetic corpus documents (by PDF sha256)
    python scripts/index_chunks.py --recreate      # delete and recreate the index first (clean, corpus statistics reset)

Idempotent: the Elasticsearch _id is the PostgreSQL chunk UUID, so running it
twice updates every document in place instead of duplicating it (the result
column says `created` the first time and `updated` afterwards).

What idempotence does NOT give you: a chunk deleted from PostgreSQL stays in
the index until the index is recreated. After indexing, the script compares
the ids in the index with the ids in PostgreSQL and reports the stale ones;
`--recreate` is the way to a clean index. The benchmark needs a clean,
corpus-only index (`--recreate --only-corpus`), because every indexed chunk
shapes BM25's corpus statistics even when a document filter keeps it out of
the results.

Safety: `--recreate` refuses an index whose name does not start with
`credence_` (app/config.py: ELASTICSEARCH_INDEX_PREFIX), so a learning index
on the same node can never be deleted by a mistyped ELASTICSEARCH_INDEX. An
existing index whose stored mapping fingerprint differs from the code's is
refused too, unless --recreate.

Bulk failures: `helpers.streaming_bulk(raise_on_error=False)` yields one
(ok, item) pair per document, so a single rejected document (for example a
value the strict mapping does not allow) is printed with its id and reason,
the rest still go in, and the exit status is 1.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.indexing import actions, bulk_index, ensure_index  # noqa: E402,F401  (ensure_index/actions re-exported for the tests)
from app.keyword_index import (  # noqa: E402
    MAPPING_FINGERPRINT,
    KeywordIndexConfigError,
    elasticsearch_index,
    elasticsearch_url,
)
from app.repository import all_chunk_ids, iter_index_rows  # noqa: E402


def index_chunks(conn, client, index: str, sha256s: list[str] | None, batch_size: int) -> dict[str, Any]:
    """Stream rows from PostgreSQL through the bulk helper. Returns counts and
    the per-item failures; never raises on an individual rejected document.
    (The outbox worker uses the same `bulk_index`, one document at a time and
    with no connection held; this script streams the whole table on purpose.)"""
    indexed_at = datetime.now(timezone.utc).isoformat()
    with conn.transaction():  # the server-side cursor lives inside a transaction
        rows = iter_index_rows(conn, sha256s, batch_size)
        result = bulk_index(client, index, actions(rows, index, indexed_at), batch_size)
    return {"counts": result.counts, "failures": result.failures}


def stale_ids(conn, client, index: str, sha256s: list[str] | None) -> tuple[set[str], set[str]]:
    """(in index but not in PostgreSQL, in PostgreSQL but not in index) within the scope."""
    from elasticsearch import helpers

    in_pg = {str(i) for i in all_chunk_ids(conn, sha256s)}
    query = {"match_all": {}} if sha256s is None else {"terms": {"sha256": sha256s}}
    in_es = {h["_id"] for h in helpers.scan(client, index=index, query={"query": query}, _source=False)}
    return in_es - in_pg, in_pg - in_es


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default=None, help=f"Elasticsearch URL (default: ${config.ELASTICSEARCH_URL_ENV} / .env)")
    parser.add_argument("--index", default=None, help=f"index name (default: ${config.ELASTICSEARCH_INDEX_ENV} or {config.ELASTICSEARCH_DEFAULT_INDEX})")
    parser.add_argument("--recreate", action="store_true", help="delete and recreate the index before indexing (refused for names outside credence_*)")
    parser.add_argument("--only-corpus", action="store_true", help="index only the eight synthetic corpus PDFs' documents, matched by sha256")
    parser.add_argument("--batch-size", type=int, default=config.KEYWORD_INDEX_BATCH_SIZE)
    args = parser.parse_args(argv)

    url = args.url or elasticsearch_url()
    if not url:
        print(f"error: {config.ELASTICSEARCH_URL_ENV} is not set (see .env.example)", file=sys.stderr)
        return 1
    index = args.index or elasticsearch_index()

    import psycopg
    from elasticsearch import Elasticsearch
    from psycopg.rows import dict_row

    from app.db import database_url

    sha256s: list[str] | None = None
    if args.only_corpus:
        from scripts.synthetic_corpus import local_corpus_sha256s

        sha256s = sorted(local_corpus_sha256s())

    client = Elasticsearch(url, request_timeout=30)
    try:
        info = client.info()
        print(f"elasticsearch {info['version']['number']} at {url}; index {index}; mapping fingerprint {MAPPING_FINGERPRINT[:12]}...")
        try:
            outcome = ensure_index(client, index, args.recreate)
        except KeywordIndexConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"index {outcome}")

        with psycopg.connect(database_url(), row_factory=dict_row) as conn:
            scope = f"{len(sha256s)} corpus documents (by sha256)" if sha256s is not None else "every document"
            print(f"indexing chunks of {scope} in batches of {args.batch_size}")
            result = index_chunks(conn, client, index, sha256s, args.batch_size)
            c = result["counts"]
            print(f"bulk result: created {c['created']}, updated {c['updated']}, failed {c['failed']}")
            for f in result["failures"]:
                print(f"  FAILED {f['id']}: HTTP {f['status']} {f['error']}", file=sys.stderr)
            extra, missing = stale_ids(conn, client, index, sha256s)
            total = int(client.count(index=index)["count"])
            print(f"index now holds {total} chunks in total; within scope: {len(extra)} stale (in index, not in PostgreSQL), {len(missing)} missing (in PostgreSQL, not in index)")
            if extra:
                print("  stale ids are never removed by indexing; re-run with --recreate for a clean index", file=sys.stderr)
        return 1 if c["failed"] or missing else 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
