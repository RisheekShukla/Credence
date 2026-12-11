-- Transactional outbox: "this document must be (re)indexed in Elasticsearch".
-- One row per ingested document, written in the SAME transaction as the
-- document and its chunks (app/repository.py: insert_document_with_chunks), so
-- a stored document can never silently miss its indexing. A separate polling
-- worker (python -m app.outbox run) turns rows into bulk requests.
--
-- Lifecycle: pending -> processing (claimed, leased) -> done
--                                                   -> pending again (retryable error, later available_at)
--                                                   -> failed (attempts exhausted or a permanent rejection)
-- A processing row whose lease expired is claimable again (crashed worker).
--
-- No foreign key to documents on purpose: done/failed rows are history that
-- outlives a deleted document, and a future delete_document event must too.

CREATE TABLE index_outbox (
    id               BIGSERIAL PRIMARY KEY,                      -- creation order = processing order
    document_id      UUID NOT NULL,
    event_type       TEXT NOT NULL CHECK (event_type IN ('index_document')),
    status           TEXT NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending', 'processing', 'done', 'failed')),
    attempts         INTEGER NOT NULL DEFAULT 0,                 -- incremented when claimed, so a crash counts
    available_at     TIMESTAMPTZ NOT NULL DEFAULT now(),         -- earliest next claim (exponential backoff)
    lease_expires_at TIMESTAMPTZ,                                -- set while processing
    claimed_by       TEXT,                                       -- worker id, for logs and status
    claim_token      UUID,                                       -- new on every claim; guards every outcome update
    last_error       TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    processed_at     TIMESTAMPTZ
);

-- What the claim query scans.
CREATE INDEX index_outbox_claim_idx ON index_outbox (available_at, id) WHERE status = 'pending';
CREATE INDEX index_outbox_lease_idx ON index_outbox (lease_expires_at) WHERE status = 'processing';

-- At most one open (pending or processing) event per document; backfill and
-- retry rely on it (ON CONFLICT ... DO NOTHING).
CREATE UNIQUE INDEX index_outbox_open_document_key ON index_outbox (document_id)
    WHERE status IN ('pending', 'processing');
