-- Persistent documents and their embedded chunks.
-- Applied by: python -m app.db migrate

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    sha256              CHAR(64) NOT NULL,          -- of the uploaded PDF bytes
    filename            TEXT,
    byte_size           INTEGER NOT NULL,
    page_count          INTEGER NOT NULL,
    chunk_count         INTEGER NOT NULL,
    chunking            JSONB NOT NULL,             -- {target_tokens, max_tokens, overlap_tokens}
    skipped_pages       JSONB NOT NULL,             -- [{page_number, reason, needs_ocr}, ...]
    ocr_flagged_pages   INTEGER[] NOT NULL,
    model_name          TEXT NOT NULL,
    model_revision      TEXT,                       -- pinned commit, only when verified
    model_fingerprint   CHAR(64) NOT NULL,          -- identifies the vector space
    embedding_dimension INTEGER NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT documents_sha256_key UNIQUE (sha256)  -- exact-duplicate prevention
);

CREATE TABLE document_chunks (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  INTEGER NOT NULL,                  -- 1-based, document order
    text         TEXT NOT NULL,
    token_count  INTEGER NOT NULL,                  -- model tokens, [CLS]/[SEP] included
    page_start   INTEGER NOT NULL,
    page_end     INTEGER NOT NULL,
    segments     JSONB NOT NULL,                    -- source/overlap/separator traceability
    headings     JSONB NOT NULL,                    -- heuristic heading path, outermost first
    embedding    VECTOR(384) NOT NULL,
    CONSTRAINT document_chunks_document_id_chunk_index_key UNIQUE (document_id, chunk_index)
);

-- Exact (sequential-scan) similarity search only for now; no HNSW/IVFFlat yet.
