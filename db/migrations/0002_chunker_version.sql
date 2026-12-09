-- Record which chunking algorithm produced a document's chunks.
-- Every row that exists before this migration was chunked by version 1
-- (title-only chunks); app/config.py: CHUNKER_VERSION is written from now on.

ALTER TABLE documents ADD COLUMN chunker_version TEXT NOT NULL DEFAULT '1';
