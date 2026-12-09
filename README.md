# Credence Document Service

The ingestion half of Credence, an intelligent loan-processing assistant (a learning project on fictional lending policies and synthetic documents). A FastAPI service that extracts text from PDFs with PyMuPDF, chunks it with full source traceability (by characters or by embedding-model tokens), embeds the chunks with a local BAAI/bge-small-en-v1.5 model and stores documents, chunks and vectors in PostgreSQL + pgvector.

Milestones so far: 1 upload validation and extraction; 2 structure-aware chunking; 3A local embedding model; 3B token-aware chunking; 3C embedding endpoints with a one-at-a-time inference gate; 4 PostgreSQL + pgvector persistence with persistent document/chunk IDs and exact-duplicate detection; 5 exact cosine retrieval with a synthetic evaluation corpus. No OCR, ANN index, hybrid search, reranking or LLM calls yet.

## Setup

Requires Python 3.10+ and Docker (for PostgreSQL).

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements-dev.txt   # runtime + test deps
# or, runtime only:
pip install -r requirements.txt
```

### Database

```bash
cp .env.example .env            # then change POSTGRES_PASSWORD (and the two URLs to match)
docker compose up -d            # pgvector/pgvector:pg17, port 5432 bound to 127.0.0.1 only
python -m app.db migrate        # applies db/migrations/*.sql not yet applied
```

`.env` is git-ignored and holds the only copy of the password; `docker compose` reads the `POSTGRES_*` variables, the app and the migrate command read `DATABASE_URL` (environment first, then `.env`). The container creates two databases on first start: `credence` (development) and `credence_test` (used by `pytest -m db`). Inspect with `docker compose exec db psql -U credence -d credence`.

## Run

```bash
uvicorn app.main:app --reload        # one worker: the model lives in this process
```

Startup loads and verifies the embedding model (about 8 s cold, ~540 MB RSS, downloading ~134 MB on first ever run), then opens the connection pool and checks that pgvector is installed and the schema is at the version the code expects. If any of that fails the server **does not start**: a half-working service would hide a misconfiguration.

Interactive docs: http://127.0.0.1:8000/docs

```bash
curl -F "file=@sample.pdf;type=application/pdf" http://127.0.0.1:8000/documents/extract
```

## Test

```bash
pytest              # offline: no model download, no database, torch is never imported
pytest -m model     # real-model tests for BAAI/bge-small-en-v1.5 (downloads ~134 MB the first time)
pytest -m db        # persistence + retrieval tests against credence_test (needs docker compose up -d and TEST_DATABASE_URL)
pytest -m model_db -s   # real model + test database: ingests the synthetic corpus, prints the retrieval smoke report
```

The tests build their PDFs in memory with PyMuPDF, so the repo has no binary fixtures. Database tests truncate every table before each test, so they refuse to run unless `TEST_DATABASE_URL` names a database ending in `_test`; they skip (with the reason) when it is unset or unreachable.

## API

### `POST /documents/extract`

The request is `multipart/form-data` with one field, `file`, holding a PDF of at most 10 MB.

`200 OK`:

```json
{
  "filename": "report.pdf",
  "page_count": 2,
  "pages": [
    { "page_number": 1, "text": "Chapter 1", "needs_ocr": false },
    { "page_number": 2, "text": "", "needs_ocr": true }
  ]
}
```

Pages are always returned in document order, with `page_number` counting from 1.

All errors use the same shape: `{"error": {"code": "...", "message": "..."}}`

| Status | `code`                  | When                                                         |
|--------|-------------------------|--------------------------------------------------------------|
| 400    | `empty_file`            | Upload has zero bytes                                        |
| 413    | `file_too_large`        | File is over 10 MB, or the request body is over the limit while it streams in |
| 415    | `unsupported_file_type` | Declared type isn't a PDF type, or the file has no `%PDF-` header |
| 422    | `corrupted_pdf`         | PyMuPDF can't open or read the file, or the file has no pages |
| 422    | `encrypted_pdf`         | A password is needed to open the file                        |
| 422    | (FastAPI default)       | The `file` field is missing                                  |

### `POST /documents/chunk`

Same upload and validation rules as `/documents/extract`. Optional query parameters:

| Parameter        | Default | Mode   | Rule                                                   |
|------------------|---------|--------|--------------------------------------------------------|
| `chunk_by`       | `chars` | —      | `chars` or `tokens`                                    |
| `max_chars`      | 1500    | chars  | 50–20000; hard limit per chunk, overlap included       |
| `overlap_chars`  | 200     | chars  | 0 to `max_chars // 2`                                  |
| `target_tokens`  | 400     | tokens | ≥ 8; preferred size, not a minimum                     |
| `max_tokens`     | 480     | tokens | ≥ `target_tokens`, ≤ the model limit (512)             |
| `overlap_tokens` | 50      | tokens | 0 to `target_tokens // 2`; counted inside the budget   |

Invalid values return `422` with code `invalid_chunking_config`. The response's `config` echoes the parameters of the mode that was used (`{max_chars, overlap_chars}` or `{target_tokens, max_tokens, overlap_tokens}`); in token mode every chunk also carries `token_count`, otherwise it is `null`.

**Token mode** (`chunk_by=tokens`) sizes chunks in the embedding model's own tokens, special tokens included, so every chunk is guaranteed to fit the model. It tokenizes each line with the model's tokenizer (`app/embedding.py: shared_tokenizer`, loaded once, no torch), maps each token back to its page offsets, and ends a chunk at the first sentence end at or past `target_tokens` (up to `max_tokens`), else the last sentence end in the back half before the target, else a line end, else a word boundary, else a hard cut. A new heading always ends a chunk. Overlap repeats the previous chunk's last `overlap_tokens` tokens, starting on a word boundary. Every assembled chunk is **recounted whole**; if the recount exceeds `max_tokens` the cut is moved back and the chunk recounted again. Nothing is ever truncated. If the model files cannot be loaded, the endpoint returns `503 embedding_model_unavailable`.

```json
{
  "filename": "policy.pdf",
  "page_count": 3,
  "config": { "max_chars": 1500, "overlap_chars": 200 },
  "chunks": [
    {
      "chunk_id": "c0001",
      "index": 1,
      "text": "Refund Policy\nRefunds are allowed...",
      "page_start": 1,
      "page_end": 2,
      "segments": [
        { "kind": "source", "role": "body", "page_number": 1, "start": 0, "end": 13, "chunk_start": 0, "chunk_end": 13 },
        { "kind": "separator", "text": "\n", "chunk_start": 13, "chunk_end": 14 },
        { "kind": "source", "role": "body", "page_number": 1, "start": 14, "end": 40, "chunk_start": 14, "chunk_end": 40 }
      ],
      "heuristic_headings": [
        { "text": "Refund Policy", "level": 1, "page_number": 1, "start": 0, "end": 13, "method": "font_size" }
      ]
    }
  ],
  "skipped_pages": [ { "page_number": 3, "reason": "no_extractable_text", "needs_ocr": true } ],
  "ocr_flagged_pages": []
}
```

#### Chunking guarantees (checked on every request by `verify_chunks`)

- `len(chunk.text) <= max_chars`, overlap and separators included.
- `chunk.text` is exactly its segments joined in order.
- Every `source` segment matches `pages[page_number].text[start:end]` from `/documents/extract`. This includes `overlap` segments.
- `separator` segments (`" "` or `"\n"`) are the only text inserted during assembly.
- Every non-whitespace character of every page appears in exactly one `body` segment. Nothing is lost.
- Overlap is a leading prefix that repeats the previous chunk's trailing text exactly, and never crosses into a new heading section.
- Identical input gives identical output; IDs are `c0001`, `c0002`, … in page order.
- Every page with no extractable text is listed in `skipped_pages`.
- In token mode, `token_count` equals a fresh `tokenizer.count(chunk.text)` and is `<= max_tokens`.

If an internal bug ever breaks one of these, the request fails with 500 instead of returning bad chunks.

#### Headings are best-effort

A line counts as a heading only if its font is at least 1.2× the document's most common font size, it's at most 120 characters, and it contains a letter or digit. Headings are never inferred from text patterns. `heuristic_headings` may be wrong or incomplete, and is empty when nothing qualifies.

#### Sections and heading-only sections (chunker version 2)

Every detected heading starts a section, and a chunk never spans two sections. A section that contains nothing but headings is **merged into the section that follows it when that section is nested under it** (its heading path extends the heading-only one): a document title followed directly by "1.1 …" opens the first chunk of 1.1 instead of becoming a 15–20-token chunk of its own. Chains fold the same way (Part › Chapter › 1.1). A heading-only section followed by a sibling or an outer heading, or ending the document, stays a chunk of its own, so unrelated sections are never merged. The merged title keeps its own source offsets; every guarantee above is unchanged. This applies to both sizing modes. `app/config.py: CHUNKER_VERSION` names the algorithm (`"1"`: no merge, `"2"`: merge) and is stored with every ingested document; see the retrieval comparison in `benchmarks/retrieval/` for the measured effect.

### `POST /documents/embed`

Same upload rules as `/documents/extract`, always token-chunked (`target_tokens`, `max_tokens`, `overlap_tokens` as above; `chunk_by` is not a parameter here). Extracts, chunks with the loaded model's own tokenizer, embeds every chunk and returns the chunks exactly as `/documents/chunk?chunk_by=tokens` would, each with an `embedding` (384 full-precision floats, unit length), plus a `model` block saying which model produced them:

```json
{
  "filename": "policy.pdf", "page_count": 2,
  "config": {"target_tokens": 400, "max_tokens": 480, "overlap_tokens": 50},
  "model": {"name": "BAAI/bge-small-en-v1.5", "revision": "5c38ec7c…", "revision_verified": true,
            "fingerprint": "e854dc44…", "dimension": 384},
  "chunks": [{"chunk_id": "c0001", "index": 1, "text": "…", "token_count": 474, "page_start": 1, "page_end": 1,
              "segments": [...], "heuristic_headings": [...], "embedding": [0.0213, -0.0871, "…382 more"]}],
  "skipped_pages": [], "ocr_flagged_pages": []
}
```

A PDF with no extractable text returns `200` with `chunks: []`. About 300 chunks make a ~1.2 MB response and take on the order of a minute on a laptop CPU; whole-document embedding is synchronous for now.

### `POST /embeddings/query`

JSON body `{"query": "..."}` (at most 10,000 characters). The server prepends the BGE retrieval instruction, so the returned `token_count` is the whole model input. Errors: `422 empty_query`, `422 query_too_long` (message gives the count and the 512 limit).

```json
{"query": "What income proof must a self-employed applicant provide?", "token_count": 21,
 "model": {"name": "BAAI/bge-small-en-v1.5", "...": "..."}, "embedding": ["384 floats"]}
```

### `GET /embeddings/model`

Model identity (name, source, verified revision, fingerprint, dimension, limits, pooling, instruction, library versions, no file paths), the two token budgets (`passage_content_budget` 510, `query_content_budget` 502), batch size, chunking defaults, and live inference counters (`active`, `waiting`).

### Embedding errors

| Status | `code` | When |
|---|---|---|
| 422 | `empty_query` / `query_too_long` | Bad query text |
| 503 | `inference_queue_full` | 1 request computing and `INFERENCE_MAX_WAITING` (8) already waiting. `Retry-After: 1` |
| 503 | `inference_queue_timeout` | Waited longer than `INFERENCE_WAIT_TIMEOUT_SECONDS` (30) for the slot |
| 500 | `embedding_input_invariant_violated`, `tokenizer_parity_violation`, `embedding_output_invalid`, `embedding_inference_failed` | A bug, not bad input: a chunk over the limit, the model saw different tokens than we counted, wrong vector shape/norm, or torch failed. Details are logged server-side, not returned. |

### Concurrency model

- The model is loaded **once** in the FastAPI lifespan and shared; run **one Uvicorn worker**.
- Inference runs in a worker thread, never on the event loop, through `app/inference.py: InferenceGate`: **exactly one** forward pass at a time, a bounded line of waiters, and a wait timeout. `max_waiting=0` still allows inference when the model is idle; it only forbids queueing.
- Acquire, compute and release all happen **in the worker thread**. If a client disconnects and asyncio cancels the request, the thread still finishes and releases the slot itself, so a cancelled request can never free a slot that inference still holds. (Tested with real coroutine cancellation.)
- **The gate bounds inference only.** Upload parsing, PDF extraction and chunking run before it, in parallel threadpool threads, and are not limited by it. In particular two concurrent `/documents/embed` uploads still reach PyMuPDF concurrently, the same exposure as `/documents/chunk` today (the PyMuPDF concurrency fix remains deferred; use sequential uploads in development).
- The model's own internal lock remains as a second line of defence.

## Persistence

### `POST /documents/ingest`

Same upload and `target_tokens` / `max_tokens` / `overlap_tokens` parameters as `/documents/embed`. Runs the identical extract → token-chunk → embed pipeline, then stores the document and all of its chunks (text, token count, pages, segments, headings, 384-float vector) in **one transaction**. The response is the stored document without vectors:

```json
{"document_id": "160731ac-…", "created": true, "note": null, "sha256": "cb9b44af…", "filename": "lending_policy.pdf",
 "byte_size": 2759, "page_count": 2, "chunk_count": 3,
 "config": {"target_tokens": 400, "max_tokens": 480, "overlap_tokens": 50}, "chunker_version": "2",
 "model": {"name": "BAAI/bge-small-en-v1.5", "revision": "5c38ec7c…", "fingerprint": "e854dc44…", "dimension": 384},
 "skipped_pages": [], "ocr_flagged_pages": [], "created_at": "2026-12-06T11:13:43Z"}
```

**Duplicates.** The SHA-256 of the uploaded bytes is `UNIQUE` in `documents`. Before any extraction or inference the service looks the hash up; if the PDF is already stored it answers `200` with `created: false`, the stored document (stored config, chunker version and model, not the current ones) and a `note` that says the existing document was returned unchanged and whether the requested chunking config, the running chunker version or the loaded model differ from the stored ones. A changed chunking algorithm therefore never re-chunks a stored PDF by itself: delete the document first (`scripts/synthetic_corpus.py reset` does this for the synthetic corpus). Detection is byte-exact: the same content re-saved with a different PDF `/ID` or metadata is a new document. If two uploads of the same file race past the pre-check, the loser's `INSERT` hits the constraint, its transaction rolls back, and it returns the winner's row with `created: false` (the duplicate computation is discarded). Only that constraint is treated as a duplicate; any other database error is a 5xx.

**Connections.** A pooled connection (`psycopg_pool`, 1–4 connections) is borrowed twice per ingest and for milliseconds each time: once for the hash lookup, once for the write transaction, which starts only after embedding has finished. Nothing is held during extraction, chunking or inference.

### `GET /documents`, `GET /documents/{document_id}`

List stored documents newest first (`limit` ≤ 200, `offset`), or one document with its chunks in order; `?include_embeddings=true` adds each chunk's vector. Unknown id → `404 document_not_found`.

### Schema (`db/migrations/`)

`documents(id UUID, sha256 UNIQUE, filename, byte_size, page_count, chunk_count, chunking JSONB, chunker_version TEXT, skipped_pages JSONB, ocr_flagged_pages INTEGER[], model_name, model_revision, model_fingerprint, embedding_dimension, created_at)` and `document_chunks(id UUID, document_id → documents ON DELETE CASCADE, chunk_index, text, token_count, page_start, page_end, segments JSONB, headings JSONB, embedding VECTOR(384), UNIQUE(document_id, chunk_index))`. Model identity is stored per document: all of a document's chunks were embedded in one pass by one model, and later retrieval filters by `model_fingerprint` so vectors from different models are never compared. `chunker_version` (migration `0002`, default `'1'` for rows that predate it) records which chunking algorithm produced the chunks, because the config triple alone cannot tell a stale ingest from a fresh one. No ANN index yet (exact search only); `schema_migrations` records applied versions and the app refuses to start on a version mismatch.

### Database errors

| Status | `code` | When |
|---|---|---|
| 503 | `database_unavailable` | No database configured, pool exhausted, or a connection failed. `Retry-After: 1`. The response never includes connection details. |
| 500 | `database_error` | Any other database failure; detail stays server-side. |
| 404 | `document_not_found` | Unknown document id. |

## Retrieval

### `POST /retrieval/search`

```json
{"query": "What documents must a self-employed applicant provide to prove income?", "top_k": 3, "document_ids": null}
```

`top_k` 1–50 (default 5). `document_ids` restricts the search to those documents; omit or `null` to search everything. An **empty list is rejected** (422) rather than silently searching the whole corpus; ids that do not exist → `422 unknown_document_ids` naming them.

The query is embedded exactly as in `/embeddings/query` (same model, BGE instruction, inference gate, 502-token budget) **with no database connection held**. Then one short, read-only `REPEATABLE READ` transaction runs three statements on a single snapshot: the id check, the corpus counts, and the ranked search:

```sql
SELECT c.id, c.document_id, c.chunk_index, c.text, c.token_count, c.page_start, c.page_end,
       c.segments, c.headings, d.filename, d.sha256, d.created_at,
       1 - (c.embedding <=> %(query)s) AS score,          -- cosine similarity
       count(*) OVER ()               AS candidate_chunks -- rows that competed, before LIMIT
FROM document_chunks c JOIN documents d ON d.id = c.document_id
WHERE d.model_fingerprint = %(fingerprint)s                       -- only the loaded model's vector space
  AND (%(ids)s::uuid[] IS NULL OR d.id = ANY(%(ids)s::uuid[]))    -- optional document filter
ORDER BY c.embedding <=> %(query)s, c.document_id, c.chunk_index  -- ties broken deterministically
LIMIT %(top_k)s;
```

This is an **exact** scan: with no vector index Postgres computes the distance for every candidate chunk and sorts. Fine for thousands of chunks; ANN indexes are deferred until measurements say otherwise.

Response: `query`, `query_token_count`, `model`, `top_k`, `document_ids`, a `corpus` block (`compatible_documents` embedded by the loaded model, `incompatible_documents` embedded by another model and never compared, `candidate_chunks`), and `results`, each with `rank`, `score`, persistent `chunk_id` / `document_id`, `index`, `text`, `token_count`, `page_start` / `page_end`, `heuristic_headings`, `segments` and `document` (`filename`, `sha256`, `created_at`).

**No similarity threshold is applied.** An irrelevant query still returns `top_k` hits; on the synthetic corpus their top scores were 0.41–0.57 against 0.68–0.89 for relevant hits, but that gap is an observation, not a guarantee. The threshold will be calibrated with the evaluation data below. Use the `corpus` block to tell "nothing stored" / "stored by another model" / "filtered out" apart from "stored but dissimilar".

Errors: `422 empty_query` / `query_too_long` / `unknown_document_ids` / validation; `503 inference_queue_*` or `database_unavailable`.

### Retrieval Playground (`/playground`)

A disposable, local-only developer page (plain HTML/CSS/JS in `app/static/playground/`, served by `app/playground.py`, hidden from the OpenAPI schema) for exploring search results without reading raw JSON. **Access**: every path under `/playground` answers 404 unless the TCP peer is the loopback interface (`LoopbackOnly` middleware; verified from a LAN address). Hiding from OpenAPI is not access control. Do not expose the service through a reverse proxy, which would make every client look local. **Rendering**: all API data (chunk text, headings, filenames, metadata) is inserted with `textContent`, never as HTML; verified with a PDF containing `<script>` and `onerror` payloads, and enforced by a test that forbids HTML-interpreting sinks in the script. It only calls the public endpoints: `GET /embeddings/model`, `GET /documents`, `POST /retrieval/search`, plus `GET /playground/eval-queries`, which serves `data/synthetic/eval/queries.json` as presets. Pick a labelled query to see its expected sections next to the actual hits; set Top-K and an optional document filter; the **similarity threshold slider is applied in the browser only** (rejected chunks stay visible but muted, no request is made and the API has no threshold). Each card shows rank, score bar, full chunk text, headings, pages, token count, chunk id, source segments and raw JSON. Results are rendered from a list of "runs" so later strategies (hybrid, RRF, reranking) can be compared side by side with their own latency and scores.

### Synthetic corpus and labelled queries

`data/synthetic/corpus/*.txt` is a fictional eight-part "Credence Lending Policy Manual" (eligibility, income verification, rates and fees, debt burden, collateral, KYC, collections, hardship) with unique numbered section headings and deliberately shared vocabulary between parts. `python scripts/synthetic_corpus.py build` renders them to `data/synthetic/corpus/pdf/` **byte-deterministically** (fixed `/ID`, no timestamps), so `python scripts/synthetic_corpus.py ingest` can be re-run safely: the server's SHA-256 check answers `created: false` instead of storing duplicates. The flip side is that a new chunking algorithm never re-chunks the stored corpus by itself. `python scripts/synthetic_corpus.py reset` finds the stored rows by the SHA-256 of the eight local PDFs (never by name or id), lists them, and deletes nothing; `reset --delete` removes exactly those eight documents and their chunks in one transaction, and refuses if fewer than eight are stored. Other documents in the database are never touched.

`data/synthetic/eval/queries.json` holds 36 labelled queries (18 direct, 6 paraphrase, 4 multi-section, 4 hard-negative, 4 out-of-corpus). Relevance is labelled as `{document, section heading}` pairs, so labels survive re-chunking. `pytest -m model_db -s` ingests the corpus into the test database and prints the rank of the first relevant hit per query; it asserts structure only, never a score.

### Retrieval evaluation runner

```bash
uvicorn app.main:app                                   # in one terminal
python scripts/evaluate_retrieval.py --label baseline  # writes benchmarks/retrieval/baseline/{results.json,report.md}
```

Through the HTTP API: ingests the eight corpus PDFs (idempotent), **verifies** that the stored documents carry the intended chunking config, the current `CHUNKER_VERSION` and the loaded model's fingerprint (aborts otherwise, pointing at `reset`), isolates the corpus by passing exactly those `document_ids` to every search and asserting `compatible_documents == 8`, sends **one top-50 request per query** and slices it for K ∈ {1, 3, 5, 10, 20, 50}, then runs a separate top-5 pass for latency reference only.

Metric definitions (`app/retrieval_eval.py`): a hit **matches** a label when it is from the label's document and the section heading is a detected heading of the chunk or a whole line of its text (never a bare substring). **Hit Rate@K**: any relevant hit in the top K. **Section-level Recall@K**: distinct labelled sections covered ÷ labelled sections (two chunks of one section cover it once). **Chunk-level Precision@K**: relevant hits ÷ K, fixed denominator; fewer than K returned means the missing positions count as non-relevant. **MRR@K**: 1 ÷ first relevant rank if ≤ K. Reported per query type and over all in-corpus queries; out-of-corpus queries have no labels and are reported as score distributions only.

The threshold analysis is **diagnostic**: it uses ground-truth labels the production system never has and is not a decision rule. Four separate views per threshold: query-level acceptance of the highest score (in-corpus vs out-of-corpus = false acceptance), relevant evidence retained vs lost (best relevant hit above/below t), section recall@5 after filtering, and irrelevant top-5 chunks accepted. Latency is the top-50 request's client wall clock (median, p95); K-sliced metrics have no latency of their own.

`results.json` records git commit and uncommitted files, model identity, the stored chunking config and chunker version, the queries file hash, each corpus PDF's SHA-256 and document id, and per-query hits with their match decisions, so every metric can be recomputed without inference. The committed runs live in `benchmarks/retrieval/`; earlier runs are never modified.

```bash
python scripts/compare_retrieval.py baseline-2026-12-09 title-merge-2026-12-09
```

compares two runs: it **refuses** unless corpus hash, queries hash, model fingerprint and the evaluation configuration (K values, top_k, threshold grid, intended chunking) are identical, so only the code commit and the chunking algorithm may differ. It writes `comparison-vs-<before>.{json,md}` into the later run's folder: metric deltas per query type, latency deltas, chunk counts per document, title-only chunks among the hits, a per-query table (first relevant rank, section recall@5, chunk precision@5, top-1 score, verdict improved / regressed / mixed / unchanged) and the failure sets (fixed, new, persisting).

## Embeddings (library)

`app/embedding.py` runs [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) locally on the CPU and returns 384-dimensional `float32` unit vectors.

```bash
python scripts/demo_similarity.py          # a query vs a relevant and an unrelated passage
python scripts/benchmark_embedding.py      # load time, memory and latency on this machine
```

```python
from app.embedding import EmbeddingModel

model = EmbeddingModel.load()                     # pinned revision from the HF cache
docs = model.embed_documents(["Refunds are allowed within thirty days."])
query = model.embed_query("How long do I have to get a refund?")
score = float(docs.vectors[0] @ query.vectors[0])  # vectors are unit length, so this is the cosine
```

- **Model identity.** The model is pinned to commit `5c38ec7c…`. Only the 10 files it needs are downloaded, and a SHA-256 fingerprint of them is checked on every load. Each file's hash was checked against Hugging Face's published metadata for that commit. A local directory (`EMBEDDING_MODEL_PATH`) is reported as that revision only when its fingerprint matches; otherwise `revision` is `null`. `trust_remote_code` is always off.
- **Inputs are never truncated.** The hard limit is 512 tokens per input, counting `[CLS]` and `[SEP]` and, for queries, the 8-token instruction `Represent this sentence for searching relevant passages: `. Passages get no instruction. Over-limit input is rejected before inference. The library would otherwise cut it to 512 tokens without warning. For each batch, the real input length the model receives is compared with our own count, and any mismatch is an error.
- **Errors carry HTTP codes.** An oversized or empty query maps to 422. An oversized or empty passage means the chunker broke its own rule, so it maps to 500.
- **Same tokenizer, separate instance.** `app/tokenization.py` loads the model's own `tokenizer.json` without torch; token-aware chunking uses it through `shared_tokenizer()`. On load, its full pipeline configuration and token IDs for a set of test strings must match the model's own preprocessing, or the model refuses to start.
- **Two budgets.** `ModelTokenizer.content_budget` (510) is the most tokens a *passage* may contribute. Queries get the instruction prepended, which costs 8 tokens, so `EmbeddingModel.query_content_budget` is 502. The enforced limit is the same 512 total in both cases.
- **Output checks.** Every result is checked for shape `(n, 384)`, `float32`, finite values and unit length. Inference calls are serialized by a lock.

## Design notes

### Size limit

The limit is enforced at two points:

1. **`app/limits.py` (ASGI middleware).** It rejects a request whose `Content-Length` is over the limit before any of the body is read. It also counts body bytes as they arrive, so chunked uploads and false `Content-Length` values are cut off mid-stream. This matters because Starlette writes multipart uploads to a temp file before the route handler runs.
2. **`app/upload.py`.** It reads the file in 1 MB chunks and stops at exactly 10 MB of file content. The middleware allows 64 KB on top of 10 MB for multipart framing.

### PDF validation

The client chooses the declared content type, so that check only rejects uploads that are clearly not PDFs (such as `text/plain`). The real check is the `%PDF-` signature in the first 1024 bytes. PyMuPDF then has to open the file, find at least one page and need no password.

### `needs_ocr`

This is a rough hint, not a final decision. A page is flagged when:

- it has no selectable text, **or**
- it has fewer than 20 non-whitespace characters **and** images cover at least 50% of it.

So a short heading page like "Chapter 1" is not flagged, while a blank page or an image-only scan is. The thresholds are in `app/config.py`. Two cases it misses: scanned pages with a hidden OCR text layer, and text whose fonts don't map to Unicode, which comes out as unreadable characters.

## Layout

```
app/
  config.py      limits and thresholds
  errors.py      domain exceptions -> JSON error responses
  limits.py      streaming request-body size limit (ASGI middleware)
  upload.py      content-type check, bounded read, PDF signature check
  extraction.py  PyMuPDF: open/validate, per-page text, needs_ocr, layout hints
  chunking.py    structure-aware chunking (by chars or by model tokens) + invariant verification (pure)
  tokenization.py  model tokenizer: exact token counts and offsets (no torch)
  embedding.py   local embedding model: identity, limits, inference, output checks
  inference.py   InferenceGate: one forward pass at a time, bounded waiting line, timeout
  db.py          DATABASE_URL/.env loading, connection pool, startup schema check, `python -m app.db migrate`
  repository.py  plain-SQL reads/writes for documents and chunks (one transaction per ingest); exact cosine search
  schemas.py     Pydantic request/response models
  api.py         /documents/{extract,chunk,embed,ingest}, GET /documents[/{id}], /embeddings/{query,model}, /retrieval/search
  playground.py  /playground developer page (static HTML/CSS/JS in app/static/playground/, hidden from the schema)
  retrieval_eval.py  pure evaluation metrics (matching, Hit/Recall/Precision/MRR@K, threshold views, latency, report)
  main.py        app factory (lifespan loads the model once, opens the pool) + `app` entrypoint
db/migrations/   numbered SQL migrations (0001_initial.sql)
docker-compose.yml, docker/initdb/   local pgvector/pgvector:pg17 on 127.0.0.1:5432; creates credence + credence_test
.env.example     template for the git-ignored .env (password, DATABASE_URL, TEST_DATABASE_URL)
tests/
  pdf_builders.py  in-memory PDF builders
  conftest.py      TestClient fixture (no DB) and the db fixtures (migrated, truncated *_test database)
  test_persistence.py          ingest, duplicates (sequential + raced), rollback, round-trip, inspection (pytest -m db)
  test_persistence_offline.py  503 without a DB, fail-fast startup, .env loading, migration numbering
  test_retrieval.py            search SQL with hand-built vectors (ranking, ties, filters, snapshot), endpoint contract (pytest -m db)
  test_retrieval_model.py      real model + DB: ingests the synthetic corpus, prints the labelled-query report (pytest -m model_db)
  test_retrieval_eval.py       metric definitions on hand-built hits (empty results, multi-section, thresholds, report)
data/synthetic/
  corpus/*.txt   fictional eight-part lending policy manual; corpus/pdf/ its deterministic PDF renders
  eval/queries.json  36 labelled retrieval queries (direct, paraphrase, multi-section, hard-negative, out-of-corpus)
  test_extract.py         extraction endpoint tests
  test_chunking.py        chunking unit tests
  test_chunk_endpoint.py  chunk endpoint + /extract contract tests
  test_chunking_tokens.py        token-aware chunking on the fake tokenizer, + endpoint
  test_chunking_tokens_model.py  token-aware chunking with the real tokenizer/model (pytest -m model)
  test_inference_gate.py         gate: one active, eight waiting, timeout, exception safety
  test_embed_endpoints.py        embedding endpoints on the fake model, lifespan, concurrency, cancellation
  test_embed_endpoints_model.py  embedding endpoints with the real model (pytest -m model)
  fake_embedding.py       tiny in-memory tokenizer + fake model backend
  test_tokenization.py    tokenizer counting, offsets, lowercasing rule
  test_embedding_unit.py  limits, errors, batching, locking, identity (fake backend)
  test_embedding_model.py real-model tests (pytest -m model)
scripts/
  benchmark_embedding.py  measured load time, memory and latency
  demo_similarity.py      query vs relevant/unrelated passage scores
  synthetic_corpus.py     build (deterministic PDFs) and ingest (idempotent) the synthetic corpus
  evaluate_retrieval.py   reproducible retrieval evaluation over HTTP -> benchmarks/retrieval/<label>/
benchmarks/retrieval/     committed evaluation baselines (results.json + report.md)
benchmarks/               benchmark results from this machine
```
