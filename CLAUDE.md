# Credence — Intelligent Loan Processing Assistant

A practical AI Engineering learning project with a realistic FinTech use case (not a commercial product). It evolves an existing PDF-ingestion/RAG codebase. The owner is an experienced **Java backend engineer new to Python and AI Engineering**: the goal is genuine understanding, not vibe-coding.

Data is **fictional lending policies and synthetic applicant documents only**. The AI assists with assessment and evidence collection; it must **never independently approve or reject a loan**. Financial calculations and policy rules must be deterministic and auditable (not done by the LLM).

## Working cycle

Understand → Design → Build → Verify → Own.

- Inspect existing code before proposing changes.
- **Wait for explicit approval before implementing application changes.** Read-only inspection, and running tests, are fine without approval.
- Preserve existing functionality. Keep implementations small and incremental.
- No premature optimization or unnecessary abstractions. Do not adopt an AI/agent framework (LangChain, LlamaIndex, etc.) without first explaining why it is needed.
- Never hide failures or present assumptions as verified facts. Report real test output; say so when something was not run.

## Communication style

- Simple, conversational English. Do not assume AI/Python knowledge, but do not oversimplify the engineering.
- Explain the problem before the implementation. Prefer concrete input/output examples and execution flows.
- Explain unfamiliar Python syntax when relevant (relate to Java where it helps).
- Avoid long responses, repeated summaries and jargon.
- Don't ask about trivial decisions: recommend a sensible default with brief reasoning. Ask only about consequential architectural decisions.
- Don't dump whole source files unless asked.

## Before implementation: proposal format

1. **Problem** — what and why.
2. **Example** — realistic input and expected output.
3. **Approach** — how it works, in simple terms.
4. **Code changes** — affected files and their responsibilities.
5. **Trade-offs** — alternatives and risks.
6. **Approval required** — only decisions that genuinely need the owner.

## After implementation

1. What was implemented.
2. Actual before-and-after results.
3. Walkthrough of the critical execution flow.
4. Important code snippets, explained.
5. Test results and what the tests validate.
6. Known limitations / unresolved issues.
7. One small practical experiment the owner can run to understand it.

## Review Handoff (required)

The owner uses ChatGPT as an architectural reviewer. End every **significant proposal or implementation** with a concise, standalone **Review Handoff** that an independent reviewer can read without the conversation:

- Current status
- Proposed or implemented changes
- Significant architectural decisions
- Actual test results (if applicable)
- Risks and unresolved concerns
- Decisions requiring review

## Git rules

- Remote: `https://github.com/RisheekShukla/Credence.git` (public). Branch: `main`. Authenticated GitHub account: `RisheekShukla` (verify with `gh auth status`; the commit email does not set the authenticated account).
- Commit identity is **repo-local** (`Risheek Shukla <iamrisheek@gmail.com>`). The global git identity is a different (work) address: never change global git config.
- **Ask before every push.** Never force-push or overwrite remote history. Commit only when asked.
- Never commit secrets, `.env*`, model weights, real/sensitive documents. Synthetic documents live in `data/synthetic/` (committed); `data/private/`, `data/real/`, `data/uploads/` are git-ignored. The repo is public.

## Current state (as of the baseline commit)

FastAPI service: `POST /documents/extract`, `POST /documents/chunk` (chars default, `chunk_by=tokens` opt-in), `POST /documents/embed` (token-chunk + embed), `POST /documents/ingest` (same pipeline + persist), `GET /documents`, `GET /documents/{id}`, `POST /embeddings/query`, `GET /embeddings/model`. PyMuPDF extraction; structure-aware, source-traceable chunking with runtime invariants (`verify_chunks`), by characters or by model tokens (target 400 / max 480 / overlap 50, full recount of every chunk); heading-only sections merge into the nested section that follows (`CHUNKER_VERSION = "2"`, stored per document as `documents.chunker_version`). Local BAAI/bge-small-en-v1.5 (pinned revision, CPU), loaded once in the FastAPI lifespan (fail-fast), inference serialized by `app/inference.py: InferenceGate` (1 active, 8 waiting, 30 s timeout, acquire/release inside the worker thread so cancellation can't free a busy slot; the gate bounds inference only, not extraction/chunking). Single Uvicorn worker.

Persistence (Phase 4): PostgreSQL 17 + pgvector in Docker (`docker-compose.yml`, port bound to 127.0.0.1), plain SQL via psycopg 3 + psycopg-pool + pgvector (no ORM). Tables `documents` (UUID, UNIQUE sha256 of the PDF bytes, chunking/skipped_pages JSONB, model name/revision/fingerprint/dimension) and `document_chunks` (UUID, FK cascade, text, token_count, pages, segments/headings JSONB, VECTOR(384)). Numbered SQL migrations in `db/migrations/`, applied by `python -m app.db migrate`; startup checks pgvector + schema version and fails fast. Ingest: sha256 pre-check → extract/chunk/embed with no connection held → one short write transaction; UNIQUE(sha256) violation (and only that) → 200 `created:false` with the existing row and a `note`. Config from `DATABASE_URL` (env, then `.env`; `.env.example` is the committed template).

Retrieval (Phase 5): `POST /retrieval/search` (`query`, `top_k` 1–50 default 5, optional `document_ids` ≤ 100; `[]` rejected). Query embedded via the gate with no connection held, then one read-only REPEATABLE READ transaction: id check, corpus counts (compatible vs incompatible documents by `model_fingerprint`), exact `<=>` cosine search ordered by `(distance, document_id, chunk_index)`, `count(*) OVER ()` for candidates. No threshold. Synthetic corpus `data/synthetic/corpus/` (8 fictional policy parts, deterministic PDFs via `scripts/synthetic_corpus.py build|ingest|reset`; `reset` is a dry run by sha256 of the local PDFs, `reset --delete` removes exactly those 8 rows in one transaction) and `data/synthetic/eval/queries.json` (36 labelled queries). No ANN index, hybrid search, reranking, LLM or OCR yet.

Retrieval Playground: `GET /playground` (`app/playground.py` + `app/static/playground/`, vanilla HTML/CSS/JS, hidden from OpenAPI, local-only developer tool; `LoopbackOnly` middleware answers 404 to non-loopback peers for `/playground*`; all API data rendered via `textContent`, test forbids HTML sinks). Calls only the public endpoints plus `GET /playground/eval-queries` (serves the labelled queries). The similarity threshold is applied in the browser only, to cosine scores only; the API has none. Selected strategies (semantic, keyword) run concurrently and render as side-by-side columns with their own diagnostics; a failing strategy shows its error in its column.

Keyword retrieval (Phase 8): `POST /retrieval/keyword` = Elasticsearch BM25 over the stored chunks, **PostgreSQL remains the source of truth**. Compose service `es` (elasticsearch:9.6.0, `credence-es`, 127.0.0.1:9201, own volume, 512 MB heap / 1 GB limit, security off; a learning container on 9200 is untouched). `app/keyword_index.py`: strict mapping (text + headings `english`, `text.standard` sub-field unused, keyword ids/metadata, integers, date), 1 shard / 0 replicas, `MAPPING_FINGERPRINT` (sha256 of settings+mapping, stored in `_meta`), Query DSL (`multi_match best_fields` on `text`,`headings^2`, `terms` filter, sort `_score` then `document_id`,`chunk_index`, `_source:false`, `track_total_hits`), `KeywordIndex` client wrapper (optional when `ELASTICSEARCH_URL` unset → 503 `keyword_search_unavailable`; set but unreachable → **degraded start** since Phase 9: warning logged, `degraded_reason` set, 503 per request until the node answers; missing index → 503 `keyword_index_missing`; other API errors → 500 without detail). Endpoint: blank query 422 `empty_query`, same `document_ids` rules as semantic, **no token budget**; precheck transaction (ids + stored counts) → ES search + filtered count + total count with no connection held → hydrate by chunk id from PostgreSQL in ES order, stale ids dropped and counted. Corpus block: `documents`, `stored_chunks`, `indexed_chunks`, `index_total_chunks`, `matching_hits`, `stale_hits_dropped`. `scripts/index_chunks.py`: server-side cursor → `helpers.streaming_bulk(raise_on_error=False)` with per-item failure reporting (exit 1), idempotent by `_id` = chunk UUID, reports stale/missing ids after each run, `--only-corpus` (by PDF sha256), `--recreate` refused outside `credence_*` and on a fingerprint mismatch without it. Deleting in PostgreSQL never deletes in the index: recreate for a clean index. No hybrid/RRF, no reranking.

Index synchronization (Phase 9): transactional outbox. `index_outbox` (migration 0003: one row per document, `status` pending|processing|done|failed, `attempts`, `available_at`, `lease_expires_at`, `claimed_by`, `last_error`; no FK to documents on purpose; partial UNIQUE on open events per document) written by `insert_document_with_chunks` in the same transaction as document + chunks (`app/outbox.py: enqueue`), whether or not ES is configured; ingest response carries `indexing: {event_id, status, attempts}` (latest event, also for duplicates). Worker `python -m app.outbox run [--once]` (`app/outbox_worker.py: Worker`): claim = one short transaction: expired leases with `attempts >= 8` → `failed` (crash-loop bound), then `FOR UPDATE SKIP LOCKED` on pending-and-due or processing-with-expired-lease with attempts left, attempts+1 and a fresh `claim_token` (gen_random_uuid) at claim, lease 300 s; per event: load rows (connection returned) → `indices.exists`, recreate strict via `ensure_index` if missing (ES would otherwise auto-create a dynamic mapping; warning tells to `backfill --all`) → `app/indexing.py: bulk_index` with no connection held → outcome UPDATE guarded by `claim_token` + `status='processing'` (0 rows = "lease lost", logged, nothing overwritten, also for the same worker reclaiming its own event). Outcomes: ok → done; transport error / 404 / items all in {429,502,503,504} → pending with backoff min(600, 5·2^(attempts−1)) s and equal jitter, `failed` after 8 attempts; any other 4xx item → `failed` immediately with item errors. Bulk-succeeded-but-mark-failed → lease expiry → re-index (idempotent) → done. Deleted document → done with a note. CLI `status`, `retry IDS|--all-failed` (returns `RetryResult(reset, conflicting)`: a failed event whose document has an open event is left alone and reported), `backfill [--all]`. Worker startup: `run` waits for the node (1,2,4..30 s, `OUTBOX_STARTUP_MAX_WAIT_SECONDS`), `run --once` exits 1; mapping drift stops the worker. `app/indexing.py` holds `ensure_index`/`actions`/`bulk_index`, shared with `scripts/index_chunks.py`. Not done: ES deletes/pruning, purge of done rows, worker as a compose service, LISTEN/NOTIFY.

Layout: `app/` (config, errors, limits, upload, extraction, chunking, tokenization, embedding, inference, db, repository, keyword_index, indexing, outbox, outbox_worker, schemas, api, playground, retrieval_eval, main), `db/migrations/`, `docker/`, `tests/`, `scripts/`, `benchmarks/`. See `README.md`.

### Commands

```bash
docker compose up -d && .venv/Scripts/python.exe -m app.db migrate   # local DB + Elasticsearch (needs .env)
.venv/Scripts/python.exe -m pytest              # default suite, offline, no DB, no ES (199 tests)
.venv/Scripts/python.exe -m pytest -m model     # real-model tests (33; model is cached locally)
.venv/Scripts/python.exe -m pytest -m db        # persistence + retrieval + keyword endpoint + outbox tests on credence_test (63)
.venv/Scripts/python.exe -m pytest -m model_db -s  # real model + DB: corpus smoke report (2)
.venv/Scripts/python.exe -m pytest -m es        # real Elasticsearch node + test DB, index credence_chunks_test (13)
uvicorn app.main:app --reload
python -m app.outbox run            # indexing worker (PostgreSQL outbox -> Elasticsearch); status | retry | backfill
python scripts/index_chunks.py --recreate --only-corpus     # clean corpus-only ES index (required before a keyword benchmark)
python scripts/evaluate_retrieval.py --label NAME --strategies semantic,keyword   # benchmark both strategies (verifies chunker version + exact index membership)
python scripts/compare_retrieval.py BEFORE AFTER [--strategy keyword]   # delta report; refuses non-comparable runs
```

After Phase 9: 199 default + 33 real-model + 63 db + 2 model_db + 13 es tests passing. Deterministic correctness tests are separate from semantic quality: `test_retrieval_model.py` prints observed ranks/scores and asserts structure only (no hardcoded similarity expectations). The default `client` fixture (tests/conftest.py) injects an in-memory fake model (`tests/fake_embedding.py`, 8-dim, 512-token limit) through `create_app(model_loader=..., database=None)`; db tests use `fake_model(dim=384)` with `create_app(database=TEST_DATABASE_URL)` and refuse any database not named `*_test`; real-model tests build `create_app(database=None)` themselves.

## Approved decisions

- **Token-aware chunking — implemented (opt-in).** Uses the embedding model's tokenizer. Target 400 tokens (a target, not a minimum), flexible up to 480 to finish sentences within the same section; hard model limit 512 including special tokens; 50-token overlap counted inside the budget; token counts are never assumed additive — every assembled chunk is recounted and shortened if needed; never truncates; preserves offsets, pages, headings and traceability; the character chunker and its response shape are unchanged and remain the endpoint default. Semantic chunking deferred until retrieval evaluation justifies it.
- **Persistent identity — implemented (Phase 4).** Documents and chunks have UUID primary keys in PostgreSQL; `chunk_index` keeps document order. The `c0001`-style IDs of the stateless endpoints remain request-local.
- **Persistence decisions (Phase 4, approved).** psycopg + raw SQL (no ORM); UNIQUE on sha256 alone (byte-exact duplicates; re-chunking an existing PDF needs a delete first); duplicate upload → 200 `created:false`; model identity stored per document; exact similarity search only (HNSW/IVFFlat deferred); db tests opt-in via `-m db`. **Delete endpoint — deferred** (manual SQL for now).
- **Retrieval decisions (Phase 5, approved).** Exact cosine (`<=>`), fingerprint filter, `corpus` diagnostics block in every response, unknown `document_ids` → 422, `document_ids=[]` → 422, max top_k 50 / 100 ids, no similarity threshold until calibrated on `data/synthetic/eval`. Observed on the synthetic corpus (not a guarantee): relevant hits 0.68–0.89, out-of-corpus tops 0.41–0.57; title-only chunks (a document's level-1 heading alone) surface as low-value hits.
- **Title-only chunks — fixed (Phase 7, chunker version 2).** A heading-only section is merged into the following section only when that section is nested under it; siblings, outer headings and trailing titles stay standalone. Both sizing modes. Measured against `baseline-2026-12-09` with the same corpus, queries, model and budgets (`benchmarks/retrieval/title-merge-2026-12-09/comparison-vs-baseline-2026-12-09.md`): corpus 57 → 49 chunks, title-only hits gone, but Hit Rate, Recall, Precision and MRR identical on all 32 queries. The artefact was cosmetic for ranking; the multi-section failures (q25, q27, q28) have another cause.
- **Chunker versioning — decided.** `app/config.py: CHUNKER_VERSION` is stored per document (`documents.chunker_version`, migration 0002, default `'1'` for older rows), echoed in the ingest response and the duplicate `note`, verified by the evaluation runner before any query runs, and recorded in benchmark provenance. Bump it whenever chunk boundaries can change for the same config. Re-chunking a stored PDF still needs a delete first (sha256 duplicate rule).
- **Retrieval evaluation runner — implemented (Phase 6).** `scripts/evaluate_retrieval.py` over HTTP + pure `app/retrieval_eval.py`. Isolation by `document_ids` (the 8 corpus docs, `compatible_documents` asserted = 8), one top-50 request per query sliced for K ∈ {1,3,5,10,20,50}; section-level Recall@K, chunk-level Precision@K (fixed denominator K), Hit Rate@K, MRR@K per type and overall; out-of-corpus reported as scores only; threshold analysis is diagnostic (four views: query-level acceptance, evidence retained/lost, section coverage after filter, irrelevant accepted) and never a production rule; separate top-5 latency pass. Provenance: commit + dirty files, model fingerprint, stored chunking config (verified against intended), queries hash, corpus SHA-256s. Baselines committed under `benchmarks/retrieval/` and never modified afterwards. Matching is heading-based (exact heading or whole line, never substring) and corpus-specific. `scripts/compare_retrieval.py` (pure logic in `app/retrieval_eval.py: compare_results`) diffs two runs and refuses unless corpus hash, queries hash, model fingerprint and evaluation config match.
- **Keyword retrieval decisions (Phase 8, approved).** Separate compose service on 9201 (never the learning container on 9200); hits hydrated from PostgreSQL (ES stores ranking fields + ids + small metadata only); `english` analyzer on `text` and `headings` (headings ×2), `text.standard` indexed but unqueried; ES optional (unset URL → 503), fail-fast when set (**revised in Phase 9**: set but unreachable → degraded start, 503 per request); deterministic tie-break `_score, document_id, chunk_index`; `[]` rejected like semantic; no embedding token limit on lexical queries; benchmark isolation = exact chunk-id set equality against a clean corpus-only index (BM25 statistics are index-wide); `--recreate` strictly scoped to `credence_*`; old semantic reports keep their layout (keyword nested under `results["keyword"]`). Measured (`benchmarks/retrieval/keyword-2026-12-10/strategies-semantic-vs-keyword.md`, 32 in-corpus queries): keyword Hit Rate@1 0.812 vs semantic 0.938, Section Recall@5 0.891 vs 0.969, MRR@10 0.855 vs 0.958; keyword fixed q25 and q27 (rank 3 → 1, both sections in the top 5) but regressed q09, q19, q20, q23, q29, q31; q28 fails under both (1.1 at rank 7–8). The two strategies fail on different queries, which is the case for hybrid search later, not a verdict for either alone.
- **Index synchronization decisions (Phase 9, approved).** Transactional outbox, one event per document, written in the ingest transaction regardless of ES configuration; polling worker without Kafka; `FOR UPDATE SKIP LOCKED` claims, attempts counted at claim, 300 s lease as crash recovery (duplicate bulk is harmless: chunk UUID = ES `_id`), expired leases past max attempts → failed; no connection or transaction held during any ES call; outcome updates guarded by a per-claim `claim_token` + `status`; retry skips and reports conflicts; index existence checked before every bulk (strict recreate); worker waits for the node at startup; the API starts degraded when the node is down; backoff 5 s base, 600 s cap, equal jitter, 8 attempts; deterministic 4xx item rejections fail at once; no FK from `index_outbox` to `documents`; `indexing` block added to the ingest response (additive). Deferred (documented in README): deletion events, automatic pruning of stale ES documents, outbox history cleanup, LISTEN/NOTIFY, worker as a compose service, HTTP status endpoint.
- **Mixed vector spaces — decided.** Retrieval must filter documents by the currently loaded model's `model_fingerprint`. Documents embedded by another model may exist in the database; their presence must never fail application startup.
- **PyMuPDF concurrency — deferred.** Leave as is; use sequential uploads in development. Must be fixed before supporting concurrent document processing.
- **Query token budget — clarify minimally.** `ModelTokenizer.content_budget` (510) is right for passages but misleading for queries (the instruction costs 10 tokens incl. specials, leaving 502). Enforced validation is already correct. No architectural change.

## Roadmap

1. ~~Complete ingestion + embedding generation~~ (done: Phase 3C)
2. ~~PostgreSQL + pgvector persistence~~ (done: Phase 4)
3. ~~Semantic retrieval~~ (done: Phase 5 exact search; Phase 6 evaluation runner + baseline; Phase 7 title-only chunk fix measured; threshold calibration pending, needs more out-of-corpus queries)
4. Grounded LLM answers with citations
5. Hybrid search, reranking, retrieval evaluation (Phase 8 done: standalone Elasticsearch BM25 keyword retrieval benchmarked against semantic; Phase 9 done: transactional outbox synchronization; hybrid/RRF and reranking pending)
6. Financial document intelligence and structured extraction
7. Deterministic financial calculations and policy checks
8. Tool calling and agentic loan-assessment workflows
9. Observability, security, evaluation

Later phases (human review, audit trail, access control) should not be blocked by earlier choices, but are not to be built early.
