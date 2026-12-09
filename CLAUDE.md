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

Retrieval Playground: `GET /playground` (`app/playground.py` + `app/static/playground/`, vanilla HTML/CSS/JS, hidden from OpenAPI, local-only developer tool; `LoopbackOnly` middleware answers 404 to non-loopback peers for `/playground*`; all API data rendered via `textContent`, test forbids HTML sinks). Calls only the public endpoints plus `GET /playground/eval-queries` (serves the labelled queries). The similarity threshold is applied in the browser only; the API has none. Results render from a list of "runs" so future strategies (hybrid, RRF, reranking) can be compared side by side.

Layout: `app/` (config, errors, limits, upload, extraction, chunking, tokenization, embedding, inference, db, repository, schemas, api, playground, main), `db/migrations/`, `docker/`, `tests/`, `scripts/`, `benchmarks/`. See `README.md`.

### Commands

```bash
docker compose up -d && .venv/Scripts/python.exe -m app.db migrate   # local DB (needs .env)
.venv/Scripts/python.exe -m pytest              # default suite, offline, no DB (176 tests)
.venv/Scripts/python.exe -m pytest -m model     # real-model tests (33; model is cached locally)
.venv/Scripts/python.exe -m pytest -m db        # persistence + retrieval tests on credence_test (40)
.venv/Scripts/python.exe -m pytest -m model_db -s  # real model + DB: corpus smoke report (2)
uvicorn app.main:app --reload
python scripts/evaluate_retrieval.py --label NAME          # benchmark against a running server (verifies chunker version)
python scripts/compare_retrieval.py BEFORE AFTER            # delta report; refuses non-comparable runs
```

After Phase 7: 176 default + 33 real-model + 40 db + 2 model_db tests passing. Deterministic correctness tests are separate from semantic quality: `test_retrieval_model.py` prints observed ranks/scores and asserts structure only (no hardcoded similarity expectations). The default `client` fixture (tests/conftest.py) injects an in-memory fake model (`tests/fake_embedding.py`, 8-dim, 512-token limit) through `create_app(model_loader=..., database=None)`; db tests use `fake_model(dim=384)` with `create_app(database=TEST_DATABASE_URL)` and refuse any database not named `*_test`; real-model tests build `create_app(database=None)` themselves.

## Approved decisions

- **Token-aware chunking — implemented (opt-in).** Uses the embedding model's tokenizer. Target 400 tokens (a target, not a minimum), flexible up to 480 to finish sentences within the same section; hard model limit 512 including special tokens; 50-token overlap counted inside the budget; token counts are never assumed additive — every assembled chunk is recounted and shortened if needed; never truncates; preserves offsets, pages, headings and traceability; the character chunker and its response shape are unchanged and remain the endpoint default. Semantic chunking deferred until retrieval evaluation justifies it.
- **Persistent identity — implemented (Phase 4).** Documents and chunks have UUID primary keys in PostgreSQL; `chunk_index` keeps document order. The `c0001`-style IDs of the stateless endpoints remain request-local.
- **Persistence decisions (Phase 4, approved).** psycopg + raw SQL (no ORM); UNIQUE on sha256 alone (byte-exact duplicates; re-chunking an existing PDF needs a delete first); duplicate upload → 200 `created:false`; model identity stored per document; exact similarity search only (HNSW/IVFFlat deferred); db tests opt-in via `-m db`. **Delete endpoint — deferred** (manual SQL for now).
- **Retrieval decisions (Phase 5, approved).** Exact cosine (`<=>`), fingerprint filter, `corpus` diagnostics block in every response, unknown `document_ids` → 422, `document_ids=[]` → 422, max top_k 50 / 100 ids, no similarity threshold until calibrated on `data/synthetic/eval`. Observed on the synthetic corpus (not a guarantee): relevant hits 0.68–0.89, out-of-corpus tops 0.41–0.57; title-only chunks (a document's level-1 heading alone) surface as low-value hits.
- **Title-only chunks — fixed (Phase 7, chunker version 2).** A heading-only section is merged into the following section only when that section is nested under it; siblings, outer headings and trailing titles stay standalone. Both sizing modes. Measured against `baseline-2026-12-09` with the same corpus, queries, model and budgets (`benchmarks/retrieval/title-merge-2026-12-09/comparison-vs-baseline-2026-12-09.md`): corpus 57 → 49 chunks, title-only hits gone, but Hit Rate, Recall, Precision and MRR identical on all 32 queries. The artefact was cosmetic for ranking; the multi-section failures (q25, q27, q28) have another cause.
- **Chunker versioning — decided.** `app/config.py: CHUNKER_VERSION` is stored per document (`documents.chunker_version`, migration 0002, default `'1'` for older rows), echoed in the ingest response and the duplicate `note`, verified by the evaluation runner before any query runs, and recorded in benchmark provenance. Bump it whenever chunk boundaries can change for the same config. Re-chunking a stored PDF still needs a delete first (sha256 duplicate rule).
- **Retrieval evaluation runner — implemented (Phase 6).** `scripts/evaluate_retrieval.py` over HTTP + pure `app/retrieval_eval.py`. Isolation by `document_ids` (the 8 corpus docs, `compatible_documents` asserted = 8), one top-50 request per query sliced for K ∈ {1,3,5,10,20,50}; section-level Recall@K, chunk-level Precision@K (fixed denominator K), Hit Rate@K, MRR@K per type and overall; out-of-corpus reported as scores only; threshold analysis is diagnostic (four views: query-level acceptance, evidence retained/lost, section coverage after filter, irrelevant accepted) and never a production rule; separate top-5 latency pass. Provenance: commit + dirty files, model fingerprint, stored chunking config (verified against intended), queries hash, corpus SHA-256s. Baselines committed under `benchmarks/retrieval/` and never modified afterwards. Matching is heading-based (exact heading or whole line, never substring) and corpus-specific. `scripts/compare_retrieval.py` (pure logic in `app/retrieval_eval.py: compare_results`) diffs two runs and refuses unless corpus hash, queries hash, model fingerprint and evaluation config match.
- **Mixed vector spaces — decided.** Retrieval must filter documents by the currently loaded model's `model_fingerprint`. Documents embedded by another model may exist in the database; their presence must never fail application startup.
- **PyMuPDF concurrency — deferred.** Leave as is; use sequential uploads in development. Must be fixed before supporting concurrent document processing.
- **Query token budget — clarify minimally.** `ModelTokenizer.content_budget` (510) is right for passages but misleading for queries (the instruction costs 10 tokens incl. specials, leaving 502). Enforced validation is already correct. No architectural change.

## Roadmap

1. ~~Complete ingestion + embedding generation~~ (done: Phase 3C)
2. ~~PostgreSQL + pgvector persistence~~ (done: Phase 4)
3. ~~Semantic retrieval~~ (done: Phase 5 exact search; Phase 6 evaluation runner + baseline; Phase 7 title-only chunk fix measured; threshold calibration pending, needs more out-of-corpus queries)
4. Grounded LLM answers with citations
5. Hybrid search, reranking, retrieval evaluation
6. Financial document intelligence and structured extraction
7. Deterministic financial calculations and policy checks
8. Tool calling and agentic loan-assessment workflows
9. Observability, security, evaluation

Later phases (human review, audit trail, access control) should not be blocked by earlier choices, but are not to be built early.
