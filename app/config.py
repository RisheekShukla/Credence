"""Service limits and tuning constants."""

from pathlib import Path
from typing import Final

MAX_UPLOAD_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MB of PDF content
"""Hard cap on the uploaded file itself."""

MULTIPART_OVERHEAD_BYTES: Final[int] = 64 * 1024
"""Allowance for multipart boundaries and part headers on top of the file."""

MAX_REQUEST_BYTES: Final[int] = MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES
"""Cap on the raw HTTP request body, enforced while the body streams in."""

UPLOAD_CHUNK_BYTES: Final[int] = 1024 * 1024
"""Chunk size used when reading the spooled upload."""

PDF_SIGNATURE: Final[bytes] = b"%PDF-"
PDF_SIGNATURE_SEARCH_WINDOW: Final[int] = 1024
"""The PDF spec allows the header to appear anywhere in the first 1024 bytes."""

ALLOWED_CONTENT_TYPES: Final[frozenset[str]] = frozenset(
    {"application/pdf", "application/x-pdf", "application/octet-stream"}
)
"""Declared upload types we accept; the signature check is the real gate."""

# --- Preliminary needs_ocr heuristic -------------------------------------------
OCR_MIN_TEXT_CHARS: Final[int] = 20
"""Pages with fewer non-whitespace characters than this are 'low text'."""

OCR_IMAGE_COVERAGE_THRESHOLD: Final[float] = 0.5
"""A low-text page is flagged if images cover at least this fraction of it."""

# --- Chunking --------------------------------------------------------------------
DEFAULT_CHUNK_MAX_CHARS: Final[int] = 1500
DEFAULT_CHUNK_OVERLAP_CHARS: Final[int] = 200
MIN_CHUNK_MAX_CHARS: Final[int] = 50
MAX_CHUNK_MAX_CHARS: Final[int] = 20_000
"""overlap_chars must also be <= max_chars // 2 so every chunk has room for
new source text (guarantees forward progress)."""

# Token-aware chunking (opt-in; counts are model input tokens, [CLS]/[SEP] included)
DEFAULT_CHUNK_TARGET_TOKENS: Final[int] = 400
"""Preferred chunk size. A target, not a minimum: chunks end early at a section
boundary or when a sentence/line boundary gives a cleaner cut."""

DEFAULT_CHUNK_MAX_TOKENS: Final[int] = 480
"""Soft ceiling: a chunk may run past the target up to this to finish a sentence.
Never above the model's EMBEDDING_MAX_TOKENS."""

DEFAULT_CHUNK_OVERLAP_TOKENS: Final[int] = 50
"""Tokens repeated from the previous chunk, counted inside the chunk's budget."""

MIN_CHUNK_TARGET_TOKENS: Final[int] = 8
"""overlap_tokens must also be <= target_tokens // 2 (same forward-progress rule
as the character-based chunker)."""

HEADING_FONT_RATIO: Final[float] = 1.2
"""Best-effort heuristic: a line is a heading candidate if its font is at least
this multiple of the document's dominant (body) font size."""

HEADING_MAX_CHARS: Final[int] = 120
"""Heading candidates longer than this are treated as body text."""

CHUNKER_VERSION: Final[str] = "2"
"""Names the chunking algorithm, stored with every ingested document so a
re-ingest can be told apart from stale rows (the config triple alone cannot:
the same PDF with the same target/max/overlap may chunk differently).
  1  every detected heading started its own section; a title followed directly
     by a sub-heading became a title-only chunk.
  2  heading-only sections are merged into the nested section that follows
     them (app/chunking.py: _merge_heading_only_sections)."""

# --- Embeddings (Phase 3A: model foundation, not yet exposed by the API) ----------
EMBEDDING_MODEL_NAME: Final[str] = "BAAI/bge-small-en-v1.5"
EMBEDDING_MODEL_REVISION: Final[str] = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
"""Pinned Hugging Face commit. Upstream changes are never picked up silently."""

EMBEDDING_MODEL_FINGERPRINT: Final[str] = (
    "e854dc442960493dfb8bcbd8f812bf69fe261037663437002b9c82668f63cce4"
)
"""SHA-256 over the (path, size, sha256) manifest of EMBEDDING_MODEL_FILES at the
pinned revision. Every file hash was checked against Hugging Face's published
metadata for that commit (LFS sha256 / git blob id). A local model directory is reported as this revision only if
its files produce the same fingerprint."""

EMBEDDING_MODEL_FILES: Final[tuple[str, ...]] = (
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)
"""Everything the model needs; only these are downloaded and fingerprinted
(the repo also ships pytorch_model.bin and an ONNX export we don't use)."""

EMBEDDING_MODEL_PATH_ENV: Final[str] = "EMBEDDING_MODEL_PATH"
"""Optional: load from this local directory instead of the Hugging Face cache."""

EMBEDDING_DIMENSION: Final[int] = 384
EMBEDDING_MAX_TOKENS: Final[int] = 512
"""Hard limit per input, special tokens ([CLS], [SEP]) and query instruction included."""

EMBEDDING_POOLING: Final[str] = "cls"

EMBEDDING_QUERY_INSTRUCTION: Final[str] = (
    "Represent this sentence for searching relevant passages: "
)
"""Prepended to queries only, by plain string concatenation. Passages get none."""

EMBEDDING_BATCH_SIZE: Final[int] = 32
EMBEDDING_TORCH_THREADS: Final[int | None] = None
"""None keeps torch's default. Process-global; set from benchmark results."""

EMBEDDING_NORM_TOLERANCE: Final[float] = 1e-3

# --- Embedding API (Phase 3C) --------------------------------------------------------
INFERENCE_MAX_WAITING: Final[int] = 8
"""Requests allowed to wait for the single inference slot; more are rejected (503)."""

INFERENCE_WAIT_TIMEOUT_SECONDS: Final[float] = 30.0
"""Longest a request waits for the slot before giving up (503)."""

QUERY_MAX_CHARS: Final[int] = 10_000
"""Request-body cap for /embeddings/query, so we never tokenize a huge string.
The real limit is EMBEDDING_MAX_TOKENS, enforced after tokenizing."""

# --- Database (Phase 4: PostgreSQL + pgvector persistence) ------------------------------
DATABASE_URL_ENV: Final[str] = "DATABASE_URL"
"""libpq connection URL, e.g. postgresql://user:pass@127.0.0.1:5432/credence.
Read from the environment, then from a .env file in the project root."""

DOTENV_FILENAME: Final[str] = ".env"

DB_POOL_MIN_SIZE: Final[int] = 1
DB_POOL_MAX_SIZE: Final[int] = 4
"""Small on purpose: one Uvicorn worker, requests are dominated by inference,
and a connection is only borrowed for the short pre-check and the final write."""

DB_CONNECT_TIMEOUT_SECONDS: Final[float] = 10.0
"""Startup: how long to wait for the first connection before failing fast."""

DB_POOL_WAIT_TIMEOUT_SECONDS: Final[float] = 5.0
"""Per request: how long to wait for a free pooled connection before 503."""

DOCUMENT_LIST_MAX_LIMIT: Final[int] = 200

# --- Retrieval (Phase 5: exact cosine search) -----------------------------------------
SEARCH_DEFAULT_TOP_K: Final[int] = 5
SEARCH_MAX_TOP_K: Final[int] = 50
SEARCH_MAX_DOCUMENT_IDS: Final[int] = 100
"""Bounds on one search. No similarity threshold is applied: it will be
calibrated with evaluation data (data/synthetic/eval)."""

# --- Keyword retrieval (Phase 8: Elasticsearch BM25, standalone) ------------------------
ELASTICSEARCH_URL_ENV: Final[str] = "ELASTICSEARCH_URL"
"""e.g. http://127.0.0.1:9201. OPTIONAL: unset means keyword search is not
configured and POST /retrieval/keyword answers 503 keyword_search_unavailable.
Set but unreachable at startup fails fast, like the database."""

ELASTICSEARCH_INDEX_ENV: Final[str] = "ELASTICSEARCH_INDEX"
ELASTICSEARCH_DEFAULT_INDEX: Final[str] = "credence_chunks"
ELASTICSEARCH_INDEX_PREFIX: Final[str] = "credence_"
"""Destructive index operations (scripts/index_chunks.py --recreate) refuse any
index whose name does not start with this prefix, so a mistyped
ELASTICSEARCH_INDEX can never delete an unrelated index on a shared node."""

ELASTICSEARCH_REQUEST_TIMEOUT_SECONDS: Final[float] = 5.0
"""Per request. Local node; a slow answer is treated as unavailable (503)."""

KEYWORD_ANALYZER: Final[str] = "english"
"""Analyzer for `text` and `headings`: standard tokenizer + lowercase +
English possessive stripping, stop words and stemming ("fees" matches "fee").
`text.standard` is indexed with the standard analyzer but not queried yet."""

KEYWORD_SEARCH_FIELDS: Final[tuple[str, ...]] = ("text", "headings^2")
"""multi_match fields; a heading match counts twice as much as a body match."""

KEYWORD_INDEX_BATCH_SIZE: Final[int] = 500
"""Chunks per bulk request in scripts/index_chunks.py."""

# --- Index synchronization (Phase 9: transactional outbox, PostgreSQL -> Elasticsearch) ---
OUTBOX_CLAIM_BATCH: Final[int] = 10
"""Events one worker claims per poll (one bulk request per event)."""

OUTBOX_LEASE_SECONDS: Final[float] = 300.0
"""How long a claimed event stays reserved for the worker that claimed it. A
worker that dies keeps its events `processing` until the lease expires; any
worker may then claim them again. Re-indexing is idempotent (chunk UUID = ES
_id), so a lease shorter than one slow bulk costs a duplicate bulk, nothing more."""

OUTBOX_POLL_INTERVAL_SECONDS: Final[float] = 1.0
"""Sleep between polls when nothing is claimable."""

OUTBOX_MAX_ATTEMPTS: Final[int] = 8
"""Claims per event before it is marked `failed` (manual retry only)."""

OUTBOX_BACKOFF_BASE_SECONDS: Final[float] = 5.0
OUTBOX_BACKOFF_CAP_SECONDS: Final[float] = 600.0
"""Retry delay = min(cap, base * 2^(attempts-1)), then equal jitter in
[delay/2, delay]: the waits between 8 attempts are 5, 10, 20, 40, 80, 160 and
320 s before jitter, so an outage of about 5-11 minutes is survived, a longer
one ends in `failed` (manual retry)."""

OUTBOX_RETRYABLE_HTTP_STATUSES: Final[frozenset[int]] = frozenset({429, 502, 503, 504})
"""Bulk item statuses worth retrying (back-pressure, node trouble). Any other
4xx is a deterministic rejection (strict mapping, bad value): retrying cannot
help, so the event fails at once with the item errors kept."""

OUTBOX_STARTUP_MAX_WAIT_SECONDS: Final[float] = 30.0
"""`python -m app.outbox run` waits for an unreachable node at startup with
1, 2, 4 ... s between tries, capped here; `run --once` exits 1 instead."""

# --- Hybrid retrieval (Phase 10: Reciprocal Rank Fusion of semantic + keyword) -------------
HYBRID_DEFAULT_CANDIDATE_DEPTH: Final[int] = 20
HYBRID_MAX_CANDIDATE_DEPTH: Final[int] = 100
"""Candidates taken from EACH strategy before fusion. Independent of top_k:
the fused list holds at most (candidates found by semantic + candidates found
by keyword) distinct chunks, and the response returns min(top_k, that) hits.
A top_k above the fused list length is NOT satisfied by fetching deeper."""

RRF_DEFAULT_K: Final[int] = 60
RRF_MIN_K: Final[int] = 1
RRF_MAX_K: Final[int] = 1000
"""Reciprocal Rank Fusion constant: fused score = sum over strategies of
1 / (k + rank). Small k makes top ranks dominate; large k flattens the
contribution curve so agreement between strategies matters more. 60 is the
value from the original RRF paper (Cormack, Clarke, Buettcher 2009)."""

# --- Reranking (Phase 11: cross-encoder second stage over a candidate pool) --------------------
RERANKER_MODEL_NAME: Final[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_MODEL_REVISION: Final[str] = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
"""Pinned Hugging Face commit of the cross-encoder (BERT, 6 layers, 384 hidden,
22.7 M parameters, trained on MS MARCO passage ranking). Chosen as the smallest
widely used English reranker that runs on this CPU; heavier rerankers are a
later, separately measured experiment."""

RERANKER_MODEL_FINGERPRINT: Final[str] = (
    "f9a2ce733f1d451644ab5637e897e274b0a2251d02360605d3b796e996aa8e3f"
)
"""SHA-256 over the (path, size, sha256) manifest of RERANKER_MODEL_FILES at the
pinned revision (same scheme as EMBEDDING_MODEL_FINGERPRINT)."""

RERANKER_MODEL_FILES: Final[tuple[str, ...]] = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)
"""Only these are downloaded and fingerprinted (the repo also ships
pytorch_model.bin, flax, ONNX and OpenVINO exports we don't use)."""

RERANKER_MODEL_PATH_ENV: Final[str] = "RERANKER_MODEL_PATH"
"""Optional: load the reranker from this local directory instead of the cache."""

RERANKER_ENABLED_ENV: Final[str] = "RERANKER_ENABLED"
"""Set to false/0/off to start without the reranker (POST /retrieval/rerank then
answers 503 reranker_unavailable). Default: enabled, loaded at startup, fail-fast."""

RERANKER_MAX_TOKENS: Final[int] = 512
"""Hard limit per (query, passage) pair, the three special tokens included
([CLS] query [SEP] passage [SEP]). The query is never truncated; the passage
is truncated to what remains, and every truncated pair is counted."""

RERANKER_OUTPUT: Final[str] = "raw_logit"
"""The score the API returns is the classification head's raw logit (one
unbounded real number per pair). sigmoid(logit) is reported alongside as
`sigmoid_score` for readability only: it is NOT a calibrated probability of
relevance. sentence-transformers' CrossEncoder applies a sigmoid by default
for single-label models; this service calls the transformers model directly
and verifies at load time that the head is a plain linear layer."""

RERANKER_BATCH_SIZE: Final[int] = 16
"""Pairs per forward pass inside the inference gate (measured on this machine:
16 was marginally fastest for 20-100 pairs at ~400 tokens; the difference to
8 or 32 is small). Bounds peak memory per request."""

RERANK_DEFAULT_CANDIDATE_DEPTH: Final[int] = 10
RERANK_MAX_CANDIDATE_DEPTH: Final[int] = 50
"""Candidates taken from each first-stage strategy before reranking. The pool is
the semantic top-N (candidates=semantic) or the union of the semantic and the
keyword top-N (candidates=hybrid, at most 2N pairs). Measured cost on this CPU:
roughly 80-90 ms per 400-token pair, so depth 50 on a hybrid pool (<= 100 pairs)
is several seconds. top_k slices the reranked pool and never fetches deeper."""

# --- Grounded answer generation (Phase 12: POST /rag/answer) --------------------------------------

LLM_PROVIDER_ENV: Final[str] = "LLM_PROVIDER"
"""Which provider the provider-independent LLM interface (app/llm.py) uses:
"gemini" (default) or "none" to start without generation (POST /rag/answer then
answers 503 llm_unavailable). Only the adapter module imports the vendor SDK."""

LLM_DEFAULT_PROVIDER: Final[str] = "gemini"

GEMINI_API_KEY_ENV: Final[str] = "GEMINI_API_KEY"
"""Read once at startup (environment, then .env), handed to the SDK client and
never stored anywhere else: not in app.state, not in logs, not in any response.
Unset = the service starts without generation (503 per request)."""

GEMINI_MODEL_ENV: Final[str] = "GEMINI_MODEL"
GEMINI_DEFAULT_MODEL: Final[str] = "gemini-3.5-flash-lite"

LLM_TIMEOUT_SECONDS: Final[float] = 30.0
"""Per-request provider timeout. The google-genai SDK takes milliseconds
(HttpOptions.timeout); the adapter converts and sets retry attempts to 1, so a
slow provider surfaces as 504 llm_timeout after exactly one attempt."""

LLM_MAX_CONCURRENT_REQUESTS: Final[int] = 2
"""Provider calls in flight at once (asyncio semaphore in the handler). Beyond
that, requests wait; the wait is reported as timings_ms.generation_queue."""

LLM_MAX_OUTPUT_TOKENS: Final[int] = 1024
"""Output allowance: the model is capped here, and the same number is reserved
in the context budget so a long answer still fits the model's window."""

RAG_DEFAULT_TOP_K: Final[int] = 5
RAG_MAX_TOP_K: Final[int] = 10
"""Chunks retrieved as candidate evidence (semantic default per review)."""

RAG_CONTEXT_TOKEN_BUDGET: Final[int] = 6000
"""ESTIMATED generation-model tokens for the whole prompt: system instruction,
evidence blocks (metadata + text), question and the output allowance. It is a
planning estimate, not a guaranteed hard limit: the estimate is the embedding
tokenizer's stored chunk token counts (or chars / 4 for other text) multiplied
by RAG_TOKEN_SAFETY_FACTOR, because the generation model's tokenizer differs
and an exact count would cost one extra provider round trip per request. The
provider's real prompt_token_count is reported in every response so the
factor can be calibrated. Evidence is added in rank order and stops at the
first chunk that does not fit; nothing is silently dropped."""

RAG_TOKEN_SAFETY_FACTOR: Final[float] = 1.3

# --- Financial documents (Phase 14: POST /financial/salary-slip/extract) ------------------------

OCR_TESSDATA_PATH_ENV: Final[str] = "OCR_TESSDATA_PATH"
"""Folder holding `<language>.traineddata` for the Tesseract engine that ships
inside the PyMuPDF wheel (no external binary). Read at startup (environment,
then .env); TESSDATA_PREFIX is honoured as a fallback. Unset = the service
starts without OCR: native PDFs are still processed, a page that needs OCR
answers 503 ocr_unavailable. Set but missing the language file = startup error."""

OCR_TESSDATA_FALLBACK_ENV: Final[str] = "TESSDATA_PREFIX"
OCR_LANGUAGE: Final[str] = "eng"
OCR_DPI: Final[int] = 300
"""Rendering resolution for OCR. 300 DPI measured at ~450-580 ms per A4 page on
the development machine; a 300 DPI RGB render of an A4 page is ~25 MB."""

OCR_MAX_PIXELS: Final[int] = 30_000_000
"""Largest raster a page may need at OCR_DPI (width × height in pixels, from the
page's declared size). A4 at 300 DPI is ~8.7 MP, A3 ~17.4 MP; a PDF may declare a
page of 200 × 200 inches (3.6 GP at 300 DPI), which must be refused before
rendering, not discovered as an out-of-memory. Checked before OCR availability."""

OCR_MAX_WAITING: Final[int] = 4
OCR_WAIT_TIMEOUT_SECONDS: Final[float] = 60.0
"""Second InferenceGate instance for the financial page reader: one document at
a time, a bounded waiting line, acquire and release inside the worker thread.
Mutual exclusion with the document pipeline comes from app/pdf_lock.py, not
from this gate; the gate only bounds the queue."""

FINDOC_MAX_PAGES: Final[int] = 5
"""Salary slips are one or two pages; the cap bounds OCR time (MuPDF OCR cannot
be interrupted once started) and the prompt size."""

FINDOC_MAX_OUTPUT_TOKENS: Final[int] = 2048

# --- Bank statements (Phase 15: POST /financial/bank-statement/extract) ------------------------

BANKSTMT_MAX_PAGES: Final[int] = 80
BANKSTMT_MAX_OCR_PAGES: Final[int] = 40
"""Scanned pages per request (native pages do not count); refused with 422 before rendering."""
BANKSTMT_READ_BATCH: Final[int] = 10
"""Pages read per lock hold: a long scan releases the global PyMuPDF lock between batches."""
BANKSTMT_MAX_TRANSACTIONS: Final[int] = 5000
BANKSTMT_REQUEST_DEADLINE_SECONDS: Final[float] = 120.0
"""SOFT processing deadline: checked before every stage and batch, never mid-OCR or
mid-provider-call (neither can be interrupted). A request that runs out of time
returns 200 with status "partial" and names the unfinished stages. Not a
guaranteed wall-clock bound."""
BANKSTMT_MAX_FALLBACK_PAGES: Final[int] = 5
BANKSTMT_CLASSIFY_BATCH: Final[int] = 40
BANKSTMT_MAX_PROVIDER_CALLS: Final[int] = 15
"""Fallback and classification calls together, per request."""
BANKSTMT_MAX_OUTPUT_TOKENS: Final[int] = 4096
"""Output allowance for the extraction call: line items with source references
need more room than a grounded answer."""

# --- Salary-slip ↔ bank-credit matching (Phase 16) -------------------------------------------------
# Deterministic, no provider call. The window is anchored on the last day of the slip's pay period:
# [anchor − days_before, anchor + days_after]. −5/+15 is an EXPERIMENTAL default (salaries are often
# credited in the last days of the month or the first two weeks after it); it has not been calibrated
# on real payroll data. Both bounds can be overridden per request within the maxima below.
SALARY_MATCH_DAYS_BEFORE: Final[int] = 5
SALARY_MATCH_DAYS_AFTER: Final[int] = 15
SALARY_MATCH_MAX_DAYS_BEFORE: Final[int] = 31
SALARY_MATCH_MAX_DAYS_AFTER: Final[int] = 45

# --- Agent layer (Phase 17) -------------------------------------------------------------------------
# A bounded tool-calling loop over the financial tools. The model chooses which tool to call; every
# number comes from deterministic code over the documents the CALLER submitted with the request.
AGENT_MAX_TURNS: Final[int] = 6
"""Model calls per request, including the one that submits the findings."""
AGENT_MAX_TOOL_CALLS: Final[int] = 8
"""Executed data-tool calls per request (submit_findings is not counted: it ends the loop)."""
AGENT_MAX_OUTPUT_TOKENS: Final[int] = 2048
AGENT_DEADLINE_SECONDS: Final[float] = 90.0
"""SOFT: checked before each model call, never interrupts one (same rule as the bank-statement deadline)."""
AGENT_TX_PAGE_MAX: Final[int] = 20
"""bank_transactions returns at most this many rows per call."""
AGENT_TX_PAGE_DEFAULT: Final[int] = 10
AGENT_DESCRIPTION_MAX_CHARS: Final[int] = 80
"""Narrations are cut to this length in tool results (marked with a trailing '…')."""
AGENT_TOOL_RESULT_MAX_CHARS: Final[int] = 8000
"""Safety net: a tool result whose JSON is longer is replaced by an error, never silently truncated."""
AGENT_MAX_FINDINGS: Final[int] = 10
# The same rejected submit_findings call this many times ends the run with stopped_reason "no_progress"
# (the first repeat is answered with a warning). Turn and tool budgets are unchanged.
AGENT_MAX_IDENTICAL_REJECTIONS: Final[int] = 3
AGENT_QUESTION_MAX_CHARS: Final[int] = 500
# policy_lookup (agent + RAG): semantic retrieval over the committed fictional policy corpus only, no generation.
AGENT_POLICY_CORPUS_DIR: Final[Path] = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "corpus" / "pdf"
"""The tool searches only the stored documents whose PDF sha256 equals one of these files (never other uploads)."""
AGENT_POLICY_EXPECTED_DOCUMENTS: Final[int] = 8
AGENT_POLICY_TOP_K_DEFAULT: Final[int] = 3
AGENT_POLICY_TOP_K_MAX: Final[int] = 5
AGENT_POLICY_MAX_LOOKUPS: Final[int] = 3
"""policy_lookup calls per request, counted inside AGENT_MAX_TOOL_CALLS."""
AGENT_POLICY_QUERY_MIN_CHARS: Final[int] = 3
AGENT_POLICY_QUERY_MAX_CHARS: Final[int] = 200
AGENT_POLICY_CHUNK_MAX_CHARS: Final[int] = 1500
"""Chunk text shown to the model is cut here (marked text_truncated); quotes are checked against the text shown."""
AGENT_POLICY_RESULT_MAX_CHARS: Final[int] = 10000
"""policy_lookup's own result limit (five passages do not fit the 8000 of the financial tools)."""
AGENT_POLICY_QUOTE_MIN_CHARS: Final[int] = 20
AGENT_POLICY_QUOTE_MAX_CHARS: Final[int] = 300
# Persistent assessments with human review (Phase 20): LangGraph PostgreSQL checkpointer + our own lifecycle table.
# Synthetic data and local development only (loopback routes, loopback database host, explicit attestation).
ASSESSMENT_RETENTION_DAYS_ENV: Final[str] = "ASSESSMENT_RETENTION_DAYS"
ASSESSMENT_RETENTION_DAYS_DEFAULT: Final[int] = 30
"""Rows, reviews and checkpoints (incl. the submitted documents) are purged this many days after creation."""
ASSESSMENT_LEASE_SECONDS: Final[int] = 300
"""A claimed run renews its lease every third of this; an expired lease means the process died."""
ASSESSMENT_MAX_ATTEMPTS: Final[int] = 3
"""Claims since the last stable state; past it the assessment fails instead of crash-looping."""
ASSESSMENT_MAX_RUNNING: Final[int] = 2
ASSESSMENT_MAX_REVISIONS: Final[int] = 2
ASSESSMENT_REVISION_TURNS: Final[int] = 3
ASSESSMENT_REVISION_TOOL_CALLS: Final[int] = 4
ASSESSMENT_SWEEP_SECONDS: Final[float] = 30.0
"""Recovery sweep (expired leases, queued rows without a task); also runs once at startup."""
ASSESSMENT_PURGE_SECONDS: Final[float] = 3600.0
ASSESSMENT_COMMENT_MAX_CHARS: Final[int] = 1000
ASSESSMENT_CHECKPOINT_POOL_MAX: Final[int] = 4
ASSESSMENT_CHECKPOINT_TABLES: Final[tuple[str, ...]] = ("checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations")
"""Created by langgraph-checkpoint-postgres setup() during `python -m app.db migrate`; checked at startup."""
# Which orchestrator sequences the agent's turns (Phase 18). Both run the same step functions
# (app/agent/loop.py) and are held to identical results by tests/test_agent_parity.py.
AGENT_ORCHESTRATOR_ENV: Final[str] = "AGENT_ORCHESTRATOR"
AGENT_ORCHESTRATORS: Final[tuple[str, ...]] = ("manual", "langgraph")
AGENT_DEFAULT_ORCHESTRATOR: Final[str] = "langgraph"
"""Read once at startup (environment, then .env); an unknown value stops the startup. "manual" keeps the
Phase 17 loop available as the comparison baseline."""
