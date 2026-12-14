"""API request and response models."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.config import (
    HYBRID_DEFAULT_CANDIDATE_DEPTH,
    HYBRID_MAX_CANDIDATE_DEPTH,
    QUERY_MAX_CHARS,
    RAG_DEFAULT_TOP_K,
    RAG_MAX_TOP_K,
    RERANK_DEFAULT_CANDIDATE_DEPTH,
    RERANK_MAX_CANDIDATE_DEPTH,
    RRF_DEFAULT_K,
    RRF_MAX_K,
    RRF_MIN_K,
    SEARCH_DEFAULT_TOP_K,
    SEARCH_MAX_DOCUMENT_IDS,
    SEARCH_MAX_TOP_K,
)


class PageResult(BaseModel):
    page_number: int = Field(ge=1, description="1-based page index in document order.")
    text: str = Field(description="Selectable text extracted from the page.")
    needs_ocr: bool = Field(
        description="Preliminary hint that the page likely needs OCR."
    )


class ExtractionResponse(BaseModel):
    filename: str | None
    page_count: int
    pages: list[PageResult]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


# --- Chunking -----------------------------------------------------------------------


class SourceSegmentModel(BaseModel):
    kind: Literal["source"] = "source"
    role: Literal["body", "overlap"] = Field(
        description="'overlap' repeats text from the previous chunk; still traced "
        "to its original page offsets."
    )
    page_number: int
    start: int = Field(description="Offset into that page's extracted text.")
    end: int
    chunk_start: int = Field(description="Offset into this chunk's text.")
    chunk_end: int


class SeparatorSegmentModel(BaseModel):
    kind: Literal["separator"] = "separator"
    text: str = Field(description="Inserted during assembly; not source text.")
    chunk_start: int
    chunk_end: int


SegmentModel = Annotated[
    SourceSegmentModel | SeparatorSegmentModel, Field(discriminator="kind")
]


class HeadingRefModel(BaseModel):
    text: str
    level: int
    page_number: int
    start: int
    end: int
    method: Literal["font_size"]


class ChunkModel(BaseModel):
    chunk_id: str
    index: int
    text: str
    page_start: int
    page_end: int
    segments: list[SegmentModel]
    heuristic_headings: list[HeadingRefModel] = Field(
        description="Best-effort font-size heuristic, outermost first. Not "
        "guaranteed to be correct or complete; empty when none detected."
    )
    token_count: int | None = Field(
        default=None,
        description="Exact embedding-model token count of `text`, special tokens "
        "included. Only set when chunk_by=tokens.",
    )


class SkippedPageModel(BaseModel):
    page_number: int
    reason: Literal["no_extractable_text"]
    needs_ocr: bool


class ChunkingConfigModel(BaseModel):
    max_chars: int
    overlap_chars: int


class TokenChunkingConfigModel(BaseModel):
    target_tokens: int
    max_tokens: int
    overlap_tokens: int


class ChunkingResponse(BaseModel):
    filename: str | None
    page_count: int
    config: ChunkingConfigModel | TokenChunkingConfigModel = Field(
        description="Echo of the effective sizing config; its keys show the mode "
        "(chars or tokens)."
    )
    chunks: list[ChunkModel]
    skipped_pages: list[SkippedPageModel]
    ocr_flagged_pages: list[int] = Field(
        description="Pages that were chunked but flagged needs_ocr."
    )


# --- Embeddings -----------------------------------------------------------------------


class ModelSummary(BaseModel):
    """Enough to tell which model produced a vector; the full identity is at
    GET /embeddings/model."""

    name: str
    revision: str | None = Field(description="Pinned commit, only when the file fingerprint proves it.")
    revision_verified: bool
    fingerprint: str
    dimension: int


class EmbeddedChunkModel(ChunkModel):
    embedding: list[float] = Field(description="Unit-length float32 vector, full precision.")


class EmbedDocumentResponse(BaseModel):
    filename: str | None
    page_count: int
    config: TokenChunkingConfigModel
    model: ModelSummary
    chunks: list[EmbeddedChunkModel]
    skipped_pages: list[SkippedPageModel]
    ocr_flagged_pages: list[int]


class QueryEmbeddingRequest(BaseModel):
    query: str = Field(
        max_length=QUERY_MAX_CHARS,
        description="Search text. The retrieval instruction is added by the server.",
    )


class QueryEmbeddingResponse(BaseModel):
    query: str
    token_count: int = Field(description="Tokens the model received: instruction and special tokens included.")
    model: ModelSummary
    embedding: list[float]


class ModelIdentityModel(BaseModel):
    name: str
    source: Literal["hub", "local_path"]
    revision: str | None
    revision_verified: bool
    fingerprint: str
    dimension: int
    max_tokens: int
    special_tokens_per_input: int
    pooling: str
    normalized: bool
    query_instruction: str
    library_versions: dict[str, str]


class ChunkingDefaultsModel(BaseModel):
    target_tokens: int
    max_tokens: int
    overlap_tokens: int


class LimitsModel(BaseModel):
    passage_content_budget: int = Field(description="Most tokens a passage may contribute (limit minus special tokens).")
    query_content_budget: int = Field(description="Most tokens a query may contribute (limit minus special tokens and instruction).")
    batch_size: int
    chunking_defaults: ChunkingDefaultsModel


class InferenceStatsModel(BaseModel):
    max_waiting: int
    wait_timeout_seconds: float
    active: int = Field(description="Requests currently computing (0 or 1).")
    waiting: int = Field(description="Requests currently waiting for the slot.")


class ModelInfoResponse(BaseModel):
    model: ModelIdentityModel
    limits: LimitsModel
    inference: InferenceStatsModel


# --- Persistence ------------------------------------------------------------------------


class StoredModelModel(BaseModel):
    """The model that produced a stored document's vectors (its vector space)."""

    name: str
    revision: str | None
    fingerprint: str
    dimension: int


class StoredDocumentModel(BaseModel):
    document_id: UUID
    sha256: str = Field(description="SHA-256 of the uploaded PDF bytes; UNIQUE per document.")
    filename: str | None
    byte_size: int
    page_count: int
    chunk_count: int
    config: TokenChunkingConfigModel
    chunker_version: str = Field(
        description="The chunking algorithm that produced the stored chunks (app.config.CHUNKER_VERSION at ingest time)."
    )
    model: StoredModelModel
    skipped_pages: list[SkippedPageModel]
    ocr_flagged_pages: list[int]
    created_at: datetime


class IndexingEventModel(BaseModel):
    """The document's latest Elasticsearch indexing request (index_outbox row).
    Written in the same transaction as the document; processed by a separate
    worker (python -m app.outbox run), so a fresh ingest is always `pending`."""

    event_id: int
    status: str = Field(description="pending | processing | done | failed")
    attempts: int


class IngestResponse(StoredDocumentModel):
    created: bool = Field(description="False when an identical PDF was already stored.")
    note: str | None = Field(
        default=None,
        description="Set for duplicates: the existing document is returned unchanged, "
        "and whether the requested chunking config / model matched the stored ones.",
    )
    indexing: IndexingEventModel | None = Field(
        default=None,
        description="Keyword-index synchronization state of this document (None only for rows that predate the outbox and were never backfilled).",
    )


class StoredChunkModel(BaseModel):
    chunk_id: UUID
    index: int
    text: str
    page_start: int
    page_end: int
    segments: list[SegmentModel]
    heuristic_headings: list[HeadingRefModel]
    token_count: int
    embedding: list[float] | None = Field(
        default=None, description="Only with ?include_embeddings=true."
    )


class DocumentDetailResponse(StoredDocumentModel):
    chunks: list[StoredChunkModel]


class DocumentListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    documents: list[StoredDocumentModel]


# --- Retrieval -----------------------------------------------------------------------------


class SearchRequest(BaseModel):
    query: str = Field(max_length=QUERY_MAX_CHARS, description="Search text; the retrieval instruction is added server-side.")
    top_k: int = Field(default=SEARCH_DEFAULT_TOP_K, ge=1, le=SEARCH_MAX_TOP_K)
    document_ids: list[UUID] | None = Field(
        default=None,
        min_length=1,
        max_length=SEARCH_MAX_DOCUMENT_IDS,
        description="Restrict the search to these documents. Omit (or null) to search everything; "
        "an empty list is rejected rather than silently searching the whole corpus.",
    )


class SearchDocumentModel(BaseModel):
    filename: str | None
    sha256: str
    created_at: datetime


class SearchHitModel(BaseModel):
    rank: int
    score: float = Field(
        description="Cosine similarity (1 - cosine distance), in [-1, 1]; higher is closer. Unit-length embeddings of "
        "natural text in practice score above 0, but the range is not [0, 1]. No threshold is applied."
    )
    chunk_id: UUID
    document_id: UUID
    index: int
    text: str
    token_count: int
    page_start: int
    page_end: int
    heuristic_headings: list[HeadingRefModel]
    segments: list[SegmentModel]
    document: SearchDocumentModel


class CorpusModel(BaseModel):
    compatible_documents: int = Field(description="Documents embedded by the loaded model (within the filter).")
    incompatible_documents: int = Field(description="Documents embedded by another model; never compared.")
    candidate_chunks: int = Field(description="Chunks that competed for the top_k.")


class SearchResponse(BaseModel):
    query: str
    query_token_count: int
    model: ModelSummary
    top_k: int
    document_ids: list[UUID] | None
    corpus: CorpusModel
    results: list[SearchHitModel]


# --- Keyword retrieval (Elasticsearch BM25) ---------------------------------------------------


class KeywordSearchRequest(BaseModel):
    query: str = Field(
        max_length=QUERY_MAX_CHARS,
        description="Search text, analyzed by Elasticsearch (no embedding, no token budget). Blank is rejected.",
    )
    top_k: int = Field(default=SEARCH_DEFAULT_TOP_K, ge=1, le=SEARCH_MAX_TOP_K)
    document_ids: list[UUID] | None = Field(
        default=None,
        min_length=1,
        max_length=SEARCH_MAX_DOCUMENT_IDS,
        description="Same rules as /retrieval/search: omit or null for everything; an empty list is rejected.",
    )


class KeywordHitModel(SearchHitModel):
    score: float = Field(description="BM25 relevance score from Elasticsearch. Unbounded, corpus-dependent, not comparable with cosine similarity.")


class KeywordIndexModel(BaseModel):
    name: str
    analyzer: str
    fields: list[str] = Field(description="multi_match fields with boosts, e.g. ['text', 'headings^2'].")
    mapping_fingerprint: str = Field(description="SHA-256 of the index settings + mapping the code expects (stored in the index _meta when created by scripts/index_chunks.py).")


class KeywordCorpusModel(BaseModel):
    documents: int = Field(description="Documents in PostgreSQL within the filter (any embedding model).")
    stored_chunks: int = Field(description="Their chunks in PostgreSQL (the source of truth).")
    indexed_chunks: int = Field(description="Chunks in the Elasticsearch index within the filter. Differs from stored_chunks when the index is behind (not re-indexed) or ahead (chunks deleted from PostgreSQL but not from the index).")
    index_total_chunks: int = Field(description="Every chunk in the index, filter ignored. Unrelated indexed documents still shape BM25 statistics (IDF, average length).")
    matching_hits: int = Field(description="Chunks matching the query within the filter, before top_k (exact count).")
    stale_hits_dropped: int = Field(description="Ranked hits whose chunk no longer exists in PostgreSQL; removed from results, ranks renumbered.")


class KeywordSearchResponse(BaseModel):
    query: str
    strategy: Literal["bm25"] = "bm25"
    top_k: int
    document_ids: list[UUID] | None
    index: KeywordIndexModel
    corpus: KeywordCorpusModel
    results: list[KeywordHitModel]


# --- Hybrid retrieval (Reciprocal Rank Fusion of semantic + keyword) ------------------------------


class HybridSearchRequest(BaseModel):
    query: str = Field(max_length=QUERY_MAX_CHARS, description="Search text. Embedded for the semantic side (token budget applies), analyzed by Elasticsearch for the keyword side. Blank is rejected.")
    top_k: int = Field(
        default=SEARCH_DEFAULT_TOP_K, ge=1, le=SEARCH_MAX_TOP_K,
        description="Fused hits to return. Independent of candidate_depth: at most min(top_k, fused_candidates) hits come back; "
        "a larger top_k never fetches deeper candidates.",
    )
    document_ids: list[UUID] | None = Field(
        default=None, min_length=1, max_length=SEARCH_MAX_DOCUMENT_IDS,
        description="Restrict both strategies to these documents. Omit (or null) to search everything; an empty list is rejected.",
    )
    candidate_depth: int = Field(
        default=HYBRID_DEFAULT_CANDIDATE_DEPTH, ge=1, le=HYBRID_MAX_CANDIDATE_DEPTH,
        description="Candidates requested from EACH strategy before fusion (semantic top-N, keyword top-N).",
    )
    rrf_k: int = Field(default=RRF_DEFAULT_K, ge=RRF_MIN_K, le=RRF_MAX_K, description="RRF constant: each strategy adds 1 / (rrf_k + rank).")
    allow_degraded: bool = Field(
        default=True,
        description="When Elasticsearch is not configured, unreachable or has no index: true = answer 200 with semantic-only fusion "
        "and degraded=true; false = answer the keyword 503 instead. Unexpected errors are never degraded.",
    )


class ContributionModel(BaseModel):
    rank: int = Field(description="Rank within this strategy's candidate list, after dropping stale ids and duplicates (1-based, compact).")
    score: float = Field(description="The strategy's own score: cosine similarity in [-1, 1], or BM25 (unbounded).")
    rrf: float = Field(description="1 / (rrf_k + rank): this strategy's share of the fused score.")


class HybridHitModel(SearchHitModel):
    score: float = Field(description="Fused RRF score: the sum of the strategy contributions. Not comparable with cosine or BM25 values.")
    contributions: dict[str, ContributionModel | None] = Field(
        description="Per strategy ('semantic', 'keyword'): rank, raw score and RRF term, or null when the strategy did not return this chunk (or was unavailable)."
    )


class SemanticStrategyModel(BaseModel):
    status: str = Field(description="'ok' (semantic is required: any failure is an error response, never degraded).")
    requested_depth: int
    candidates: int = Field(description="Distinct candidates actually returned (may be below requested_depth on a small corpus).")
    latency_ms: float = Field(description="Server-side: embedding (through the inference gate) + SQL search.")
    query_token_count: int
    corpus: CorpusModel


class KeywordStrategyModel(BaseModel):
    status: str = Field(description="'ok', 'not_configured', 'unavailable' or 'index_missing'. Anything but 'ok' means degraded.")
    requested_depth: int
    candidates: int = Field(description="Distinct live candidates used in fusion (after dropping stale ids and duplicates); 0 when not ok.")
    stale_hits_dropped: int = Field(description="Ranked ids that no longer exist in PostgreSQL; dropped BEFORE fusion, ranks renumbered.")
    latency_ms: float = Field(description="Server-side: the Elasticsearch calls (search + counts).")
    corpus: KeywordCorpusModel | None = Field(description="Index synchronization diagnostics (stored vs indexed vs index total); null when not ok.")
    index: KeywordIndexModel | None
    error_code: str | None = Field(default=None, description="The 503 code this would have been without allow_degraded.")
    error_message: str | None = None


class FusionModel(BaseModel):
    method: str = "rrf"
    k: int
    candidate_depth: int
    fused_candidates: int = Field(description="Distinct chunks in the fused list before slicing to top_k.")
    both_strategies: int = Field(description="Fused candidates returned by both strategies.")
    model_fingerprint_filter: bool = Field(description="Keyword candidates were restricted to documents embedded by the loaded model (always true for hybrid).")


class HybridSearchResponse(BaseModel):
    query: str
    top_k: int
    document_ids: list[UUID] | None
    model: ModelSummary
    fusion: FusionModel
    degraded: bool = Field(description="True when the keyword strategy was not available and the results are semantic-only.")
    strategies: dict[str, SemanticStrategyModel | KeywordStrategyModel]
    results: list[HybridHitModel]


# --- Reranking (cross-encoder second stage over a candidate pool) ------------------------------------


class RerankRequest(BaseModel):
    query: str = Field(max_length=QUERY_MAX_CHARS, description="Search text. Embedded for the first stage (its token budget applies) and paired with every candidate for the reranker (its own budget applies; the query is never truncated). Blank is rejected.")
    top_k: int = Field(
        default=SEARCH_DEFAULT_TOP_K, ge=1, le=SEARCH_MAX_TOP_K,
        description="Reranked hits to return: at most min(top_k, pool_size). A larger top_k never fetches deeper candidates.",
    )
    document_ids: list[UUID] | None = Field(
        default=None, min_length=1, max_length=SEARCH_MAX_DOCUMENT_IDS,
        description="Restrict the first stage to these documents. Omit (or null) for everything; an empty list is rejected.",
    )
    candidates: Literal["semantic", "hybrid"] = Field(
        default="semantic",
        description="Candidate pool: 'semantic' = the semantic top-N; 'hybrid' = the union of the semantic top-N and the keyword top-N "
        "(deduplicated by chunk id, stale keyword ids dropped, ordered by RRF for the pool_rank diagnostic).",
    )
    candidate_depth: int = Field(
        default=RERANK_DEFAULT_CANDIDATE_DEPTH, ge=1, le=RERANK_MAX_CANDIDATE_DEPTH,
        description="Candidates requested from EACH first-stage strategy (N). The reranker scores at most N (semantic) or 2N (hybrid) pairs.",
    )
    rrf_k: int = Field(default=RRF_DEFAULT_K, ge=RRF_MIN_K, le=RRF_MAX_K, description="RRF constant for the hybrid pool order (pool_rank); does not affect the reranked order.")
    allow_degraded: bool = Field(
        default=True,
        description="candidates=hybrid only: when Elasticsearch is not configured, unreachable or has no index, true = rerank the semantic pool "
        "and answer degraded=true; false = answer the keyword 503. Unexpected errors are never degraded.",
    )


class CandidateRanksModel(BaseModel):
    pool_rank: int = Field(description="Position in the candidate pool BEFORE reranking (semantic rank for a semantic pool; RRF order for a hybrid pool).")
    semantic_rank: int | None = Field(description="Rank in the semantic top-N, or null when the semantic search did not return this chunk.")
    semantic_score: float | None = Field(description="Cosine similarity in [-1, 1], or null.")
    keyword_rank: int | None = Field(description="Rank in the keyword top-N after dropping stale ids and duplicates, or null (semantic pool, degraded, or not returned).")
    keyword_score: float | None = Field(description="BM25 score (unbounded), or null.")


class RerankHitModel(SearchHitModel):
    score: float = Field(description="The cross-encoder's RAW LOGIT for (query, chunk text): one unbounded real number, higher = more relevant, not comparable across queries and not a probability.")
    sigmoid_score: float = Field(description="sigmoid(score), in (0, 1), for readability only. NOT a calibrated probability of relevance.")
    candidate: CandidateRanksModel
    passage_tokens: int = Field(description="Content tokens of the chunk text under the reranker's tokenizer, before any truncation.")
    truncated: bool = Field(description="True when query + chunk exceeded the reranker's limit and the chunk text was cut (the query never is).")


class PoolEntryModel(BaseModel):
    """One candidate of the full pool with its first-stage ranks and its reranked
    position, so a caller (the evaluation runner) can measure the pool itself
    independently of top_k. Carries identity and headings, not the chunk text."""

    chunk_id: UUID
    document_id: UUID
    index: int
    document: SearchDocumentModel
    heuristic_headings: list[HeadingRefModel]
    candidate: CandidateRanksModel
    rerank_rank: int = Field(description="Position after reranking (1 = best); results[] is the first top_k of this order.")
    score: float = Field(description="Raw logit.")
    sigmoid_score: float
    passage_tokens: int
    truncated: bool


class RerankerSummary(BaseModel):
    name: str
    revision: str | None
    revision_verified: bool
    fingerprint: str
    max_tokens: int
    output: str = Field(description="'raw_logit': what `score` is (verified at load time).")


class RerankStatsModel(BaseModel):
    pairs_scored: int = Field(description="Pairs sent to the reranker = pool_size (0 means no inference ran).")
    truncated_pairs: int = Field(description="Pairs whose chunk text was cut to fit max_tokens (the query is never cut).")
    query_tokens: int = Field(description="Content tokens of the query under the reranker's tokenizer.")
    query_budget: int = Field(description="Most content tokens a query may have: max_tokens minus pair special tokens minus 1.")
    max_tokens: int
    batch_size: int = Field(description="Pairs per forward pass.")
    batches: int
    queue_wait_ms: float = Field(description="Time spent waiting for the shared inference slot before the reranker started.")
    inference_ms: float = Field(description="Preparation + forward passes over all batches, inside the inference slot.")


class CandidatePoolModel(BaseModel):
    source: Literal["semantic", "hybrid"]
    requested_depth: int
    pool_size: int = Field(description="Distinct candidates actually reranked (<= depth for semantic, <= 2*depth for hybrid).")
    rrf_k: int | None = Field(description="RRF constant used for the hybrid pool order; null for a semantic pool.")
    both_strategies: int = Field(description="Pool candidates returned by both strategies (0 for a semantic pool).")
    semantic: SemanticStrategyModel
    keyword: KeywordStrategyModel | None = Field(description="null for a semantic pool; for a hybrid pool its status says whether the pool is degraded.")


class RerankResponse(BaseModel):
    query: str
    top_k: int
    document_ids: list[UUID] | None
    model: ModelSummary = Field(description="The embedding model of the first stage.")
    reranker: RerankerSummary
    candidates: CandidatePoolModel
    degraded: bool = Field(description="True when a hybrid pool fell back to semantic-only candidates.")
    rerank: RerankStatsModel
    pool: list[PoolEntryModel] = Field(description="Every candidate, in reranked order, with first-stage ranks: the full evidence behind results[].")
    results: list[RerankHitModel]


class RerankerIdentityModel(BaseModel):
    name: str
    source: Literal["hub", "local_path"]
    revision: str | None
    revision_verified: bool
    fingerprint: str
    max_tokens: int
    special_tokens_per_pair: int
    output: str
    library_versions: dict[str, str]


class RerankerLimitsModel(BaseModel):
    query_content_budget: int
    batch_size: int
    default_candidate_depth: int
    max_candidate_depth: int


class RerankerInfoResponse(BaseModel):
    model: RerankerIdentityModel
    limits: RerankerLimitsModel
    inference: InferenceStatsModel = Field(description="The inference gate is shared with the embedding model.")


# --- Grounded answers (Phase 12: POST /rag/answer) --------------------------------------------------

RetrievalStrategy = Literal["semantic", "hybrid", "rerank"]
AnswerStatusLiteral = Literal["answered", "partially_answered", "insufficient_evidence"]


class AnswerRequest(BaseModel):
    question: str = Field(max_length=QUERY_MAX_CHARS, description="The user's question. Blank is rejected. Passed to retrieval as the query.")
    top_k: int = Field(default=RAG_DEFAULT_TOP_K, ge=1, le=RAG_MAX_TOP_K, description="Chunks retrieved as candidate evidence.")
    strategy: RetrievalStrategy = Field(
        default="semantic",
        description="First stage: semantic (default, POST /retrieval/search), hybrid (RRF of semantic + keyword, degradable), "
        "or rerank (cross-encoder over the semantic pool at the default depth).",
    )
    document_ids: list[UUID] | None = Field(default=None, min_length=1, max_length=SEARCH_MAX_DOCUMENT_IDS,
                                            description="Restrict retrieval to these documents; an empty list is rejected.")
    include_evidence_text: bool = Field(default=False, description="Return the chunk text of every retrieved chunk in evidence[].text "
                                        "(the exact text shown to the model for included chunks). Off by default: evaluation tooling only.")


class CitationDocumentModel(BaseModel):
    filename: str | None
    sha256: str


class CitationModel(BaseModel):
    evidence_id: str
    chunk_id: UUID
    document_id: UUID
    index: int = Field(description="chunk_index within the document.")
    rank: int = Field(description="Retrieval rank of the cited chunk.")
    score: float = Field(description="The retrieval strategy's score for the cited chunk (cosine, RRF or logit).")
    document: CitationDocumentModel | None = Field(description="Authoritative metadata read from PostgreSQL after generation; null if the document was deleted meanwhile.")
    page_start: int
    page_end: int
    headings: list[str]
    quote: str | None = Field(description="The model's verbatim excerpt, if it gave one.")
    quote_verified: bool | None = Field(description="True if the quote occurs in the cited chunk's text (whitespace/case normalized); null without a quote. Not a faithfulness check.")
    source: Literal["structured", "inline", "both"] = Field(description="Where the model referenced this evidence: the citations list, the answer text, or both.")
    resolved: bool = Field(description="False if the chunk no longer exists in PostgreSQL (deleted during generation); the evidence shown to the model is still described.")


class ConflictModel(BaseModel):
    evidence_ids: list[str] = Field(description="Supplied evidence ids whose text disagrees on the asked point (at least two).")
    description: str | None = Field(description="The model's one-sentence description of what differs.")


class VerificationModel(BaseModel):
    model_status: AnswerStatusLiteral = Field(description="The status the model returned, before validation.")
    citations_supplied: int
    citations_valid: int
    citations_invalid: list[str]
    inline_references: list[str]
    inline_invalid: list[str]
    quotes_checked: int
    quotes_verified: int
    quotes_unverified: list[str]
    downgraded: bool = Field(description="True when validation replaced the model's status with insufficient_evidence.")
    downgraded_reason: str | None
    fields_dropped: list[str]
    conflicts_reported: int = Field(description="Conflicts between evidence blocks the model reported, after dropping entries with fewer than two valid ids.")
    conflicts_invalid: list[str] = Field(description="Evidence ids in the conflicts list that were not supplied (the answer is then downgraded like any invalid reference).")
    conflicts_dropped: int
    status_adjusted: bool = Field(description="True when an 'answered' status was changed to partially_answered because the model reported conflicting evidence.")
    status_adjusted_reason: str | None
    citations_resolved: int = Field(description="Citations whose chunk still exists in PostgreSQL: document, pages and headings come from the database.")
    citations_unresolved: list[str] = Field(description="Evidence ids whose chunk was deleted between retrieval and resolution. The citation is still returned, described from the evidence the model saw, with resolved=false and document=null; it is not a currently available source.")
    faithfulness: Literal["not_verified"] = Field(description="Whether the answer's claims follow from the evidence is NOT checked in this phase.")


class EvidenceSummaryModel(BaseModel):
    evidence_id: str | None = Field(description="E<n> for chunks shown to the model; null for retrieved chunks left out of the context.")
    chunk_id: UUID
    document_id: UUID
    index: int
    rank: int
    score: float
    document: SearchDocumentModel
    page_start: int
    page_end: int
    headings: list[str]
    token_count: int = Field(description="Stored embedding-tokenizer count of the chunk text.")
    estimated_tokens: int = Field(description="Generation-model estimate for the block incl. metadata, safety factor applied.")
    included: bool
    cited: bool
    omitted_reason: str | None
    text: str | None = Field(default=None, description="Chunk text, only when include_evidence_text was requested; null otherwise.")


class ContextBudgetModel(BaseModel):
    budget_tokens: int
    safety_factor: float
    system: int
    question: int
    evidence: int
    output_allowance: int
    total: int = Field(description="Estimated prompt + output tokens; an estimate, not a guaranteed limit.")


class ContextModel(BaseModel):
    retrieved: int
    included: int
    omitted: int
    estimate: ContextBudgetModel


class RetrievalSummaryModel(BaseModel):
    strategy: RetrievalStrategy
    top_k: int
    returned: int
    degraded: bool = Field(description="hybrid/rerank-with-hybrid only: keyword side unavailable, semantic-only candidates.")
    query_token_count: int | None


class UsageModel(BaseModel):
    prompt_tokens: int | None
    output_tokens: int | None
    thoughts_tokens: int | None
    total_tokens: int | None


class GenerationModel(BaseModel):
    provider: str
    model: str
    finish_reason: str
    usage: UsageModel
    latency_ms: float


class TimingsModel(BaseModel):
    retrieval: float
    context: float
    generation_queue: float = Field(description="Wait for one of the bounded provider slots.")
    generation: float
    verification: float
    total: float


class AnswerResponse(BaseModel):
    question: str
    status: AnswerStatusLiteral
    answer: str | None
    citations: list[CitationModel]
    missing_information: str | None
    conflicts: list[ConflictModel] = Field(description="Evidence blocks that contradict each other on the asked point, as reported by the model (see verification.status_adjusted). Which text applies is a reviewer's decision, never the model's.")
    verification: VerificationModel | None = Field(description="Null when no generation happened (empty context).")
    evidence: list[EvidenceSummaryModel]
    context: ContextModel
    retrieval: RetrievalSummaryModel
    generation: GenerationModel | None = Field(description="Null when the model was not called (no evidence fit the budget).")
    timings_ms: TimingsModel


class LLMStatusResponse(BaseModel):
    configured: bool
    provider: str | None
    model: str | None
    timeout_seconds: float | None
    retries: int | None
    max_concurrent_requests: int
    in_flight: int
    context_budget_tokens: int
    safety_factor: float
    max_output_tokens: int
    default_top_k: int
    max_top_k: int
