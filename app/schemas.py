"""API request and response models."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.config import QUERY_MAX_CHARS, SEARCH_DEFAULT_TOP_K, SEARCH_MAX_DOCUMENT_IDS, SEARCH_MAX_TOP_K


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
    score: float = Field(description="Cosine similarity (1 - cosine distance), higher is closer. No threshold is applied.")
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
