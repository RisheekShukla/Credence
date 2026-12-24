"""HTTP routes."""

import asyncio
import hashlib
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, File, Path, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.chunking import (
    Chunk,
    ChunkingConfig,
    ChunkingResult,
    ChunkTokenizer,
    SourceSegment,
    TokenChunkingConfig,
    chunk_pages,
)
from app.config import (
    CHUNKER_VERSION,
    KEYWORD_ANALYZER,
    KEYWORD_SEARCH_FIELDS,
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_MAX_TOKENS,
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_TARGET_TOKENS,
    DOCUMENT_LIST_MAX_LIMIT,
    MAX_UPLOAD_BYTES,
    RERANK_DEFAULT_CANDIDATE_DEPTH,
    RERANK_MAX_CANDIDATE_DEPTH,
)
from app.db import Database, DatabaseUnavailableError
from app.embedding import (
    EmbeddingModel,
    EmbeddingOutputError,
    EmbeddingResult,
    TokenizerParityError,
    shared_tokenizer,
)
from app.errors import DocumentNotFoundError, EmptyQueryError, UnknownDocumentIdsError, public_keyword_error
from app.fusion import FusedCandidate, RankedCandidate, dedupe, rrf
from app.extraction import PageText, extract_pages, extract_pages_with_layout
from app.inference import InferenceGate
from app.keyword_index import (
    MAPPING_FINGERPRINT,
    KeywordIndex,
    KeywordSearchError,
    KeywordSearchUnavailableError,
)
from app.outbox import OutboxEvent, latest_event
from app.reranker import RerankerModel, RerankerOutputError, RerankerUnavailableError, RerankResult, sigmoid
from app.repository import (
    ChunkRecord,
    DocumentRecord,
    DuplicateDocumentError,
    NewChunk,
    NewDocument,
    SearchHit,
    SearchResult,
    StoredChunk,
    count_documents,
    fetch_chunks_by_ids,
    find_document_by_sha,
    get_document,
    insert_document_with_chunks,
    keyword_corpus_counts,
    list_chunks,
    list_documents,
    missing_document_ids,
    search,
)
from app.schemas import (
    CandidatePoolModel,
    CandidateRanksModel,
    ChunkingConfigModel,
    ChunkingDefaultsModel,
    ChunkingResponse,
    ChunkModel,
    CorpusModel,
    PoolEntryModel,
    RerankerIdentityModel,
    RerankerInfoResponse,
    RerankerLimitsModel,
    RerankerSummary,
    RerankHitModel,
    RerankRequest,
    RerankResponse,
    RerankStatsModel,
    DocumentDetailResponse,
    DocumentListResponse,
    EmbeddedChunkModel,
    EmbedDocumentResponse,
    ErrorResponse,
    ExtractionResponse,
    ContributionModel,
    FusionModel,
    HeadingRefModel,
    HybridHitModel,
    HybridSearchRequest,
    HybridSearchResponse,
    IndexingEventModel,
    KeywordStrategyModel,
    SemanticStrategyModel,
    InferenceStatsModel,
    IngestResponse,
    KeywordCorpusModel,
    KeywordHitModel,
    KeywordIndexModel,
    KeywordSearchRequest,
    KeywordSearchResponse,
    LimitsModel,
    ModelIdentityModel,
    ModelInfoResponse,
    ModelSummary,
    PageResult,
    QueryEmbeddingRequest,
    QueryEmbeddingResponse,
    SearchDocumentModel,
    SearchHitModel,
    SearchRequest,
    SearchResponse,
    SegmentModel,
    SeparatorSegmentModel,
    SkippedPageModel,
    SourceSegmentModel,
    StoredChunkModel,
    StoredDocumentModel,
    StoredModelModel,
    TokenChunkingConfigModel,
)
from app.upload import (
    check_declared_content_type,
    check_pdf_signature,
    read_upload_limited,
)

router = APIRouter()

_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    status: {"model": ErrorResponse} for status in (400, 413, 415, 422)
}
_EMBED_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    **_ERROR_RESPONSES,
    500: {"model": ErrorResponse, "description": "Internal embedding invariant violated."},
    503: {"model": ErrorResponse, "description": "Inference slot busy (queue full or wait timed out)."},
}
_INGEST_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    **_EMBED_ERROR_RESPONSES,
    500: {"model": ErrorResponse, "description": "Internal embedding or database error."},
    503: {"model": ErrorResponse, "description": "Inference slot busy, or database unavailable."},
}
_DB_READ_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    404: {"model": ErrorResponse},
    503: {"model": ErrorResponse, "description": "Database unavailable."},
}

PdfUpload = Annotated[UploadFile, File(description="A single PDF file, max 10 MB.")]


async def _read_pdf_upload(file: UploadFile) -> bytes:
    check_declared_content_type(file.content_type)
    data = await read_upload_limited(file, MAX_UPLOAD_BYTES)
    check_pdf_signature(data)
    return data


@router.post(
    "/documents/extract",
    response_model=ExtractionResponse,
    responses=_ERROR_RESPONSES,
)
async def extract_document(file: PdfUpload) -> ExtractionResponse:
    data = await _read_pdf_upload(file)

    # PyMuPDF is CPU-bound and synchronous; keep it off the event loop.
    pages = await run_in_threadpool(extract_pages, data)

    return ExtractionResponse(
        filename=file.filename,
        page_count=len(pages),
        pages=[
            PageResult(page_number=p.page_number, text=p.text, needs_ocr=p.needs_ocr)
            for p in pages
        ],
    )


@router.post(
    "/documents/chunk",
    response_model=ChunkingResponse,
    responses=_ERROR_RESPONSES,
)
async def chunk_document(
    file: PdfUpload,
    chunk_by: Annotated[
        Literal["chars", "tokens"],
        Query(description="Size chunks by characters (default) or by embedding-model tokens."),
    ] = "chars",
    max_chars: Annotated[
        int, Query(description="chars mode: max characters per chunk, overlap included.")
    ] = DEFAULT_CHUNK_MAX_CHARS,
    overlap_chars: Annotated[
        int, Query(description="chars mode: max characters repeated from the previous chunk.")
    ] = DEFAULT_CHUNK_OVERLAP_CHARS,
    target_tokens: Annotated[
        int, Query(description="tokens mode: preferred chunk size (a target, not a minimum).")
    ] = DEFAULT_CHUNK_TARGET_TOKENS,
    max_tokens: Annotated[
        int, Query(description="tokens mode: ceiling per chunk, special tokens included.")
    ] = DEFAULT_CHUNK_MAX_TOKENS,
    overlap_tokens: Annotated[
        int, Query(description="tokens mode: tokens repeated from the previous chunk.")
    ] = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> ChunkingResponse:
    config: ChunkingConfig | TokenChunkingConfig
    if chunk_by == "tokens":
        config = TokenChunkingConfig(target_tokens, max_tokens, overlap_tokens)
    else:
        config = ChunkingConfig(max_chars=max_chars, overlap_chars=overlap_chars)
    data = await _read_pdf_upload(file)
    pages, result = await run_in_threadpool(_extract_and_chunk, data, config)

    config_model: ChunkingConfigModel | TokenChunkingConfigModel
    if isinstance(config, TokenChunkingConfig):
        config_model = TokenChunkingConfigModel(**asdict(config))
    else:
        config_model = ChunkingConfigModel(**asdict(config))
    return ChunkingResponse(
        filename=file.filename,
        page_count=len(pages),
        config=config_model,
        chunks=[_chunk_model(chunk) for chunk in result.chunks],
        skipped_pages=[SkippedPageModel(**asdict(p)) for p in result.skipped_pages],
        ocr_flagged_pages=list(result.ocr_flagged_pages),
    )


def _extract_and_chunk(
    data: bytes, config: ChunkingConfig | TokenChunkingConfig
) -> tuple[list[PageText], ChunkingResult]:
    # Runs in the threadpool: the first token-mode call may read model files.
    tokenizer: ChunkTokenizer | None = None
    if isinstance(config, TokenChunkingConfig):
        tokenizer = shared_tokenizer()
    pairs = extract_pages_with_layout(data)
    pages = [page for page, _ in pairs]
    layouts = {layout.page_number: layout for _, layout in pairs}
    return pages, chunk_pages(pages, config, layouts, tokenizer)


def _chunk_fields(chunk: Chunk) -> dict:
    segments: list[SegmentModel] = [
        SourceSegmentModel(**asdict(seg))
        if isinstance(seg, SourceSegment)
        else SeparatorSegmentModel(**asdict(seg))
        for seg in chunk.segments
    ]
    return dict(
        chunk_id=chunk.chunk_id,
        index=chunk.index,
        text=chunk.text,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        segments=segments,
        heuristic_headings=[HeadingRefModel(**asdict(h)) for h in chunk.heuristic_headings],
        token_count=chunk.token_count,
    )


def _chunk_model(chunk: Chunk) -> ChunkModel:
    return ChunkModel(**_chunk_fields(chunk))


# --- Embeddings -----------------------------------------------------------------------
# The model and the inference gate are created once at startup (app/main.py
# lifespan) and read from app.state here. Only the forward pass goes through
# the gate; upload handling, extraction and chunking run freely in the
# threadpool and are not bounded by it.


def _embedder(request: Request) -> EmbeddingModel:
    return request.app.state.embedder


def _gate(request: Request) -> InferenceGate:
    return request.app.state.gate


def _model_summary(model: EmbeddingModel) -> ModelSummary:
    ident = model.identity
    return ModelSummary(
        name=ident.name,
        revision=ident.revision,
        revision_verified=ident.revision_verified,
        fingerprint=ident.fingerprint,
        dimension=ident.dimension,
    )


@router.post(
    "/documents/embed",
    response_model=EmbedDocumentResponse,
    responses=_EMBED_ERROR_RESPONSES,
)
async def embed_document(
    request: Request,
    file: PdfUpload,
    target_tokens: Annotated[int, Query(description="Preferred chunk size (a target, not a minimum).")] = DEFAULT_CHUNK_TARGET_TOKENS,
    max_tokens: Annotated[int, Query(description="Ceiling per chunk, special tokens included.")] = DEFAULT_CHUNK_MAX_TOKENS,
    overlap_tokens: Annotated[int, Query(description="Tokens repeated from the previous chunk.")] = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> EmbedDocumentResponse:
    """Extract, chunk by tokens with the model's own tokenizer, and embed every chunk."""
    config = TokenChunkingConfig(target_tokens, max_tokens, overlap_tokens)
    data = await _read_pdf_upload(file)
    model, gate = _embedder(request), _gate(request)
    pages, result, embedded = await run_in_threadpool(
        _extract_chunk_embed, data, config, model, gate
    )
    return EmbedDocumentResponse(
        filename=file.filename,
        page_count=len(pages),
        config=TokenChunkingConfigModel(**asdict(config)),
        model=_model_summary(model),
        chunks=[
            EmbeddedChunkModel(**_chunk_fields(chunk), embedding=embedded.vectors[i].tolist())
            for i, chunk in enumerate(result.chunks)
        ],
        skipped_pages=[SkippedPageModel(**asdict(p)) for p in result.skipped_pages],
        ocr_flagged_pages=list(result.ocr_flagged_pages),
    )


def _extract_chunk_embed(
    data: bytes, config: TokenChunkingConfig, model: EmbeddingModel, gate: InferenceGate
) -> tuple[list[PageText], ChunkingResult, EmbeddingResult]:
    """Worker-thread body of /documents/embed. Chunking uses `model.tokenizer`,
    the instance verified against the model at load time."""
    pairs = extract_pages_with_layout(data)
    pages = [page for page, _ in pairs]
    layouts = {layout.page_number: layout for _, layout in pairs}
    result = chunk_pages(pages, config, layouts, model.tokenizer)

    texts = [chunk.text for chunk in result.chunks]
    if texts:
        embedded = gate.run(lambda: model.embed_documents(texts))
    else:  # nothing to embed (e.g. every page needs OCR); don't queue for nothing
        embedded = model.embed_documents([])
    _check_embedding(embedded, result, model)
    return pages, result, embedded


def _check_embedding(embedded: EmbeddingResult, result: ChunkingResult, model: EmbeddingModel) -> None:
    """Belt and braces on top of the model's own checks: one vector per chunk,
    right width, and the model saw exactly the tokens the chunker counted."""
    expected = (len(result.chunks), model.identity.dimension)
    if embedded.vectors.shape != expected:
        raise EmbeddingOutputError(f"expected {expected} vectors, got {embedded.vectors.shape}")
    counted = tuple(chunk.token_count for chunk in result.chunks)
    if embedded.token_counts != counted:
        raise TokenizerParityError(
            f"model token counts {embedded.token_counts} differ from chunk token counts {counted}"
        )


@router.post(
    "/embeddings/query",
    response_model=QueryEmbeddingResponse,
    responses=_EMBED_ERROR_RESPONSES,
)
async def embed_query(request: Request, body: QueryEmbeddingRequest) -> QueryEmbeddingResponse:
    """Embed one search query (the BGE retrieval instruction is prepended server-side)."""
    model, gate = _embedder(request), _gate(request)
    embedded = await run_in_threadpool(gate.run, lambda: model.embed_query(body.query))
    vector = embedded.vectors[0]
    if vector.shape != (model.identity.dimension,) or not np.isfinite(vector).all():
        raise EmbeddingOutputError(f"bad query vector shape {vector.shape}")
    return QueryEmbeddingResponse(
        query=body.query,
        token_count=embedded.token_counts[0],
        model=_model_summary(model),
        embedding=vector.tolist(),
    )


@router.get("/embeddings/model", response_model=ModelInfoResponse)
async def model_info(request: Request) -> ModelInfoResponse:
    """Identity and limits of the loaded model, plus live inference-gate counters."""
    model, gate = _embedder(request), _gate(request)
    ident = model.identity
    return ModelInfoResponse(
        model=ModelIdentityModel(
            name=ident.name,
            source=ident.source,
            revision=ident.revision,
            revision_verified=ident.revision_verified,
            fingerprint=ident.fingerprint,
            dimension=ident.dimension,
            max_tokens=ident.max_tokens,
            special_tokens_per_input=ident.special_tokens_per_input,
            pooling=ident.pooling,
            normalized=ident.normalized,
            query_instruction=ident.query_instruction,
            library_versions=dict(ident.library_versions),
        ),
        limits=LimitsModel(
            passage_content_budget=model.tokenizer.content_budget,
            query_content_budget=model.query_content_budget,
            batch_size=model.batch_size,
            chunking_defaults=ChunkingDefaultsModel(
                target_tokens=DEFAULT_CHUNK_TARGET_TOKENS,
                max_tokens=DEFAULT_CHUNK_MAX_TOKENS,
                overlap_tokens=DEFAULT_CHUNK_OVERLAP_TOKENS,
            ),
        ),
        inference=InferenceStatsModel(
            max_waiting=gate.max_waiting,
            wait_timeout_seconds=gate.wait_timeout,
            **gate.stats,
        ),
    )


# --- Persistence ------------------------------------------------------------------------
# The pool lives on app.state.db (opened in the lifespan). A connection is
# borrowed twice per ingest, each time briefly: once for the sha256 pre-check
# and once for the final write transaction. Nothing is held during
# extraction, chunking or inference.


def _database(request: Request) -> Database:
    db = request.app.state.db
    if db is None:
        raise DatabaseUnavailableError("no database configured")
    return db


def _stored_document(record: DocumentRecord) -> dict:
    return dict(
        document_id=record.id,
        sha256=record.sha256,
        filename=record.filename,
        byte_size=record.byte_size,
        page_count=record.page_count,
        chunk_count=record.chunk_count,
        config=TokenChunkingConfigModel(**record.chunking),
        chunker_version=record.chunker_version,
        model=StoredModelModel(
            name=record.model_name,
            revision=record.model_revision,
            fingerprint=record.model_fingerprint,
            dimension=record.embedding_dimension,
        ),
        skipped_pages=[SkippedPageModel(**p) for p in record.skipped_pages],
        ocr_flagged_pages=list(record.ocr_flagged_pages),
        created_at=record.created_at,
    )


def _stored_chunk(record: ChunkRecord) -> StoredChunkModel:
    return StoredChunkModel(
        chunk_id=record.id,
        index=record.chunk_index,
        text=record.text,
        page_start=record.page_start,
        page_end=record.page_end,
        segments=record.segments,
        heuristic_headings=record.headings,
        token_count=record.token_count,
        embedding=None if record.embedding is None else record.embedding.tolist(),
    )


def _duplicate_note(existing: DocumentRecord, config: TokenChunkingConfig, model: EmbeddingModel) -> str:
    parts = ["Existing document returned unchanged."]
    if existing.chunking != asdict(config):
        stored = TokenChunkingConfigModel(**existing.chunking).model_dump()  # stable key order (JSONB reorders)
        parts.append(f"Requested chunking config {asdict(config)} differs from the stored one {stored}.")
    if existing.chunker_version != CHUNKER_VERSION:
        parts.append(
            f"The stored chunks were produced by chunker version {existing.chunker_version}; "
            f"this service runs version {CHUNKER_VERSION}. Delete the document to re-chunk it."
        )
    if existing.model_fingerprint != model.identity.fingerprint:
        parts.append(
            f"The loaded model (fingerprint {model.identity.fingerprint[:12]}...) differs from the "
            f"one that embedded the stored document ({existing.model_fingerprint[:12]}...)."
        )
    return " ".join(parts)


@router.post(
    "/documents/ingest",
    response_model=IngestResponse,
    responses=_INGEST_ERROR_RESPONSES,
)
async def ingest_document(
    request: Request,
    file: PdfUpload,
    target_tokens: Annotated[int, Query(description="Preferred chunk size (a target, not a minimum).")] = DEFAULT_CHUNK_TARGET_TOKENS,
    max_tokens: Annotated[int, Query(description="Ceiling per chunk, special tokens included.")] = DEFAULT_CHUNK_MAX_TOKENS,
    overlap_tokens: Annotated[int, Query(description="Tokens repeated from the previous chunk.")] = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> IngestResponse:
    """Extract, chunk, embed (exactly as /documents/embed) and store the document
    with all its chunks in one transaction. An identical PDF (same SHA-256) is
    not reprocessed: the stored document is returned with created=false."""
    config = TokenChunkingConfig(target_tokens, max_tokens, overlap_tokens)
    data = await _read_pdf_upload(file)
    db, model, gate = _database(request), _embedder(request), _gate(request)
    sha256 = hashlib.sha256(data).hexdigest()

    existing, event = await run_in_threadpool(_find_existing, db, sha256)
    if existing is not None:  # cheap exit before any extraction or inference
        return IngestResponse(**_stored_document(existing), created=False, note=_duplicate_note(existing, config, model),
                              indexing=_indexing(event))

    pages, result, embedded = await run_in_threadpool(_extract_chunk_embed, data, config, model, gate)

    new_document = NewDocument(
        sha256=sha256,
        filename=file.filename,
        byte_size=len(data),
        page_count=len(pages),
        chunking=asdict(config),
        chunker_version=CHUNKER_VERSION,
        skipped_pages=[asdict(p) for p in result.skipped_pages],
        ocr_flagged_pages=list(result.ocr_flagged_pages),
        model_name=model.identity.name,
        model_revision=model.identity.revision,
        model_fingerprint=model.identity.fingerprint,
        embedding_dimension=model.identity.dimension,
    )
    new_chunks = [
        NewChunk(
            chunk_index=chunk.index,
            text=chunk.text,
            token_count=chunk.token_count,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            segments=[s.model_dump() for s in _chunk_fields(chunk)["segments"]],
            headings=[asdict(h) for h in chunk.heuristic_headings],
            embedding=embedded.vectors[i],
        )
        for i, chunk in enumerate(result.chunks)
    ]
    record, created, event = await run_in_threadpool(_persist, db, new_document, new_chunks)
    note = None if created else _duplicate_note(record, config, model)
    return IngestResponse(**_stored_document(record), created=created, note=note, indexing=_indexing(event))


def _indexing(event: OutboxEvent | None) -> IndexingEventModel | None:
    return None if event is None else IndexingEventModel(event_id=event.id, status=event.status, attempts=event.attempts)


def _find_existing(db: Database, sha256: str) -> tuple[DocumentRecord | None, OutboxEvent | None]:
    with db.connection() as conn:
        record = find_document_by_sha(conn, sha256)
        return record, latest_event(conn, record.id) if record else None


def _persist(db: Database, document: NewDocument, chunks: list[NewChunk]) -> tuple[DocumentRecord, bool, OutboxEvent | None]:
    """Worker-thread body: one short write transaction (document + chunks +
    outbox event). If a concurrent upload of the same PDF won the race, the
    UNIQUE(sha256) violation is caught and the winner's row is returned instead
    (our computation is simply discarded). The event is read back after the
    commit on the same connection, so the response shows what was stored."""
    with db.connection() as conn:
        try:
            record, created = insert_document_with_chunks(conn, document, chunks), True
        except DuplicateDocumentError:
            existing = find_document_by_sha(conn, document.sha256)
            if existing is None:  # pragma: no cover - winner deleted in between
                raise
            record, created = existing, False
        return record, created, latest_event(conn, record.id)


@router.get("/documents", response_model=DocumentListResponse, responses=_DB_READ_ERROR_RESPONSES)
async def documents_list(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=DOCUMENT_LIST_MAX_LIMIT)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    """Stored documents, newest first (no chunks)."""
    db = _database(request)

    def read() -> tuple[int, list[DocumentRecord]]:
        with db.connection() as conn:
            return count_documents(conn), list_documents(conn, limit, offset)

    total, records = await run_in_threadpool(read)
    return DocumentListResponse(
        total=total, limit=limit, offset=offset,
        documents=[StoredDocumentModel(**_stored_document(r)) for r in records],
    )


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse, responses=_DB_READ_ERROR_RESPONSES)
async def document_detail(
    request: Request,
    document_id: Annotated[uuid.UUID, Path()],
    include_embeddings: Annotated[bool, Query(description="Also return each chunk's 384-float vector.")] = False,
) -> DocumentDetailResponse:
    """One stored document with its chunks in order."""
    db = _database(request)

    def read() -> tuple[DocumentRecord | None, list[ChunkRecord]]:
        with db.connection() as conn:
            record = get_document(conn, document_id)
            if record is None:
                return None, []
            return record, list_chunks(conn, document_id, include_embeddings)

    record, chunks = await run_in_threadpool(read)
    if record is None:
        raise DocumentNotFoundError(f"No document with id {document_id}.")
    return DocumentDetailResponse(**_stored_document(record), chunks=[_stored_chunk(c) for c in chunks])


# --- Retrieval -----------------------------------------------------------------------------

_SEARCH_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    422: {"model": ErrorResponse, "description": "empty_query, query_too_long, unknown_document_ids or validation error."},
    500: {"model": ErrorResponse},
    503: {"model": ErrorResponse, "description": "Inference slot busy, or database unavailable."},
}


def query_vector(model: EmbeddingModel, gate: InferenceGate, query: str) -> tuple[np.ndarray, int]:
    """Blocking (call from a worker thread): embed one query through the inference gate and check the vector.
    Shared by POST /retrieval/search and the agent's policy_lookup tool, so both search with the same vector."""
    embedded = gate.run(lambda: model.embed_query(query))
    vector = embedded.vectors[0]
    if vector.shape != (model.identity.dimension,) or not np.isfinite(vector).all():
        raise EmbeddingOutputError(f"bad query vector shape {vector.shape}")
    return vector, embedded.token_counts[0]


@router.post("/retrieval/search", response_model=SearchResponse, responses=_SEARCH_ERROR_RESPONSES)
async def retrieval_search(request: Request, body: SearchRequest) -> SearchResponse:
    """Embed the query (same model, instruction and gate as /embeddings/query),
    then rank stored chunks by exact cosine distance in PostgreSQL. Only chunks
    embedded by the loaded model are compared. No similarity threshold."""
    db, model, gate = _database(request), _embedder(request), _gate(request)

    # 1. Inference, with no database connection held.
    vector, token_count = await run_in_threadpool(query_vector, model, gate, body.query)

    # 2. One short read-only transaction: id check, corpus counts, ranked search.
    def read():
        with db.connection() as conn:
            return search(conn, vector, model.identity.fingerprint, body.top_k, body.document_ids)

    result = await run_in_threadpool(read)
    if result.missing_document_ids:
        missing = ", ".join(str(i) for i in result.missing_document_ids)
        raise UnknownDocumentIdsError(f"Unknown document ids: {missing}.")

    return SearchResponse(
        query=body.query,
        query_token_count=token_count,
        model=_model_summary(model),
        top_k=body.top_k,
        document_ids=body.document_ids,
        corpus=CorpusModel(**asdict(result.counts)),
        results=[
            SearchHitModel(
                rank=i + 1,
                score=hit.score,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                index=hit.chunk_index,
                text=hit.text,
                token_count=hit.token_count,
                page_start=hit.page_start,
                page_end=hit.page_end,
                heuristic_headings=hit.headings,
                segments=hit.segments,
                document=SearchDocumentModel(filename=hit.filename, sha256=hit.sha256, created_at=hit.created_at),
            )
            for i, hit in enumerate(result.hits)
        ],
    )


# --- Keyword retrieval (Elasticsearch BM25; PostgreSQL remains the source of truth) ------------------

_KEYWORD_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    422: {"model": ErrorResponse, "description": "empty_query, unknown_document_ids or validation error."},
    500: {"model": ErrorResponse},
    503: {"model": ErrorResponse, "description": "keyword_search_unavailable (not configured / unreachable), keyword_index_missing, or database unavailable."},
}


def _keyword_index(request: Request) -> KeywordIndex:
    index = request.app.state.keyword_index
    if index is None:
        raise KeywordSearchUnavailableError("keyword search is not configured (ELASTICSEARCH_URL unset)")
    return index


@router.post("/retrieval/keyword", response_model=KeywordSearchResponse, responses=_KEYWORD_ERROR_RESPONSES)
async def retrieval_keyword(request: Request, body: KeywordSearchRequest) -> KeywordSearchResponse:
    """Rank stored chunks by BM25 in Elasticsearch, then hydrate each hit from
    PostgreSQL by chunk id. No embedding, no inference gate, no token budget:
    the query is analyzed by the index's analyzer. Elasticsearch order is kept;
    hits whose chunk is gone from PostgreSQL are dropped and counted."""
    if not body.query.strip():
        raise EmptyQueryError("Query is empty.")
    index, db = _keyword_index(request), _database(request)  # the new dependency is reported first
    ids = list(body.document_ids) if body.document_ids is not None else None

    # 1. Validate the filter and count the source of truth (short read transaction).
    def precheck():
        with db.connection() as conn, conn.transaction():
            missing = missing_document_ids(conn, ids) if ids is not None else []
            return missing, (keyword_corpus_counts(conn, ids) if not missing else None)

    missing, counts = await run_in_threadpool(precheck)
    if missing:
        raise UnknownDocumentIdsError("Unknown document ids: " + ", ".join(str(i) for i in missing) + ".")

    # 2. Rank in Elasticsearch, with no database connection held. Three calls
    #    (search, filtered count, total count) so the corpus block can say how
    #    the index relates to PostgreSQL and what shaped the BM25 statistics.
    def rank():
        return index.search(body.query, body.top_k, ids), index.count(ids), index.count(None)

    hits, indexed_chunks, index_total = await run_in_threadpool(rank)

    # 3. Hydrate from PostgreSQL by id; keep Elasticsearch's order and scores.
    def hydrate() -> dict:
        with db.connection() as conn:
            return fetch_chunks_by_ids(conn, [r.chunk_id for r in hits.ranked])

    stored = await run_in_threadpool(hydrate) if hits.ranked else {}
    results: list[KeywordHitModel] = []
    for ranked in hits.ranked:
        chunk: StoredChunk | None = stored.get(ranked.chunk_id)
        if chunk is None:
            continue  # indexed, but deleted from PostgreSQL since: stale
        results.append(
            KeywordHitModel(
                rank=len(results) + 1,
                score=ranked.score,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                index=chunk.chunk_index,
                text=chunk.text,
                token_count=chunk.token_count,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                heuristic_headings=chunk.headings,
                segments=chunk.segments,
                document=SearchDocumentModel(filename=chunk.filename, sha256=chunk.sha256, created_at=chunk.created_at),
            )
        )

    return KeywordSearchResponse(
        query=body.query,
        top_k=body.top_k,
        document_ids=body.document_ids,
        index=KeywordIndexModel(name=index.index, analyzer=KEYWORD_ANALYZER, fields=list(KEYWORD_SEARCH_FIELDS), mapping_fingerprint=MAPPING_FINGERPRINT),
        corpus=KeywordCorpusModel(
            documents=counts.documents,
            stored_chunks=counts.stored_chunks,
            indexed_chunks=indexed_chunks,
            index_total_chunks=index_total,
            matching_hits=hits.total,
            stale_hits_dropped=len(hits.ranked) - len(results),
        ),
        results=results,
    )


# --- Hybrid retrieval (Reciprocal Rank Fusion of the two strategies above) ---------------------------

_HYBRID_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    422: {"model": ErrorResponse, "description": "empty_query, query_too_long, unknown_document_ids or validation error."},
    500: {"model": ErrorResponse},
    503: {"model": ErrorResponse, "description": "Inference slot busy or database unavailable; with allow_degraded=false also the keyword 503 codes."},
}

_DEGRADED_STATUS = {"keyword_search_unavailable": "unavailable", "keyword_index_missing": "index_missing"}


@dataclass
class CandidatePool:
    """The first-stage candidates of one query, shared by /retrieval/hybrid and
    /retrieval/rerank. `fused` is the pool in RRF order (semantic order when the
    keyword strategy was not used or not available); `rows` hydrates every
    candidate; `kw_block` is None when the keyword strategy was not requested."""

    embedded: EmbeddingResult
    sem_result: SearchResult
    sem_ms: float
    sem_ranked: list[RankedCandidate]
    kw_block: KeywordStrategyModel | None
    kw_live: list[RankedCandidate]
    fused: list[FusedCandidate]
    rows: dict[uuid.UUID, SearchHit | StoredChunk]

    @property
    def degraded(self) -> bool:
        return self.kw_block is not None and self.kw_block.status != "ok"

    def semantic_block(self, depth: int) -> SemanticStrategyModel:
        return SemanticStrategyModel(status="ok", requested_depth=depth, candidates=len(self.sem_ranked), latency_ms=self.sem_ms,
                                     query_token_count=self.embedded.token_counts[0], corpus=CorpusModel(**asdict(self.sem_result.counts)))

    def document(self, row: SearchHit | StoredChunk) -> SearchDocumentModel:
        return SearchDocumentModel(filename=row.filename, sha256=row.sha256, created_at=row.created_at)


async def _gather_candidates(
    request: Request, query: str, document_ids: list[uuid.UUID] | None, depth: int, rrf_k: int, allow_degraded: bool, use_keyword: bool,
) -> CandidatePool:
    """Validate the filter once, run the semantic search (and, if `use_keyword`,
    the keyword search) CONCURRENTLY for `depth` candidates each, hydrate the
    union once, drop stale keyword ids BEFORE ranks are assigned, and fuse by
    RRF. Degraded mode (keyword unavailable) follows the hybrid contract."""
    db, model, gate = _database(request), _embedder(request), _gate(request)
    index: KeywordIndex | None = request.app.state.keyword_index
    ids = list(document_ids) if document_ids is not None else None
    fingerprint = model.identity.fingerprint

    # 1. Validate the filter once, for both strategies, and count the source of truth.
    def precheck():
        with db.connection() as conn, conn.transaction():
            missing = missing_document_ids(conn, ids) if ids is not None else []
            return missing, (keyword_corpus_counts(conn, ids) if not missing and use_keyword else None)

    missing, kw_counts = await run_in_threadpool(precheck)
    if missing:
        raise UnknownDocumentIdsError("Unknown document ids: " + ", ".join(str(i) for i in missing) + ".")

    # 2. Both strategies concurrently (two worker threads; the inference gate still serializes embedding).
    def semantic():
        t0 = time.perf_counter()
        embedded = gate.run(lambda: model.embed_query(query))
        vector = embedded.vectors[0]
        if vector.shape != (model.identity.dimension,) or not np.isfinite(vector).all():
            raise EmbeddingOutputError(f"bad query vector shape {vector.shape}")
        with db.connection() as conn:
            result = search(conn, vector, fingerprint, depth, ids)
        return embedded, result, (time.perf_counter() - t0) * 1000

    def keyword():
        t0 = time.perf_counter()
        if index is None:
            raise KeywordSearchUnavailableError("keyword search is not configured (ELASTICSEARCH_URL unset)")
        hits = index.search(query, depth, ids, model_fingerprint=fingerprint)
        return hits, index.count(ids), index.count(None), (time.perf_counter() - t0) * 1000

    if use_keyword:
        sem_outcome, kw_outcome = await asyncio.gather(run_in_threadpool(semantic), run_in_threadpool(keyword), return_exceptions=True)
    else:
        (sem_outcome,), kw_outcome = await asyncio.gather(run_in_threadpool(semantic), return_exceptions=True), None
    if isinstance(sem_outcome, BaseException):
        raise sem_outcome  # semantic is required: its errors keep their own status codes
    embedded, sem_result, sem_ms = sem_outcome

    kw_block: KeywordStrategyModel | None = None
    kw_ranked: list[RankedCandidate] = []
    if isinstance(kw_outcome, BaseException):
        if not isinstance(kw_outcome, KeywordSearchError) or getattr(kw_outcome, "status_code", 500) != 503:
            raise kw_outcome  # programming errors and unexpected Elasticsearch failures are never "degraded"
        if not allow_degraded:
            raise kw_outcome
        _, code, message = public_keyword_error(kw_outcome)
        status = "not_configured" if "not configured" in kw_outcome.message else _DEGRADED_STATUS.get(code, "unavailable")
        kw_block = KeywordStrategyModel(status=status, requested_depth=depth, candidates=0, stale_hits_dropped=0,
                                        latency_ms=0.0, corpus=None, index=None, error_code=code, error_message=message)
    elif kw_outcome is not None:
        kw_hits, kw_indexed, kw_total, kw_ms = kw_outcome
        kw_ranked = [RankedCandidate(r.chunk_id, r.score) for r in kw_hits.ranked]

    # 3. Hydrate the union of candidates once; keyword ids missing from PostgreSQL are stale and dropped BEFORE fusion.
    sem_ranked = dedupe(RankedCandidate(h.chunk_id, h.score) for h in sem_result.hits)
    rows: dict[uuid.UUID, SearchHit | StoredChunk] = {h.chunk_id: h for h in sem_result.hits}
    keyword_only = [c.chunk_id for c in kw_ranked if c.chunk_id not in rows]

    def hydrate() -> dict:
        with db.connection() as conn:
            return fetch_chunks_by_ids(conn, keyword_only)

    stored = await run_in_threadpool(hydrate) if keyword_only else {}
    rows.update(stored)
    stale = [c.chunk_id for c in kw_ranked if c.chunk_id not in rows]
    kw_live = dedupe(kw_ranked, drop=stale)
    if kw_outcome is not None and not isinstance(kw_outcome, BaseException):
        kw_block = KeywordStrategyModel(
            status="ok", requested_depth=depth, candidates=len(kw_live), stale_hits_dropped=len(stale), latency_ms=kw_ms,
            corpus=KeywordCorpusModel(documents=kw_counts.documents, stored_chunks=kw_counts.stored_chunks, indexed_chunks=kw_indexed,
                                      index_total_chunks=kw_total, matching_hits=kw_hits.total, stale_hits_dropped=len(stale)),
            index=KeywordIndexModel(name=index.index, analyzer=KEYWORD_ANALYZER, fields=list(KEYWORD_SEARCH_FIELDS), mapping_fingerprint=MAPPING_FINGERPRINT),
        )

    # 4. Fuse by rank, order deterministically.
    def meta(chunk_id: uuid.UUID):
        row = rows[chunk_id]
        return row.document_id, row.chunk_index

    by_strategy = {"semantic": sem_ranked}
    if kw_block is not None and kw_block.status == "ok":
        by_strategy["keyword"] = kw_live
    fused = rrf(by_strategy, rrf_k, tie_break=meta)
    return CandidatePool(embedded, sem_result, sem_ms, sem_ranked, kw_block, kw_live, fused, rows)


def _hit_fields(row: SearchHit | StoredChunk, pool: CandidatePool) -> dict:
    return dict(
        chunk_id=row.chunk_id, document_id=row.document_id, index=row.chunk_index, text=row.text, token_count=row.token_count,
        page_start=row.page_start, page_end=row.page_end, heuristic_headings=row.headings, segments=row.segments, document=pool.document(row),
    )


@router.post("/retrieval/hybrid", response_model=HybridSearchResponse, responses=_HYBRID_ERROR_RESPONSES)
async def retrieval_hybrid(request: Request, body: HybridSearchRequest) -> HybridSearchResponse:
    """Run the semantic search (/retrieval/search) and the keyword search
    (/retrieval/keyword) CONCURRENTLY, each for `candidate_depth` candidates,
    then fuse the two ranked lists by Reciprocal Rank Fusion (app/fusion.py)
    and return the top_k fused chunks with every strategy's rank, score and
    RRF term. Candidates are identified by their PostgreSQL chunk UUID (the
    Elasticsearch _id is the same UUID), so a chunk found by both strategies
    is one fused candidate. Keyword candidates are additionally restricted to
    documents embedded by the loaded model, so both strategies rank the same
    documents; that filter does not by itself prove the index is in sync, so
    the keyword block keeps the stored/indexed/index-total diagnostics.

    Degraded mode: when Elasticsearch is not configured, unreachable or has no
    index (the expected availability failures), the response is 200 with
    degraded=true and semantic-only fusion, or the keyword 503 when
    allow_degraded=false. Any other error is an error response: semantic
    failures (inference busy, database) and unexpected exceptions are never
    turned into a degraded answer."""
    if not body.query.strip():
        raise EmptyQueryError("Query is empty.")
    pool = await _gather_candidates(request, body.query, body.document_ids, body.candidate_depth, body.rrf_k, body.allow_degraded, use_keyword=True)
    assert pool.kw_block is not None

    results = [
        HybridHitModel(
            rank=position, score=f.score, **_hit_fields(pool.rows[f.chunk_id], pool),
            contributions={
                name: (ContributionModel(rank=c.rank, score=c.score, rrf=c.rrf) if (c := f.contributions.get(name)) else None)
                for name in ("semantic", "keyword")
            },
        )
        for position, f in enumerate(pool.fused[: body.top_k], start=1)
    ]
    return HybridSearchResponse(
        query=body.query,
        top_k=body.top_k,
        document_ids=body.document_ids,
        model=_model_summary(_embedder(request)),
        fusion=FusionModel(k=body.rrf_k, candidate_depth=body.candidate_depth, fused_candidates=len(pool.fused),
                           both_strategies=sum(1 for f in pool.fused if f.strategies == 2), model_fingerprint_filter=True),
        degraded=pool.degraded,
        strategies={"semantic": pool.semantic_block(body.candidate_depth), "keyword": pool.kw_block},
        results=results,
    )


# --- Reranking (cross-encoder second stage over a semantic or hybrid candidate pool) ----------------------

_RERANK_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    422: {"model": ErrorResponse, "description": "empty_query, query_too_long (embedding budget), rerank_query_too_long (reranker budget), unknown_document_ids or validation error."},
    500: {"model": ErrorResponse},
    503: {"model": ErrorResponse, "description": "reranker_unavailable (RERANKER_ENABLED=false), inference slot busy, database unavailable; with candidates=hybrid and allow_degraded=false also the keyword 503 codes."},
}


def _reranker(request: Request) -> RerankerModel:
    reranker = request.app.state.reranker
    if reranker is None:
        raise RerankerUnavailableError("reranking is disabled (RERANKER_ENABLED=false)")
    return reranker


def _reranker_summary(reranker: RerankerModel) -> RerankerSummary:
    ident = reranker.identity
    return RerankerSummary(name=ident.name, revision=ident.revision, revision_verified=ident.revision_verified,
                           fingerprint=ident.fingerprint, max_tokens=ident.max_tokens, output=ident.output)


@router.post("/retrieval/rerank", response_model=RerankResponse, responses=_RERANK_ERROR_RESPONSES)
async def retrieval_rerank(request: Request, body: RerankRequest) -> RerankResponse:
    """Second-stage retrieval: build a candidate pool with the first-stage
    strategies (candidates=semantic: the semantic top-N; candidates=hybrid: the
    union of the semantic and keyword top-N, exactly as /retrieval/hybrid builds
    it), then score every (query, chunk text) pair with the cross-encoder and
    return the top_k by RAW LOGIT (ties: document_id, chunk_index). The whole
    pool is returned under `pool` with first-stage ranks, so the pool itself can
    be evaluated independently of top_k. An empty pool runs no inference.

    The query is checked against the reranker's own token budget first (422
    rerank_query_too_long; the query is never truncated); only the chunk text is
    truncated when a pair exceeds the limit, and every such pair is counted.
    Scoring runs in bounded mini-batches inside the shared inference gate;
    the wait for the slot and the inference time are reported separately."""
    if not body.query.strip():
        raise EmptyQueryError("Query is empty.")
    reranker, gate = _reranker(request), _gate(request)
    query_tokens = reranker.check_query(body.query)  # cheap, before any retrieval or inference

    pool = await _gather_candidates(request, body.query, body.document_ids, body.candidate_depth, body.rrf_k, body.allow_degraded,
                                    use_keyword=body.candidates == "hybrid")
    ordered_rows = [pool.rows[f.chunk_id] for f in pool.fused]

    # Score the pool, or skip the model entirely when there is nothing to score.
    queue_wait_ms = 0.0
    if ordered_rows:
        texts = [row.text for row in ordered_rows]

        def rerank() -> tuple[RerankResult, float]:
            requested = time.perf_counter()
            started: list[float] = []

            def work() -> RerankResult:
                started.append(time.perf_counter())
                return reranker.score(body.query, texts)

            result = gate.run(work)
            return result, (started[0] - requested) * 1000

        scored, queue_wait_ms = await run_in_threadpool(rerank)
    else:
        scored = RerankResult((), query_tokens, (), (), (), reranker.batch_size, 0, 0.0)
    if len(scored.scores) != len(ordered_rows):
        raise RerankerOutputError(f"{len(scored.scores)} scores for {len(ordered_rows)} candidates")

    # Order by raw logit, then deterministically; the pool keeps every candidate in that order.
    order = sorted(range(len(ordered_rows)), key=lambda i: (-scored.scores[i], ordered_rows[i].document_id, ordered_rows[i].chunk_index))

    def ranks(i: int) -> CandidateRanksModel:
        f = pool.fused[i]
        s, k = f.contributions.get("semantic"), f.contributions.get("keyword")
        return CandidateRanksModel(pool_rank=i + 1, semantic_rank=s.rank if s else None, semantic_score=s.score if s else None,
                                   keyword_rank=k.rank if k else None, keyword_score=k.score if k else None)

    pool_entries = [
        PoolEntryModel(
            chunk_id=ordered_rows[i].chunk_id, document_id=ordered_rows[i].document_id, index=ordered_rows[i].chunk_index,
            document=pool.document(ordered_rows[i]), heuristic_headings=ordered_rows[i].headings, candidate=ranks(i),
            rerank_rank=position, score=scored.scores[i], sigmoid_score=sigmoid(scored.scores[i]),
            passage_tokens=scored.passage_tokens[i], truncated=scored.truncated[i],
        )
        for position, i in enumerate(order, start=1)
    ]
    results = [
        RerankHitModel(
            rank=position, score=scored.scores[i], sigmoid_score=sigmoid(scored.scores[i]), candidate=ranks(i),
            passage_tokens=scored.passage_tokens[i], truncated=scored.truncated[i], **_hit_fields(ordered_rows[i], pool),
        )
        for position, i in enumerate(order[: body.top_k], start=1)
    ]
    return RerankResponse(
        query=body.query,
        top_k=body.top_k,
        document_ids=body.document_ids,
        model=_model_summary(_embedder(request)),
        reranker=_reranker_summary(reranker),
        candidates=CandidatePoolModel(
            source=body.candidates, requested_depth=body.candidate_depth, pool_size=len(pool.fused),
            rrf_k=body.rrf_k if body.candidates == "hybrid" else None,
            both_strategies=sum(1 for f in pool.fused if f.strategies == 2),
            semantic=pool.semantic_block(body.candidate_depth), keyword=pool.kw_block,
        ),
        degraded=pool.degraded,
        rerank=RerankStatsModel(
            pairs_scored=len(scored.scores), truncated_pairs=scored.truncated_pairs, query_tokens=scored.query_tokens,
            query_budget=reranker.query_budget, max_tokens=reranker.identity.max_tokens, batch_size=scored.batch_size,
            batches=scored.batches, queue_wait_ms=queue_wait_ms, inference_ms=scored.inference_ms,
        ),
        pool=pool_entries,
        results=results,
    )


@router.get("/retrieval/reranker", response_model=RerankerInfoResponse, responses={503: {"model": ErrorResponse, "description": "reranker_unavailable."}})
async def reranker_info(request: Request) -> RerankerInfoResponse:
    """Identity and limits of the loaded cross-encoder, plus the shared gate's counters."""
    reranker, gate = _reranker(request), _gate(request)
    ident = reranker.identity
    return RerankerInfoResponse(
        model=RerankerIdentityModel(
            name=ident.name, source=ident.source, revision=ident.revision, revision_verified=ident.revision_verified,
            fingerprint=ident.fingerprint, max_tokens=ident.max_tokens, special_tokens_per_pair=ident.special_tokens_per_pair,
            output=ident.output, library_versions=dict(ident.library_versions),
        ),
        limits=RerankerLimitsModel(query_content_budget=reranker.query_budget, batch_size=reranker.batch_size,
                                   default_candidate_depth=RERANK_DEFAULT_CANDIDATE_DEPTH, max_candidate_depth=RERANK_MAX_CANDIDATE_DEPTH),
        inference=InferenceStatsModel(max_waiting=gate.max_waiting, wait_timeout_seconds=gate.wait_timeout, **gate.stats),
    )


# --- Grounded answers (Phase 12): retrieval -> evidence -> LLM -> validated, cited answer -------------------------

from app.config import (  # noqa: E402  (kept next to the feature for readability)
    LLM_MAX_CONCURRENT_REQUESTS,
    LLM_MAX_OUTPUT_TOKENS,
    RAG_CONTEXT_TOKEN_BUDGET,
    RAG_DEFAULT_TOP_K,
    RAG_MAX_TOP_K,
    RAG_TOKEN_SAFETY_FACTOR,
)
import functools  # noqa: E402

from app.llm import LLMClient, LLMResult, LLMUnavailableError, PromptParts  # noqa: E402
from app.rag import OUTPUT_SCHEMA, ContextPlan, ValidatedAnswer, build_context, build_prompt, parse_generated, system_instruction, validate_answer  # noqa: E402
from app.repository import fetch_chunks_by_ids  # noqa: E402
from app.schemas import (  # noqa: E402
    AnswerRequest,
    AnswerResponse,
    CitationDocumentModel,
    CitationModel, ConflictModel,
    ContextBudgetModel,
    ContextModel,
    EvidenceSummaryModel,
    GenerationModel,
    HybridSearchRequest,
    LLMStatusResponse,
    RerankRequest,
    RetrievalSummaryModel,
    TimingsModel,
    UsageModel,
    VerificationModel,
)

_RAG_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    422: {"model": ErrorResponse, "description": "empty_query, query_too_long, rerank_query_too_long, unknown_document_ids or validation error."},
    502: {"model": ErrorResponse, "description": "llm_provider_error, llm_blocked, llm_truncated_output, llm_invalid_response."},
    503: {"model": ErrorResponse, "description": "llm_unavailable (no provider / key), llm_quota_exceeded, database or retrieval dependency unavailable."},
    504: {"model": ErrorResponse, "description": "llm_timeout."},
}


def _llm(request: Request) -> LLMClient:
    llm = request.app.state.llm
    if llm is None:
        raise LLMUnavailableError("no LLM provider configured (LLM_PROVIDER=none or no API key)")
    return llm


async def _retrieve_for_answer(request: Request, body: AnswerRequest):
    """Reuse the retrieval endpoints' own handlers (same validation, contracts
    and errors; no HTTP hop). Returns (hits as dicts, degraded, query_token_count)."""
    if body.strategy == "semantic":
        r = await retrieval_search(request, SearchRequest(query=body.question, top_k=body.top_k, document_ids=body.document_ids))
        return [h.model_dump(mode="json") for h in r.results], False, r.query_token_count
    if body.strategy == "hybrid":
        r = await retrieval_hybrid(request, HybridSearchRequest(query=body.question, top_k=body.top_k, document_ids=body.document_ids))
        return [h.model_dump(mode="json") for h in r.results], r.degraded, r.strategies["semantic"].query_token_count
    r = await retrieval_rerank(request, RerankRequest(query=body.question, top_k=body.top_k, document_ids=body.document_ids, candidates="semantic"))
    return [h.model_dump(mode="json") for h in r.results], r.degraded, r.candidates.semantic.query_token_count


def _evidence_summaries(hits: list[dict], plan: ContextPlan, cited: set[str], include_text: bool = False) -> list[EvidenceSummaryModel]:
    included = {e.chunk_id: e for e in plan.included}
    omitted = {o.chunk_id: o for o in plan.omitted}
    out = []
    for h in sorted(hits, key=lambda x: x["rank"]):
        cid = str(h["chunk_id"])
        e, o = included.get(cid), omitted.get(cid)
        out.append(EvidenceSummaryModel(
            evidence_id=e.evidence_id if e else None, chunk_id=h["chunk_id"], document_id=h["document_id"], index=h["index"], rank=h["rank"],
            score=h["score"], document=h["document"], page_start=h["page_start"], page_end=h["page_end"],
            headings=[x["text"] for x in h["heuristic_headings"]], token_count=h["token_count"],
            estimated_tokens=e.estimated_tokens if e else (o.estimated_tokens if o else 0), included=e is not None,
            cited=bool(e and e.evidence_id in cited), omitted_reason=o.reason if o else None, text=h["text"] if include_text else None,
        ))
    return out


def _context_model(hits: list[dict], plan: ContextPlan) -> ContextModel:
    return ContextModel(retrieved=len(hits), included=len(plan.included), omitted=len(plan.omitted), estimate=ContextBudgetModel(**plan.estimate.as_dict()))


@router.post("/rag/answer", response_model=AnswerResponse, responses=_RAG_ERROR_RESPONSES)
async def rag_answer(request: Request, body: AnswerRequest) -> AnswerResponse:
    """Answer a question from retrieved evidence only.

    1. Retrieve top_k chunks with the chosen strategy (the endpoints' own code).
    2. Build the evidence context under the ESTIMATED token budget (rank order,
       stop at the first chunk that does not fit). No evidence → return
       insufficient_evidence WITHOUT calling the model.
    3. Call the provider in a worker thread, inside a bounded number of slots,
       holding no database connection and no inference-gate slot.
    4. Parse the JSON, validate every citation (structured and inline) against
       the evidence ids that were supplied, check quotes, apply the status rules
       (app/rag.py: validate_answer), then read the cited chunks' authoritative
       metadata from PostgreSQL (a chunk deleted meanwhile is reported, not
       invented). Faithfulness of the answer's claims is NOT verified."""
    if not body.question.strip():
        raise EmptyQueryError("Question is empty.")
    llm = _llm(request)  # cheap check before any retrieval work
    t0 = time.perf_counter()

    hits, degraded, query_tokens = await _retrieve_for_answer(request, body)
    t_retrieved = time.perf_counter()
    retrieval = RetrievalSummaryModel(strategy=body.strategy, top_k=body.top_k, returned=len(hits), degraded=degraded, query_token_count=query_tokens)

    plan = build_context(hits, question=body.question, system=system_instruction("0" * 16))
    prompt = build_prompt(plan, body.question)
    t_context = time.perf_counter()

    def timings(**kw: float) -> TimingsModel:
        return TimingsModel(retrieval=(t_retrieved - t0) * 1000, context=(t_context - t_retrieved) * 1000, total=(time.perf_counter() - t0) * 1000,
                            **{k: kw.get(k, 0.0) for k in ("generation_queue", "generation", "verification")})

    if not plan.included:  # empty retrieval, or nothing fits the budget: the model is never called
        return AnswerResponse(
            question=body.question, status="insufficient_evidence", answer=None, citations=[],
            missing_information="No evidence was retrieved for this question." if not hits else "The retrieved evidence does not fit the context budget.",
            conflicts=[], verification=None, evidence=_evidence_summaries(hits, plan, set(), body.include_evidence_text), context=_context_model(hits, plan), retrieval=retrieval,
            generation=None, timings_ms=timings(),
        )

    # Generation: bounded concurrency, worker thread, no connection, no gate.
    t_queue = time.perf_counter()
    result, queue_ms = await generate_bounded(request.app.state, llm, prompt)
    t_generated = time.perf_counter()

    validated: ValidatedAnswer = validate_answer(parse_generated(result.text), plan)
    cited_ids = {c.evidence_id for c in validated.citations}
    by_id = {e.evidence_id: e for e in plan.included}

    # Authoritative metadata for the cited chunks, from the database (short read); the evidence shown to the model stays the reference.
    stored = {}
    if cited_ids:
        db = _database(request)

        def read():
            with db.connection() as conn:
                return fetch_chunks_by_ids(conn, [uuid.UUID(by_id[i].chunk_id) for i in cited_ids])

        stored = await run_in_threadpool(read)
    citations = []
    unresolved: list[str] = []
    for c in validated.citations:
        e = by_id[c.evidence_id]
        row = stored.get(uuid.UUID(e.chunk_id))
        if row is None:
            unresolved.append(c.evidence_id)
        citations.append(CitationModel(
            evidence_id=c.evidence_id, chunk_id=e.chunk_id, document_id=e.document_id, index=next(h["index"] for h in hits if str(h["chunk_id"]) == e.chunk_id),
            rank=e.rank, score=e.score, document=CitationDocumentModel(filename=row.filename, sha256=row.sha256) if row else None,
            page_start=row.page_start if row else e.page_start, page_end=row.page_end if row else e.page_end,
            headings=[h["text"] for h in row.headings] if row else list(e.headings),
            quote=c.quote, quote_verified=c.quote_verified, source=c.source, resolved=row is not None,
        ))
    t_verified = time.perf_counter()

    v = validated.verification
    return AnswerResponse(
        question=body.question, status=validated.status, answer=validated.answer, citations=citations,
        missing_information=validated.missing_information,
        conflicts=[ConflictModel(evidence_ids=list(c.evidence_ids), description=c.description) for c in validated.conflicts],
        verification=VerificationModel(**{k: getattr(v, k) for k in VerificationModel.model_fields if hasattr(v, k)},
                                       citations_resolved=len(citations) - len(unresolved), citations_unresolved=unresolved),
        evidence=_evidence_summaries(hits, plan, cited_ids, body.include_evidence_text), context=_context_model(hits, plan), retrieval=retrieval,
        generation=GenerationModel(provider=llm.identity.provider, model=result.model, finish_reason=result.finish_reason,
                                   usage=UsageModel(**vars(result.usage)), latency_ms=result.latency_ms),
        timings_ms=timings(generation_queue=queue_ms, generation=(t_generated - t_queue) * 1000 - queue_ms, verification=(t_verified - t_generated) * 1000),
    )


async def generate_bounded(state, llm: LLMClient, prompt: PromptParts, *, response_schema: dict | None = None,
                           max_output_tokens: int = LLM_MAX_OUTPUT_TOKENS) -> tuple[LLMResult, float]:
    """Run the synchronous provider call in a worker thread while holding one of
    the `LLM_MAX_CONCURRENT_REQUESTS` slots. Returns (result, queue wait in ms).

    Cancellation safety: a synchronous provider call cannot be interrupted, so a
    cancelled request must not hand its slot to the next request while the
    thread is still talking to the provider (otherwise a third call could run
    under a limit of two). The slot and the in-flight counter are therefore
    released by a done-callback of the thread's future, i.e. only when the
    thread has returned, and the await is shielded so cancelling the request
    cannot cancel that future. The cancelled request raises CancelledError at
    once; the thread finishes on its own and its result is dropped. This is the
    asyncio counterpart of the InferenceGate rule (acquire and release inside
    the worker thread). Note: `anyio.to_thread.run_sync(abandon_on_cancel=False)`
    does NOT give this guarantee against a native `task.cancel()`
    (tests/test_rag_cancellation.py), which is why the callback is used."""
    # The RAG handler passes nothing and gets its own schema and allowance; the financial endpoint passes its own.
    work = functools.partial(llm.generate, prompt, response_schema=OUTPUT_SCHEMA if response_schema is None else response_schema, max_output_tokens=max_output_tokens)
    return await run_bounded(state, work)


async def run_bounded(state, work):
    """The slot discipline of `generate_bounded` for any blocking provider call
    (`work()` runs in a worker thread): one of the LLM_MAX_CONCURRENT_REQUESTS
    slots, released by the future's done-callback, await shielded. Used by the
    agent loop for each model turn. Returns (result, queue wait in ms)."""
    slots: asyncio.Semaphore = state.llm_slots
    t_queue = time.perf_counter()
    await slots.acquire()  # cancelled while waiting → nothing acquired, nothing to release
    queue_ms = (time.perf_counter() - t_queue) * 1000
    state.llm_in_flight += 1
    future = asyncio.get_running_loop().run_in_executor(None, work)

    def release(_done: asyncio.Future) -> None:
        state.llm_in_flight -= 1
        slots.release()

    future.add_done_callback(release)
    result = await asyncio.shield(future)
    return result, queue_ms


@router.get("/rag/status", response_model=LLMStatusResponse, responses={503: {"model": ErrorResponse}})
async def rag_status(request: Request) -> LLMStatusResponse:
    """Provider, model and limits of answer generation. Never the API key."""
    llm = request.app.state.llm
    ident = llm.identity if llm is not None else None
    return LLMStatusResponse(
        configured=llm is not None, provider=ident.provider if ident else None, model=ident.model if ident else None,
        timeout_seconds=ident.timeout_seconds if ident else None, retries=ident.retries if ident else None,
        max_concurrent_requests=LLM_MAX_CONCURRENT_REQUESTS, in_flight=request.app.state.llm_in_flight,
        context_budget_tokens=RAG_CONTEXT_TOKEN_BUDGET, safety_factor=RAG_TOKEN_SAFETY_FACTOR, max_output_tokens=LLM_MAX_OUTPUT_TOKENS,
        default_top_k=RAG_DEFAULT_TOP_K, max_top_k=RAG_MAX_TOP_K,
    )
