"""HTTP routes."""

import asyncio
import hashlib
import time
import uuid
from dataclasses import asdict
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
from app.fusion import RankedCandidate, dedupe, rrf
from app.extraction import PageText, extract_pages, extract_pages_with_layout
from app.inference import InferenceGate
from app.keyword_index import (
    MAPPING_FINGERPRINT,
    KeywordIndex,
    KeywordSearchError,
    KeywordSearchUnavailableError,
)
from app.outbox import OutboxEvent, latest_event
from app.repository import (
    ChunkRecord,
    DocumentRecord,
    DuplicateDocumentError,
    NewChunk,
    NewDocument,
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
    ChunkingConfigModel,
    ChunkingDefaultsModel,
    ChunkingResponse,
    ChunkModel,
    CorpusModel,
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


@router.post("/retrieval/search", response_model=SearchResponse, responses=_SEARCH_ERROR_RESPONSES)
async def retrieval_search(request: Request, body: SearchRequest) -> SearchResponse:
    """Embed the query (same model, instruction and gate as /embeddings/query),
    then rank stored chunks by exact cosine distance in PostgreSQL. Only chunks
    embedded by the loaded model are compared. No similarity threshold."""
    db, model, gate = _database(request), _embedder(request), _gate(request)

    # 1. Inference, with no database connection held.
    embedded = await run_in_threadpool(gate.run, lambda: model.embed_query(body.query))
    vector = embedded.vectors[0]
    if vector.shape != (model.identity.dimension,) or not np.isfinite(vector).all():
        raise EmbeddingOutputError(f"bad query vector shape {vector.shape}")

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
        query_token_count=embedded.token_counts[0],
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
    db, model, gate = _database(request), _embedder(request), _gate(request)
    index: KeywordIndex | None = request.app.state.keyword_index
    ids = list(body.document_ids) if body.document_ids is not None else None
    fingerprint = model.identity.fingerprint

    # 1. Validate the filter once, for both strategies, and count the source of truth.
    def precheck():
        with db.connection() as conn, conn.transaction():
            missing = missing_document_ids(conn, ids) if ids is not None else []
            return missing, (keyword_corpus_counts(conn, ids) if not missing else None)

    missing, kw_counts = await run_in_threadpool(precheck)
    if missing:
        raise UnknownDocumentIdsError("Unknown document ids: " + ", ".join(str(i) for i in missing) + ".")

    # 2. Both strategies concurrently (two worker threads; the inference gate still serializes embedding).
    def semantic():
        t0 = time.perf_counter()
        embedded = gate.run(lambda: model.embed_query(body.query))
        vector = embedded.vectors[0]
        if vector.shape != (model.identity.dimension,) or not np.isfinite(vector).all():
            raise EmbeddingOutputError(f"bad query vector shape {vector.shape}")
        with db.connection() as conn:
            result = search(conn, vector, fingerprint, body.candidate_depth, ids)
        return embedded, result, (time.perf_counter() - t0) * 1000

    def keyword():
        t0 = time.perf_counter()
        if index is None:
            raise KeywordSearchUnavailableError("keyword search is not configured (ELASTICSEARCH_URL unset)")
        hits = index.search(body.query, body.candidate_depth, ids, model_fingerprint=fingerprint)
        return hits, index.count(ids), index.count(None), (time.perf_counter() - t0) * 1000

    sem_outcome, kw_outcome = await asyncio.gather(run_in_threadpool(semantic), run_in_threadpool(keyword), return_exceptions=True)
    if isinstance(sem_outcome, BaseException):
        raise sem_outcome  # semantic is required: its errors keep their own status codes
    embedded, sem_result, sem_ms = sem_outcome

    kw_block: KeywordStrategyModel
    kw_ranked = []
    if isinstance(kw_outcome, BaseException):
        if not isinstance(kw_outcome, KeywordSearchError) or getattr(kw_outcome, "status_code", 500) != 503:
            raise kw_outcome  # programming errors and unexpected Elasticsearch failures are never "degraded"
        if not body.allow_degraded:
            raise kw_outcome
        _, code, message = public_keyword_error(kw_outcome)
        status = "not_configured" if "not configured" in kw_outcome.message else _DEGRADED_STATUS.get(code, "unavailable")
        kw_block = KeywordStrategyModel(status=status, requested_depth=body.candidate_depth, candidates=0, stale_hits_dropped=0,
                                        latency_ms=0.0, corpus=None, index=None, error_code=code, error_message=message)
    else:
        kw_hits, kw_indexed, kw_total, kw_ms = kw_outcome
        kw_ranked = [RankedCandidate(r.chunk_id, r.score) for r in kw_hits.ranked]

    # 3. Hydrate the union of candidates once; keyword ids missing from PostgreSQL are stale and dropped BEFORE fusion.
    sem_ranked = dedupe(RankedCandidate(h.chunk_id, h.score) for h in sem_result.hits)
    sem_rows = {h.chunk_id: h for h in sem_result.hits}
    keyword_only = [c.chunk_id for c in kw_ranked if c.chunk_id not in sem_rows]

    def hydrate() -> dict:
        with db.connection() as conn:
            return fetch_chunks_by_ids(conn, keyword_only)

    stored = await run_in_threadpool(hydrate) if keyword_only else {}
    stale = [c.chunk_id for c in kw_ranked if c.chunk_id not in sem_rows and c.chunk_id not in stored]
    kw_live = dedupe(kw_ranked, drop=stale)
    if not isinstance(kw_outcome, BaseException):
        kw_block = KeywordStrategyModel(
            status="ok", requested_depth=body.candidate_depth, candidates=len(kw_live), stale_hits_dropped=len(stale), latency_ms=kw_ms,
            corpus=KeywordCorpusModel(documents=kw_counts.documents, stored_chunks=kw_counts.stored_chunks, indexed_chunks=kw_indexed,
                                      index_total_chunks=kw_total, matching_hits=kw_hits.total, stale_hits_dropped=len(stale)),
            index=KeywordIndexModel(name=index.index, analyzer=KEYWORD_ANALYZER, fields=list(KEYWORD_SEARCH_FIELDS), mapping_fingerprint=MAPPING_FINGERPRINT),
        )

    # 4. Fuse by rank, order deterministically, slice.
    def meta(chunk_id: uuid.UUID):
        row = sem_rows.get(chunk_id) or stored[chunk_id]
        return row.document_id, row.chunk_index

    by_strategy = {"semantic": sem_ranked}
    if kw_block.status == "ok":
        by_strategy["keyword"] = kw_live
    fused = rrf(by_strategy, body.rrf_k, tie_break=meta)

    results: list[HybridHitModel] = []
    for position, f in enumerate(fused[: body.top_k], start=1):
        row = sem_rows.get(f.chunk_id) or stored[f.chunk_id]
        results.append(
            HybridHitModel(
                rank=position,
                score=f.score,
                chunk_id=f.chunk_id,
                document_id=row.document_id,
                index=row.chunk_index,
                text=row.text,
                token_count=row.token_count,
                page_start=row.page_start,
                page_end=row.page_end,
                heuristic_headings=row.headings,
                segments=row.segments,
                document=SearchDocumentModel(filename=row.filename, sha256=row.sha256, created_at=row.created_at),
                contributions={
                    name: (ContributionModel(rank=c.rank, score=c.score, rrf=c.rrf) if (c := f.contributions.get(name)) else None)
                    for name in ("semantic", "keyword")
                },
            )
        )

    return HybridSearchResponse(
        query=body.query,
        top_k=body.top_k,
        document_ids=body.document_ids,
        model=_model_summary(model),
        fusion=FusionModel(k=body.rrf_k, candidate_depth=body.candidate_depth, fused_candidates=len(fused),
                           both_strategies=sum(1 for f in fused if f.strategies == 2), model_fingerprint_filter=True),
        degraded=kw_block.status != "ok",
        strategies={
            "semantic": SemanticStrategyModel(status="ok", requested_depth=body.candidate_depth, candidates=len(sem_ranked), latency_ms=sem_ms,
                                              query_token_count=embedded.token_counts[0], corpus=CorpusModel(**asdict(sem_result.counts))),
            "keyword": kw_block,
        },
        results=results,
    )
