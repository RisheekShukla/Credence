"""HTTP routes."""

from dataclasses import asdict
from typing import Annotated

import numpy as np
from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from typing import Literal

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
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_MAX_TOKENS,
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_TARGET_TOKENS,
    MAX_UPLOAD_BYTES,
)
from app.embedding import (
    EmbeddingModel,
    EmbeddingOutputError,
    EmbeddingResult,
    TokenizerParityError,
    shared_tokenizer,
)
from app.extraction import PageText, extract_pages, extract_pages_with_layout
from app.inference import InferenceGate
from app.schemas import (
    ChunkingConfigModel,
    ChunkingDefaultsModel,
    ChunkingResponse,
    ChunkModel,
    EmbeddedChunkModel,
    EmbedDocumentResponse,
    ErrorResponse,
    ExtractionResponse,
    HeadingRefModel,
    InferenceStatsModel,
    LimitsModel,
    ModelIdentityModel,
    ModelInfoResponse,
    ModelSummary,
    PageResult,
    QueryEmbeddingRequest,
    QueryEmbeddingResponse,
    SegmentModel,
    SeparatorSegmentModel,
    SkippedPageModel,
    SourceSegmentModel,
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
