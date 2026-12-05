"""HTTP routes."""

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, File, Query, UploadFile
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
from app.embedding import shared_tokenizer
from app.extraction import PageText, extract_pages, extract_pages_with_layout
from app.schemas import (
    ChunkingConfigModel,
    ChunkingResponse,
    ChunkModel,
    ErrorResponse,
    ExtractionResponse,
    HeadingRefModel,
    PageResult,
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


def _chunk_model(chunk: Chunk) -> ChunkModel:
    segments: list[SegmentModel] = [
        SourceSegmentModel(**asdict(seg))
        if isinstance(seg, SourceSegment)
        else SeparatorSegmentModel(**asdict(seg))
        for seg in chunk.segments
    ]
    return ChunkModel(
        chunk_id=chunk.chunk_id,
        index=chunk.index,
        text=chunk.text,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        segments=segments,
        heuristic_headings=[HeadingRefModel(**asdict(h)) for h in chunk.heuristic_headings],
        token_count=chunk.token_count,
    )
