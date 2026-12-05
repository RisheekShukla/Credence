"""API response models."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field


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
