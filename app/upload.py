"""Upload validation: declared type, bounded read, and PDF signature."""

from fastapi import UploadFile

from app.config import (
    ALLOWED_CONTENT_TYPES,
    PDF_SIGNATURE,
    PDF_SIGNATURE_SEARCH_WINDOW,
    UPLOAD_CHUNK_BYTES,
)
from app.errors import (
    EmptyFileError,
    FileTooLargeError,
    UnsupportedFileTypeError,
    too_large_message,
)


def check_declared_content_type(content_type: str | None) -> None:
    """Reject uploads whose declared media type is clearly not a PDF."""
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if media_type and media_type not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedFileTypeError(
            f"Expected a PDF upload, got content type '{media_type}'."
        )


async def read_upload_limited(
    file: UploadFile,
    max_bytes: int,
    chunk_size: int = UPLOAD_CHUNK_BYTES,
) -> bytes:
    """Read the upload in chunks, aborting as soon as it exceeds max_bytes."""
    if file.size is not None and file.size > max_bytes:
        raise FileTooLargeError(too_large_message(max_bytes))

    buffer = bytearray()
    while chunk := await file.read(chunk_size):
        if len(buffer) + len(chunk) > max_bytes:
            raise FileTooLargeError(too_large_message(max_bytes))
        buffer.extend(chunk)
    return bytes(buffer)


def check_pdf_signature(data: bytes) -> None:
    """Require the %PDF- header; content type alone is client-controlled."""
    if not data:
        raise EmptyFileError("Uploaded file is empty.")
    if PDF_SIGNATURE not in data[:PDF_SIGNATURE_SEARCH_WINDOW]:
        raise UnsupportedFileTypeError("Uploaded file is not a PDF.")
