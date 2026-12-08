"""Domain errors and their mapping to controlled HTTP responses."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class IngestionError(Exception):
    """Base class for every expected, client-caused failure."""

    status_code: int = 400
    code: str = "ingestion_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class FileTooLargeError(IngestionError):
    status_code = 413
    code = "file_too_large"


class UnsupportedFileTypeError(IngestionError):
    status_code = 415
    code = "unsupported_file_type"


class EmptyFileError(IngestionError):
    status_code = 400
    code = "empty_file"


class CorruptedPDFError(IngestionError):
    status_code = 422
    code = "corrupted_pdf"


class EncryptedPDFError(IngestionError):
    status_code = 422
    code = "encrypted_pdf"


class RequestBodyTooLargeError(StarletteHTTPException):
    """Raised from inside the ASGI receive channel while the body streams in.

    It must subclass Starlette's HTTPException: FastAPI re-raises those during
    form parsing, but wraps any other exception into a generic 400.
    """

    def __init__(self, limit: int) -> None:
        super().__init__(status_code=413, detail=too_large_message(limit))


def too_large_message(limit: int) -> str:
    return f"Upload exceeds the {limit // (1024 * 1024)} MB limit."


def error_payload(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}


async def _handle_ingestion_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, IngestionError)
    return JSONResponse(
        status_code=exc.status_code, content=error_payload(exc.code, exc.message)
    )


async def _handle_body_too_large(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestBodyTooLargeError)
    return JSONResponse(
        status_code=413,
        content=error_payload(FileTooLargeError.code, str(exc.detail)),
    )


async def _handle_embedding_error(_: Request, exc: Exception) -> JSONResponse:
    # EmbeddingError subclasses carry their own status_code/code (503 for a
    # model that cannot be loaded, 500 for internal failures).
    status = getattr(exc, "status_code", 500)
    code = getattr(exc, "code", "embedding_error")
    message = getattr(exc, "message", str(exc))
    headers = None
    if status == 503:
        headers = {"Retry-After": "1"}  # busy or starting up: worth retrying soon
        if code == "embedding_model_unavailable":
            message = "Embedding model unavailable."
    elif status >= 500:  # never leak internal detail
        message = "Internal embedding error."
    return JSONResponse(status_code=status, content=error_payload(code, message), headers=headers)


async def _handle_database_error(_: Request, exc: Exception) -> JSONResponse:
    # DatabaseUnavailableError is 503 (retry later); anything else is an
    # internal failure whose detail must not leak to the client.
    status = getattr(exc, "status_code", 500)
    code = getattr(exc, "code", "database_error")
    if status == 503:
        return JSONResponse(
            status_code=503,
            content=error_payload(code, "Database unavailable."),
            headers={"Retry-After": "1"},
        )
    return JSONResponse(status_code=status, content=error_payload(code, "Internal database error."))


def register_exception_handlers(app: FastAPI) -> None:
    from app.db import DatabaseError  # local: keeps app.errors import-light
    from app.embedding import EmbeddingError  # local: keeps app.errors free of numpy

    app.add_exception_handler(IngestionError, _handle_ingestion_error)
    app.add_exception_handler(RequestBodyTooLargeError, _handle_body_too_large)
    app.add_exception_handler(EmbeddingError, _handle_embedding_error)
    app.add_exception_handler(DatabaseError, _handle_database_error)


class InvalidChunkingConfigError(IngestionError, ValueError):
    status_code = 422
    code = "invalid_chunking_config"


class DocumentNotFoundError(IngestionError):
    status_code = 404
    code = "document_not_found"


class UnknownDocumentIdsError(IngestionError):
    """A search filter named document ids that do not exist."""

    status_code = 422
    code = "unknown_document_ids"
