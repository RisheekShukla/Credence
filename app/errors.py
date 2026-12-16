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
    headers = {"Retry-After": "1"} if exc.status_code == 503 else None  # ocr_unavailable / ocr_busy are retryable
    return JSONResponse(
        status_code=exc.status_code, content=error_payload(exc.code, exc.message), headers=headers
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


def public_keyword_error(exc: Exception) -> tuple[int, str, str]:
    """(status, code, client-safe message) for a KeywordSearchError. 503: not
    configured / unreachable / index missing (retry after fixing the
    deployment); 500: any other Elasticsearch failure, detail stays server-side.
    Shared by the error handler and the hybrid endpoint's degraded block."""
    status = getattr(exc, "status_code", 500)
    code = getattr(exc, "code", "keyword_search_error")
    if status != 503:
        return status, code, "Internal keyword search error."
    message = "Keyword search unavailable." if code == "keyword_search_unavailable" else "Keyword index missing; start the outbox worker and run backfill."
    if "not configured" in getattr(exc, "message", ""):
        message = "Keyword search is not configured (ELASTICSEARCH_URL unset)."
    return status, code, message


async def _handle_keyword_search_error(_: Request, exc: Exception) -> JSONResponse:
    status, code, message = public_keyword_error(exc)
    if status == 503:
        return JSONResponse(status_code=503, content=error_payload(code, message), headers={"Retry-After": "1"})
    return JSONResponse(status_code=status, content=error_payload(code, message))


async def _handle_reranker_error(_: Request, exc: Exception) -> JSONResponse:
    # Same policy as the embedding errors: 422 keeps its message (client fault),
    # 503 is retryable (disabled or not loadable), any other 5xx hides the detail.
    status = getattr(exc, "status_code", 500)
    code = getattr(exc, "code", "reranker_error")
    message = getattr(exc, "message", str(exc))
    headers = None
    if status == 503:
        headers = {"Retry-After": "1"}
        message = "Reranker is not enabled (RERANKER_ENABLED=false)." if code == "reranker_unavailable" else "Reranker model unavailable."
    elif status >= 500:
        message = "Internal reranking error."
    return JSONResponse(status_code=status, content=error_payload(code, message), headers=headers)


_LLM_MESSAGES = {
    "llm_unavailable": "Answer generation is not configured (no LLM provider or API key).",
    "llm_quota_exceeded": "The LLM provider is rate-limiting or out of quota; retry later.",
    "llm_timeout": "The LLM provider did not answer in time.",
    "llm_provider_error": "The LLM provider failed.",
    "llm_blocked": "The LLM provider returned no usable answer.",
    "llm_truncated_output": "The LLM answer was cut off before it was complete.",
    "llm_invalid_response": "The LLM answer was not in the expected format.",
}


async def _handle_llm_error(_: Request, exc: Exception) -> JSONResponse:
    # Every message is a fixed sentence chosen by the error code: the exception's
    # own message (which may quote provider detail) stays server-side, and no
    # prompt text or credential can reach the client.
    status = getattr(exc, "status_code", 500)
    code = getattr(exc, "code", "llm_error")
    message = _LLM_MESSAGES.get(code, "Internal answer generation error.")
    headers = {"Retry-After": "30"} if code == "llm_quota_exceeded" else ({"Retry-After": "1"} if status == 503 else None)
    return JSONResponse(status_code=status, content=error_payload(code, message), headers=headers)


def register_exception_handlers(app: FastAPI) -> None:
    from app.db import DatabaseError  # local: keeps app.errors import-light
    from app.embedding import EmbeddingError  # local: keeps app.errors free of numpy
    from app.keyword_index import KeywordSearchError
    from app.llm import LLMError
    from app.reranker import RerankerError

    app.add_exception_handler(IngestionError, _handle_ingestion_error)
    app.add_exception_handler(RequestBodyTooLargeError, _handle_body_too_large)
    app.add_exception_handler(EmbeddingError, _handle_embedding_error)
    app.add_exception_handler(DatabaseError, _handle_database_error)
    app.add_exception_handler(KeywordSearchError, _handle_keyword_search_error)
    app.add_exception_handler(RerankerError, _handle_reranker_error)
    app.add_exception_handler(LLMError, _handle_llm_error)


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


class TooManyPagesError(IngestionError):
    """The financial extraction endpoint accepts short documents only (FINDOC_MAX_PAGES)."""

    status_code = 422
    code = "too_many_pages"


class PageTooLargeError(IngestionError):
    """A page that needs OCR would render to more than OCR_MAX_PIXELS pixels at OCR_DPI."""

    status_code = 422
    code = "page_too_large"


class TooManyOCRPagesError(IngestionError):
    """More scanned pages than BANKSTMT_MAX_OCR_PAGES: refused before any rendering."""

    status_code = 422
    code = "too_many_ocr_pages"


class TooManyTransactionsError(IngestionError):
    status_code = 422
    code = "too_many_transactions"


class OCRUnavailableError(IngestionError):
    """A page needs OCR but no tessdata is configured (OCR_TESSDATA_PATH / TESSDATA_PREFIX)."""

    status_code = 503
    code = "ocr_unavailable"


class OCRBusyError(IngestionError):
    """The OCR gate's waiting line is full or the wait timed out; retry shortly."""

    status_code = 503
    code = "ocr_busy"


class OCRFailedError(IngestionError):
    """Tesseract failed on a page. The message names the page only, never library detail."""

    status_code = 502
    code = "ocr_failed"


class EmptyQueryError(IngestionError):
    """Blank keyword query (the semantic path raises the embedding module's own empty_query)."""

    status_code = 422
    code = "empty_query"
