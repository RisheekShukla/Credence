"""Application factory and ASGI entrypoint (`uvicorn app.main:app`).

Run with a single Uvicorn worker: the embedding model lives in this process
and the inference gate is per process.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app import playground
from app.api import router
from app.config import (
    INFERENCE_MAX_WAITING,
    INFERENCE_WAIT_TIMEOUT_SECONDS,
    LLM_MAX_CONCURRENT_REQUESTS,
    MAX_REQUEST_BYTES,
    OCR_MAX_WAITING,
    OCR_WAIT_TIMEOUT_SECONDS,
)
from app.db import Database, database_url, local_database
from app.embedding import EmbeddingModel
from app.errors import register_exception_handlers
from app.findoc.api import router as financial_router
from app.findoc.bank_api import router as bank_statement_router
from app.findoc.salary_match_api import router as salary_match_router
from app.agent.api import orchestrator_from_env, router as agent_router, runner_for
from app.agent.policy import DatabasePolicySource
from app.agent.assessments_api import router as assessments_router
from app.findoc.ocr import OCRConfig, load_ocr_if_configured
from app.inference import InferenceGate
from app.keyword_index import KeywordIndex, elasticsearch_index, elasticsearch_url
from app.llm import LLMClient, load_llm_if_configured
from app.limits import BodySizeLimitMiddleware
from app.reranker import RerankerModel

FROM_ENV = object()
"""Sentinel: read DATABASE_URL / ELASTICSEARCH_URL at startup (the normal case)."""

log = logging.getLogger("credence")


def create_app(
    model_loader: Callable[[], EmbeddingModel] = EmbeddingModel.load,
    inference_gate: InferenceGate | None = None,
    database: str | None | object = FROM_ENV,
    elasticsearch: str | None | KeywordIndex | object = FROM_ENV,
    reranker_loader: Callable[[], RerankerModel | None] = RerankerModel.load_if_enabled,
    llm_loader: Callable[[], LLMClient | None] = load_llm_if_configured,
    ocr_loader: Callable[[], OCRConfig | None] = load_ocr_if_configured,
    agent_orchestrator: Callable[[], str] = orchestrator_from_env,
) -> FastAPI:
    """`model_loader` runs once at startup (lifespan). It is a parameter so tests
    can supply an in-memory fake instead of loading torch and the real model.

    `reranker_loader` likewise returns the cross-encoder, or None for a service
    without reranking (the default reads RERANKER_ENABLED; POST /retrieval/rerank
    then answers 503 reranker_unavailable). Like the embedder it is loaded at
    startup and fails fast; tests pass a fake or `lambda: None`.

    `llm_loader` returns the generation client for POST /rag/answer, or None for
    a service without generation (the default reads LLM_PROVIDER / GEMINI_API_KEY;
    unset → 503 llm_unavailable per request, nothing else changes). Tests pass a
    scripted fake; the vendor SDK is imported only by the Gemini adapter.

    `ocr_loader` returns the tessdata configuration for the financial page reader
    (POST /financial/salary-slip/extract), or None for a service without OCR (the
    default reads OCR_TESSDATA_PATH / TESSDATA_PREFIX; unset → native PDFs only,
    a scanned page answers 503 ocr_unavailable). A configured folder without the
    language file stops the startup. Tests pass `lambda: None`.

    `agent_orchestrator` names the orchestrator of POST /agent/assess (manual |
    langgraph; the default reads AGENT_ORCHESTRATOR, langgraph when unset). An
    unknown name stops the startup.

    `database`: a connection URL, or FROM_ENV (default) to read DATABASE_URL at
    startup and fail fast when it is missing or unreachable. Tests of the
    stateless endpoints pass None: the app then starts without a pool and the
    persistence routes answer 503 database_unavailable.

    `elasticsearch`: a node URL, a ready `KeywordIndex` (tests inject a fake
    client this way), None for "not configured", or FROM_ENV (default) to read
    ELASTICSEARCH_URL. Unlike the database it is OPTIONAL: unset means
    /retrieval/keyword answers 503 keyword_search_unavailable, while a URL that
    is set but unreachable fails the startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Fail fast: if the model cannot be loaded or verified, or the database
        # is unreachable / unmigrated, the exception propagates and the server
        # does not start. A half-working service would hide a misconfiguration.
        app.state.embedder = model_loader()
        app.state.reranker = reranker_loader()  # None = reranking disabled; the gate below is shared by both models
        app.state.llm = llm_loader()  # None = no answer generation; the key stays inside the adapter's SDK client
        app.state.llm_slots = asyncio.Semaphore(LLM_MAX_CONCURRENT_REQUESTS)
        app.state.llm_in_flight = 0
        app.state.agent_orchestrator = agent_orchestrator()
        app.state.agent_runner = runner_for(app.state.agent_orchestrator)
        app.state.gate = inference_gate or InferenceGate(
            INFERENCE_MAX_WAITING, INFERENCE_WAIT_TIMEOUT_SECONDS
        )
        app.state.ocr = ocr_loader()  # None = no OCR; the path stays server-side
        app.state.ocr_gate = InferenceGate(OCR_MAX_WAITING, OCR_WAIT_TIMEOUT_SECONDS)  # bounds the financial page reader's queue
        url = database_url() if database is FROM_ENV else database
        app.state.db = None
        app.state.keyword_index = None
        if url is not None:
            db = Database(str(url))
            db.open()  # connects, checks pgvector + schema version
            app.state.db = db
        # The agent's policy_lookup needs the database; without one the tool is simply not offered.
        app.state.policy_source = DatabasePolicySource(app.state.db, app.state.embedder, app.state.gate) if app.state.db is not None else None
        try:
            es = elasticsearch_url() if elasticsearch is FROM_ENV else elasticsearch
            if isinstance(es, KeywordIndex):
                app.state.keyword_index = es
            elif es is not None:
                app.state.keyword_index = KeywordIndex.connect(str(es), elasticsearch_index())  # info() or fail
        except Exception:
            if app.state.db is not None:
                app.state.db.close()
            raise
        # Persistent assessments (Phase 20): only with a database on a loopback host (local development).
        app.state.assessments, app.state.assessments_disabled_reason, checkpoint_pool = None, None, None
        try:
            if app.state.db is None:
                app.state.assessments_disabled_reason = "no database configured"
            elif not local_database(str(url)):
                app.state.assessments_disabled_reason = "the database is not on a loopback host (persistent assessments are local-only)"
                log.warning("persistent assessments disabled: %s", app.state.assessments_disabled_reason)
            else:
                from app.agent import checkpoint
                from app.agent.assessments import Runner
                checkpoint_pool = checkpoint.open_pool(str(url))
                app.state.assessments = Runner(app.state, app.state.db, checkpoint.saver_for(checkpoint_pool))
                await app.state.assessments.start()  # recovers what a previous process left unfinished
        except Exception:
            if checkpoint_pool is not None:
                checkpoint_pool.close()
            if app.state.keyword_index is not None:
                app.state.keyword_index.close()
            if app.state.db is not None:
                app.state.db.close()
            raise
        try:
            yield
        finally:
            if app.state.assessments is not None:
                await app.state.assessments.stop()
            if checkpoint_pool is not None:
                checkpoint_pool.close()
            if app.state.keyword_index is not None:
                app.state.keyword_index.close()
            if app.state.db is not None:
                app.state.db.close()

    app = FastAPI(title="Credence Document Service", version="0.3.0", lifespan=lifespan)
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=MAX_REQUEST_BYTES)
    app.add_middleware(playground.LoopbackOnly)  # /playground* only answers to the loopback peer
    app.add_middleware(playground.LoopbackOnly, prefix="/agent/assessments")  # persistent assessments: local development only
    register_exception_handlers(app)
    app.include_router(router)
    app.include_router(financial_router)  # financial documents (Phase 14): stateless, separate from the RAG pipeline
    app.include_router(bank_statement_router)  # bank statements (Phase 15)
    app.include_router(salary_match_router)  # salary slip ↔ bank credit matching (Phase 16): deterministic, no provider call
    app.include_router(agent_router)  # bounded tool-calling agent over the financial tools (Phase 17)
    app.include_router(assessments_router)  # persistent assessments + human review (Phase 20), local-only
    app.include_router(playground.router)  # local developer page; not part of the API contract
    app.mount("/playground/static", playground.static_files, name="playground-static")

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    return app


app = create_app()
