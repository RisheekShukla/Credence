"""Application factory and ASGI entrypoint (`uvicorn app.main:app`).

Run with a single Uvicorn worker: the embedding model lives in this process
and the inference gate is per process.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.api import router
from app.config import (
    INFERENCE_MAX_WAITING,
    INFERENCE_WAIT_TIMEOUT_SECONDS,
    MAX_REQUEST_BYTES,
)
from app.embedding import EmbeddingModel
from app.errors import register_exception_handlers
from app.inference import InferenceGate
from app.limits import BodySizeLimitMiddleware


def create_app(
    model_loader: Callable[[], EmbeddingModel] = EmbeddingModel.load,
    inference_gate: InferenceGate | None = None,
) -> FastAPI:
    """`model_loader` runs once at startup (lifespan). It is a parameter so tests
    can supply an in-memory fake instead of loading torch and the real model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Fail fast: if the model cannot be loaded or verified, the exception
        # propagates and the server does not start. A half-working service
        # would hide a misconfiguration.
        app.state.embedder = model_loader()
        app.state.gate = inference_gate or InferenceGate(
            INFERENCE_MAX_WAITING, INFERENCE_WAIT_TIMEOUT_SECONDS
        )
        yield

    app = FastAPI(title="Credence Document Service", version="0.2.0", lifespan=lifespan)
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=MAX_REQUEST_BYTES)
    register_exception_handlers(app)
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    return app


app = create_app()
