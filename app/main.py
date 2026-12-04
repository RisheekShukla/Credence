"""Application factory and ASGI entrypoint (`uvicorn app.main:app`)."""

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.api import router
from app.config import MAX_REQUEST_BYTES
from app.errors import register_exception_handlers
from app.limits import BodySizeLimitMiddleware


def create_app() -> FastAPI:
    app = FastAPI(title="PDF Ingestion Service", version="0.1.0")
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=MAX_REQUEST_BYTES)
    register_exception_handlers(app)
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    return app


app = create_app()
