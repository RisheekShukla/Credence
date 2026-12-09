"""Retrieval Playground: a disposable, local-only developer page for exploring
POST /retrieval/search visually. Plain HTML/CSS/JS served by FastAPI; it only
calls the existing public endpoints. Hidden from the OpenAPI schema.

    GET /playground                  the page
    GET /playground/eval-queries     data/synthetic/eval/queries.json (labelled presets)
    GET /playground/static/...       css / js

Access: `LoopbackOnly` answers 404 to any request under /playground whose
TCP peer is not the loopback interface. Hiding the routes from OpenAPI is not
access control; this is. Do not put the service behind a reverse proxy that
would make every client look local.
"""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

STATIC_DIR = Path(__file__).resolve().parent / "static" / "playground"
EVAL_QUERIES = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "eval" / "queries.json"
PREFIX = "/playground"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})

router = APIRouter(include_in_schema=False)
static_files = StaticFiles(directory=STATIC_DIR)


class LoopbackOnly:
    """Pure ASGI middleware: 404 for /playground* unless the peer is loopback."""

    def __init__(self, app: ASGIApp, prefix: str = PREFIX) -> None:
        self.app = app
        self.prefix = prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].startswith(self.prefix):
            client = scope.get("client")
            host = client[0] if client else None
            if host not in LOOPBACK_HOSTS:
                response = JSONResponse(status_code=404, content={"error": {"code": "not_found", "message": "Not Found"}})
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


@router.get("/playground")
async def playground_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@router.get("/playground/eval-queries", response_model=None)
async def eval_queries() -> Response:
    if not EVAL_QUERIES.is_file():
        return JSONResponse(status_code=404, content={"error": {"code": "eval_queries_missing", "message": str(EVAL_QUERIES)}})
    return FileResponse(EVAL_QUERIES, media_type="application/json", headers={"Cache-Control": "no-store"})
