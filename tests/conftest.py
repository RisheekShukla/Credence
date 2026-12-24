import os
from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import AGENT_ORCHESTRATOR_ENV, LLM_PROVIDER_ENV, OCR_TESSDATA_FALLBACK_ENV, OCR_TESSDATA_PATH_ENV, RERANKER_ENABLED_ENV
from app.db import apply_migrations, database_name, load_dotenv
from app.main import create_app
from tests.fake_embedding import fake_model
from tests.fake_llm import FakeLLM
from tests.fake_reranker import fake_reranker

TEST_DATABASE_URL_ENV = "TEST_DATABASE_URL"
OCR_TESSDATA_FROM_ENV = ""
"""The tessdata folder the developer had configured when pytest started (environment only, not .env);
the ocr-marked tests build their OCRConfig from it and skip when it is empty."""
LOOPBACK_CLIENT = ("127.0.0.1", 50000)
"""TestClient's default peer is ("testclient", 50000); the playground only
answers loopback peers, so the fixtures present as 127.0.0.1."""


def pytest_configure(config) -> None:
    # The app's default reranker loader reads RERANKER_ENABLED and would load the
    # real cross-encoder (torch, ~220 MB) in every test that builds an app without
    # naming a reranker_loader. Tests that want the real reranker pass
    # RerankerModel.load explicitly; tests of the endpoint pass a fake.
    os.environ[RERANKER_ENABLED_ENV] = "false"
    # Likewise the default LLM loader would read GEMINI_API_KEY from .env and build a
    # Gemini client; tests inject a scripted FakeLLM or None instead.
    os.environ[LLM_PROVIDER_ENV] = "none"
    # The agent's orchestrator: the built-in default, whatever a developer's environment or .env says
    # (agent tests choose one explicitly; empty = unset for the loader, and .env cannot re-populate it).
    os.environ[AGENT_ORCHESTRATOR_ENV] = ""
    # And the default OCR loader would honour a developer's TESSDATA_PREFIX; the financial
    # tests decide per test whether OCR is "available" (ocr marker) or not.
    global OCR_TESSDATA_FROM_ENV
    OCR_TESSDATA_FROM_ENV = os.environ.get(OCR_TESSDATA_PATH_ENV, "").strip() or os.environ.get(OCR_TESSDATA_FALLBACK_ENV, "").strip()
    os.environ[OCR_TESSDATA_PATH_ENV] = ""  # empty = unset for the loader; set (not popped) so .env cannot re-populate it
    os.environ[OCR_TESSDATA_FALLBACK_ENV] = ""


@pytest.fixture
def client() -> Iterator[TestClient]:
    """App with an in-memory fake embedding model, a fake reranker, a scripted
    fake LLM (no responses queued) and no database: offline, no torch. The fake embedder has the real model's
    512-token limit so default chunking configs are valid, but an 8-dimensional
    output and a ~40-word vocabulary."""
    app = create_app(model_loader=lambda: fake_model(max_tokens=512)[0], database=None, elasticsearch=None,
                     reranker_loader=lambda: fake_reranker()[0], llm_loader=lambda: FakeLLM(), ocr_loader=lambda: None)
    with TestClient(app, client=LOOPBACK_CLIENT) as test_client:
        yield test_client


# --- Database tests (pytest -m db) -------------------------------------------------------


def resolve_test_database_url() -> str:
    """TEST_DATABASE_URL from the environment or .env. Skips when unset or
    unreachable; FAILS (never skips) if it does not point at a *_test database,
    because the db fixtures truncate every table."""
    load_dotenv()
    url = os.environ.get(TEST_DATABASE_URL_ENV, "").strip()
    if not url:
        pytest.skip(f"{TEST_DATABASE_URL_ENV} not set (see .env.example)")
    name = database_name(url) or ""
    if not name.endswith("_test"):
        pytest.fail(
            f"{TEST_DATABASE_URL_ENV} points at database '{name}'; database tests only run "
            "against a database whose name ends in _test (they truncate tables)."
        )
    try:
        with psycopg.connect(url, connect_timeout=3):
            pass
    except psycopg.OperationalError as exc:
        pytest.skip(f"test database unreachable ({exc.__class__.__name__}); run: docker compose up -d")
    return url


@pytest.fixture(scope="session")
def db_url() -> str:
    url = resolve_test_database_url()
    apply_migrations(url)
    return url


@pytest.fixture(scope="module")
def db_url_module(db_url: str) -> str:
    """Module-scoped: emptied once per module, for fixtures that ingest a
    corpus once and share it across the module's tests."""
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute("TRUNCATE documents, index_outbox CASCADE")
    return db_url


@pytest.fixture
def db_conn(db_url: str) -> Iterator[psycopg.Connection]:
    """A plain connection to the migrated, emptied test database."""
    from pgvector.psycopg import register_vector
    from psycopg.rows import dict_row

    with psycopg.connect(db_url, row_factory=dict_row, autocommit=True) as conn:
        register_vector(conn)
        conn.execute("TRUNCATE documents, index_outbox CASCADE")
        yield conn


@pytest.fixture
def db_app(db_url: str, db_conn: psycopg.Connection):
    """App on the fake model at the real 384 dimensions, wired to the test DB."""
    model, backend = fake_model(dim=384, max_tokens=512)
    app = create_app(model_loader=lambda: model, database=db_url, elasticsearch=None)
    app.state.fake_backend = backend
    return app


@pytest.fixture
def db_client(db_app) -> Iterator[TestClient]:
    with TestClient(db_app, client=LOOPBACK_CLIENT) as test_client:
        yield test_client
