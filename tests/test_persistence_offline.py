"""Persistence behaviour that needs no database server."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db import (
    DatabaseConfigError,
    DatabaseUnavailableError,
    database_name,
    database_url,
    expected_schema_version,
    load_dotenv,
    migration_files,
)
from app.main import create_app
from tests.fake_embedding import fake_model
from tests.pdf_builders import build_pdf, text_page


def test_persistence_routes_answer_503_without_a_database(client: TestClient) -> None:
    pdf = build_pdf(text_page("Refunds are allowed within thirty days."))

    ingest = client.post("/documents/ingest", files={"file": ("p.pdf", pdf, "application/pdf")})
    listing = client.get("/documents")
    detail = client.get("/documents/00000000-0000-0000-0000-000000000000")

    for response in (ingest, listing, detail):
        assert response.status_code == 503, response.text
        assert response.json() == {"error": {"code": "database_unavailable", "message": "Database unavailable."}}
        assert response.headers["retry-after"] == "1"


def test_startup_fails_fast_when_the_database_is_unreachable() -> None:
    # Port 9 (discard) is never a Postgres server; the refusal is immediate.
    app = create_app(
        model_loader=lambda: fake_model(max_tokens=512)[0],
        database="postgresql://nobody:nothing@127.0.0.1:9/credence_test?connect_timeout=2",
        elasticsearch=None,
    )
    with pytest.raises(DatabaseUnavailableError):
        with TestClient(app):
            pass


def test_startup_fails_fast_when_database_url_is_missing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("app.db.PROJECT_ROOT", tmp_path)  # no .env to fall back on
    monkeypatch.setattr("app.db.load_dotenv", lambda path=None: {})

    with pytest.raises(DatabaseConfigError):
        database_url()


def test_dotenv_fills_only_missing_variables(monkeypatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nDATABASE_URL=postgresql://a:b@h/one\nOTHER='quoted'\n", encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL", "postgresql://a:b@h/already_set")
    monkeypatch.delenv("OTHER", raising=False)

    loaded = load_dotenv(env_file)

    assert loaded == {"DATABASE_URL": "postgresql://a:b@h/one", "OTHER": "quoted"}
    assert database_name(database_url()) == "already_set"  # environment wins over .env
    import os
    assert os.environ["OTHER"] == "quoted"


def test_migrations_are_numbered_and_expected_version_is_the_last() -> None:
    files = migration_files()

    assert [v for v, _ in files] == list(range(1, len(files) + 1))
    assert files[0][1].name == "0001_initial.sql"
    assert expected_schema_version() == len(files)
