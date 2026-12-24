"""Database connectivity: configuration loading, the connection pool, the
startup schema check and the migration command.

    python -m app.db migrate      # apply db/migrations/*.sql not yet applied

Design: one `ConnectionPool` per process, opened in the FastAPI lifespan
(fail-fast, like the model). Request code borrows a connection only for the
short moments it talks to the database; nothing is held during inference.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row, tuple_row
from psycopg_pool import ConnectionPool, PoolTimeout

from app import config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIGRATIONS_DIR = PROJECT_ROOT / "db" / "migrations"
_MIGRATION_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


# --- Errors ------------------------------------------------------------------------------


class DatabaseError(Exception):
    """Base of every database failure surfaced to a request (HTTP 5xx)."""

    status_code: int = 500
    code: str = "database_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class DatabaseUnavailableError(DatabaseError):
    """Cannot get a working connection right now (down, refused, pool exhausted)."""

    status_code = 503
    code = "database_unavailable"


class DatabaseConfigError(RuntimeError):
    """DATABASE_URL missing. Raised at startup, never during a request."""


class DatabaseSchemaError(RuntimeError):
    """Schema not migrated or pgvector missing. Raised at startup, fail-fast."""


# --- Configuration -----------------------------------------------------------------------


def load_dotenv(path: Path = PROJECT_ROOT / config.DOTENV_FILENAME) -> dict[str, str]:
    """Read KEY=VALUE lines from a .env file into os.environ without overriding
    variables that are already set. Returns what the file defined. Minimal on
    purpose: no interpolation, no multi-line values."""
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded


def database_url(env_name: str = config.DATABASE_URL_ENV) -> str:
    """The connection URL for the app and the migrate command (same rules)."""
    load_dotenv()
    url = os.environ.get(env_name, "").strip()
    if not url:
        raise DatabaseConfigError(
            f"{env_name} is not set. Copy .env.example to .env and fill it in, "
            f"or export {env_name}."
        )
    return url


def database_name(conninfo: str) -> str | None:
    return psycopg.conninfo.conninfo_to_dict(conninfo).get("dbname")


LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def local_database(conninfo: str) -> bool:
    """True when every host in the URL is a loopback address (or none is given: a local socket)."""
    host = psycopg.conninfo.conninfo_to_dict(conninfo).get("host") or "localhost"
    return all(h.strip() in LOOPBACK_HOSTS for h in str(host).split(","))


# --- Migrations --------------------------------------------------------------------------


def migration_files(directory: Path = MIGRATIONS_DIR) -> list[tuple[int, Path]]:
    """(version, path) pairs in ascending order. File names: NNNN_snake_name.sql."""
    found: list[tuple[int, Path]] = []
    for path in sorted(directory.glob("*.sql")):
        match = _MIGRATION_NAME.match(path.name)
        if match is None:
            raise DatabaseSchemaError(f"bad migration file name: {path.name}")
        found.append((int(match.group(1)), path))
    versions = [v for v, _ in found]
    if len(set(versions)) != len(versions):
        raise DatabaseSchemaError(f"duplicate migration versions in {directory}")
    return found


def expected_schema_version() -> int:
    files = migration_files()
    return files[-1][0] if files else 0


def apply_migrations(conninfo: str) -> list[int]:
    """Apply every migration newer than the database's current version, each
    in its own transaction, recording it in schema_migrations. Returns the
    versions applied this run (empty when already up to date)."""
    applied: list[int] = []
    with psycopg.connect(conninfo) as conn:
        with conn.transaction():
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version INTEGER PRIMARY KEY,"
                " applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
            )
        current = _current_version(conn)
        for version, path in migration_files():
            if version <= current:
                continue
            with conn.transaction():
                conn.execute(path.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
            applied.append(version)
    # The LangGraph checkpoint tables (persistent assessments) are the library's own schema, created and
    # upgraded by its setup(); run here so one `migrate` prepares everything the service expects.
    from app.agent.checkpoint import setup_tables
    setup_tables(conninfo)
    return applied


def _current_version(conn: psycopg.Connection) -> int:
    # Explicit tuple rows: works whether the connection uses dict_row (pool) or not.
    with conn.cursor(row_factory=tuple_row) as cur:
        row = cur.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    return int(row[0]) if row else 0


# --- Pool --------------------------------------------------------------------------------


def _configure_connection(conn: psycopg.Connection) -> None:
    """Runs once for every new pooled connection: teach psycopg the `vector`
    type so numpy arrays go in and come out of VECTOR(384) columns directly."""
    register_vector(conn)


class Database:
    """Owns the connection pool. `open()` fails fast on an unreachable server,
    a missing pgvector extension or an unmigrated schema."""

    def __init__(
        self,
        conninfo: str,
        min_size: int = config.DB_POOL_MIN_SIZE,
        max_size: int = config.DB_POOL_MAX_SIZE,
    ) -> None:
        self.conninfo = conninfo
        self.pool = ConnectionPool(
            conninfo,
            min_size=min_size,
            max_size=max_size,
            open=False,
            configure=_configure_connection,
            kwargs={"row_factory": dict_row},
        )

    def open(self, timeout: float = config.DB_CONNECT_TIMEOUT_SECONDS) -> None:
        try:
            self.pool.open(wait=True, timeout=timeout)
        except (PoolTimeout, psycopg.OperationalError) as exc:
            self.pool.close()
            raise DatabaseUnavailableError(f"cannot connect to the database: {exc}") from exc
        try:
            self.check_schema()
        except Exception:
            self.pool.close()
            raise

    def close(self) -> None:
        self.pool.close()

    def check_schema(self) -> None:
        expected = expected_schema_version()
        with self.pool.connection() as conn:
            ext = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
            if ext is None:
                raise DatabaseSchemaError("pgvector extension is not installed in this database")
            has_table = conn.execute("SELECT to_regclass('schema_migrations') IS NOT NULL AS ok").fetchone()
            current = _current_version(conn) if has_table and has_table["ok"] else 0
            missing = [t for t in config.ASSESSMENT_CHECKPOINT_TABLES if not conn.execute("SELECT to_regclass(%s) IS NOT NULL AS ok", (t,)).fetchone()["ok"]]
        if current != expected:
            raise DatabaseSchemaError(
                f"schema is at version {current}, code expects {expected}; "
                "run: python -m app.db migrate"
            )
        if missing:
            raise DatabaseSchemaError(f"checkpoint tables missing ({', '.join(missing)}); run: python -m app.db migrate")

    @contextmanager
    def connection(self, timeout: float = config.DB_POOL_WAIT_TIMEOUT_SECONDS) -> Iterator[psycopg.Connection]:
        """Borrow a pooled connection. Returned (and rolled back if left open)
        when the block exits. Connectivity failures become a 503."""
        try:
            with self.pool.connection(timeout=timeout) as conn:
                yield conn
        except (PoolTimeout, psycopg.OperationalError) as exc:
            raise DatabaseUnavailableError(f"database unavailable: {exc}") from exc

    @property
    def stats(self) -> dict[str, int]:
        s = self.pool.get_stats()
        return {"pool_size": s.get("pool_size", 0), "pool_available": s.get("pool_available", 0),
                "requests_waiting": s.get("requests_waiting", 0)}


# --- Command line --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.db", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    migrate = sub.add_parser("migrate", help="apply pending migrations from db/migrations")
    migrate.add_argument("--url", help=f"connection URL (default: ${config.DATABASE_URL_ENV} / .env)")
    args = parser.parse_args(argv)

    url = args.url or database_url()
    print(f"database: {database_name(url)}")
    applied = apply_migrations(url)
    if applied:
        print("applied migrations: " + ", ".join(f"{v:04d}" for v in applied))
    else:
        print(f"already up to date (version {expected_schema_version():04d})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
