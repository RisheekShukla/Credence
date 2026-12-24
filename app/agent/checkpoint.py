"""The LangGraph PostgreSQL checkpointer as used by persistent assessments (Phase 20).

WHY THE SYNC SAVER. langgraph-checkpoint-postgres offers PostgresSaver (psycopg, sync) and AsyncPostgresSaver
(psycopg async). psycopg's async mode refuses Windows' default ProactorEventLoop, which uvicorn and the test
client use here, so the graph's async calls (aget_tuple, aput …) are served by the sync saver in a worker
thread: the same arrangement as every other database call in this service (run_in_threadpool).

WHAT MAY BE DESERIALIZED. A checkpoint is read back into Python objects. The serializer restores only the
classes listed in ALLOWED_TYPES (msgpack allowlist, no pickle fallback); anything else in a checkpoint is
refused. The list is exactly the types the agent state holds; a test checks a real state round-trips.

Tuples come back as lists (msgpack has no tuple); the agent code only iterates them."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app import config

ALLOWED_TYPES: tuple[tuple[str, str], ...] = (
    *(("app.llm", n) for n in ("UserMessage", "ModelMessage", "ToolCall", "ToolResultMessage", "ToolResponse", "ToolStep", "LLMUsage")),
    ("app.agent.loop", "TraceStep"),
    ("app.agent.loop", "EvidenceRecord"),
    *(("app.agent.findings", n) for n in ("EvidenceRef", "Validated", "Finding", "DroppedFinding")),
    ("app.findoc.salary_match_schemas", "SalaryCreditMatchResponse"),
    ("google.genai.types", "Content"),  # Gemini's model turns, replayed verbatim (thought signatures)
)


def serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=list(ALLOWED_TYPES))


class ThreadedPostgresSaver(PostgresSaver):
    """PostgresSaver whose async interface runs the sync implementation in a worker thread."""

    async def aget_tuple(self, cfg):
        return await asyncio.to_thread(self.get_tuple, cfg)

    async def alist(self, cfg, *, filter=None, before=None, limit=None) -> AsyncIterator[Any]:
        for item in await asyncio.to_thread(lambda: list(self.list(cfg, filter=filter, before=before, limit=limit))):
            yield item

    async def aput(self, cfg, checkpoint, metadata, new_versions):
        return await asyncio.to_thread(self.put, cfg, checkpoint, metadata, new_versions)

    async def aput_writes(self, cfg, writes, task_id, task_path=""):
        return await asyncio.to_thread(self.put_writes, cfg, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        return await asyncio.to_thread(self.delete_thread, thread_id)


def open_pool(conninfo: str) -> ConnectionPool:
    """The saver's own small pool: it needs autocommit + dict rows (our main pool uses transactions)."""
    pool = ConnectionPool(conninfo, min_size=1, max_size=config.ASSESSMENT_CHECKPOINT_POOL_MAX, open=False,
                          kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
    pool.open(wait=True, timeout=config.DB_CONNECT_TIMEOUT_SECONDS)
    return pool


def saver_for(pool: ConnectionPool) -> ThreadedPostgresSaver:
    return ThreadedPostgresSaver(pool, serde=serializer())


def setup_tables(conninfo: str) -> None:
    """Create or upgrade the library's checkpoint tables (idempotent; the library tracks its own migrations)."""
    with PostgresSaver.from_conn_string(conninfo) as saver:
        saver.setup()
