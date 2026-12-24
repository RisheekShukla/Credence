"""policy_lookup: the agent's access to the lending policy (agent + RAG).

RETRIEVAL ONLY. The tool embeds the model's query with the loaded embedding model (through the shared
inference gate, no database connection held) and runs the same exact cosine search as POST
/retrieval/search, restricted to the committed fictional policy corpus: the stored documents whose PDF
sha256 equals one of data/synthetic/corpus/pdf/*.pdf. Other uploads (including planted injection
documents) are never searched. No LLM generation call is made; the passages go back to the agent's model
as tool results, each with its own evidence id (P1, P2 …).

WHAT IS AND IS NOT CHECKED. A requirement finding must quote its passage verbatim (app/agent/findings.py).
A quote found in the passage proves the TEXT exists in the policy; it does not prove the model read it
correctly, that the passage applies to this applicant, or that nothing elsewhere in the policy changes it.
Retrieval scores are cosine similarities, uncalibrated, with no threshold."""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app import config

log = logging.getLogger("credence.agent")

SCORE_MEANING = "cosine similarity of query and passage, uncalibrated: a ranking signal, not a relevance guarantee"
RESULT_NOTE = ("Policy passages are fictional lending-policy text. Quote them exactly in requirement findings. A passage states a "
               "requirement; whether the applicant meets it is for the human reviewer, never for a finding.")


class PolicyUnavailableError(Exception):
    """The policy corpus cannot be searched (not ingested, no database, embedding busy …). `code` goes to the model."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code, self.detail = code, detail


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    filename: str | None
    headings: list[str]
    page_start: int
    page_end: int
    score: float
    text: str


@dataclass(frozen=True)
class PolicyHits:
    chunks: list[PolicyChunk]
    documents_found: int
    documents_expected: int
    candidate_chunks: int
    query_tokens: int | None


class PolicySource(Protocol):
    """Blocking; called from a worker thread."""

    def search(self, query: str, top_k: int) -> PolicyHits: ...


def corpus_sha256s(folder: Path = config.AGENT_POLICY_CORPUS_DIR) -> list[str]:
    """sha256 of every committed policy PDF (read on each call: eight small files)."""
    return sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.pdf")))


def _heading_texts(headings: list[dict[str, Any]]) -> list[str]:
    return [h["text"] for h in headings if isinstance(h, dict) and h.get("text")]


class DatabasePolicySource:
    """The real source: PostgreSQL + pgvector + the loaded embedding model."""

    def __init__(self, db, model, gate, folder: Path = config.AGENT_POLICY_CORPUS_DIR) -> None:
        self.db, self.model, self.gate, self.folder = db, model, gate, folder

    def search(self, query: str, top_k: int) -> PolicyHits:
        # Local imports: app.api imports the agent package's neighbours; keep this module importable on its own.
        from app.api import query_vector
        from app.db import DatabaseUnavailableError
        from app.inference import InferenceQueueFullError, InferenceQueueTimeoutError
        from app.repository import search_documents_by_sha256

        hashes = corpus_sha256s(self.folder)
        if not hashes:
            raise PolicyUnavailableError("policy_corpus_unavailable", "no policy PDFs found on the server")
        try:
            vector, tokens = query_vector(self.model, self.gate, query)  # 1. inference, no connection held
        except (InferenceQueueFullError, InferenceQueueTimeoutError):
            raise PolicyUnavailableError("policy_lookup_busy", "the embedding model is busy; try again later") from None
        try:
            with self.db.connection() as conn:  # 2. one short read-only snapshot
                found, result = search_documents_by_sha256(conn, vector, self.model.identity.fingerprint, top_k, hashes)
        except DatabaseUnavailableError:
            raise PolicyUnavailableError("policy_lookup_unavailable", "the policy database is unavailable") from None
        if found == 0:
            raise PolicyUnavailableError("policy_corpus_unavailable", "the policy corpus is not ingested on this server")
        chunks = [PolicyChunk(h.chunk_id, h.document_id, h.chunk_index, h.filename, _heading_texts(h.headings), h.page_start, h.page_end,
                              float(h.score), h.text) for h in result.hits]
        return PolicyHits(chunks, found, len(hashes), result.counts.candidate_chunks, tokens)


@dataclass
class PolicyLookup:
    """Per request: the source plus the lookup budget. Lookups of one request run one after another."""

    source: PolicySource
    max_lookups: int = config.AGENT_POLICY_MAX_LOOKUPS
    calls: int = 0
    errors: list[str] = field(default_factory=list)


def cut(text: str, limit: int = config.AGENT_POLICY_CHUNK_MAX_CHARS) -> tuple[str, bool]:
    return (text, False) if len(text) <= limit else (text[: limit - 1] + "…", True)


def passage(chunk: PolicyChunk, rank: int) -> dict[str, Any]:
    """One passage as the model sees it and as it is kept as evidence (without its evidence id)."""
    text, truncated = cut(chunk.text)
    return {
        "rank": rank,
        "document": {"id": str(chunk.document_id), "filename": chunk.filename},
        "section": chunk.headings[-1] if chunk.headings else None,
        "headings": chunk.headings,
        "pages": {"start": chunk.page_start, "end": chunk.page_end},
        "chunk_id": str(chunk.chunk_id),
        "chunk_index": chunk.chunk_index,
        "score": round(chunk.score, 4),
        "text": text,
        "text_truncated": truncated,
    }


SOURCE_ERRORS = ("policy_corpus_unavailable", "policy_lookup_busy", "policy_lookup_unavailable")


def lookups_in(trace) -> int:
    """Lookups that counted against the budget (reached the source), from a run's trace: used to rebuild
    PolicyLookup when a persistent assessment resumes, so a restart cannot reset the budget."""
    return sum(1 for t in trace if t.kind == "tool" and t.detail.get("tool") == "policy_lookup"
               and (t.detail.get("status") == "ok" or t.detail.get("error_code") in SOURCE_ERRORS))
