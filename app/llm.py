"""Provider-independent interface to a text generation model.

The RAG layer (app/rag.py, the /rag/answer handler) talks only to this module:
a `PromptParts` in, an `LLMResult` out, one small error hierarchy. The vendor
SDK lives in exactly one adapter module (app/llm_gemini.py) that is imported
lazily by `load_llm_if_configured`, so the default test suite never imports it.

Secrets: an adapter receives its API key once, from the environment, and hands
it to its SDK client. Nothing in this module or in the error messages carries
the key or the prompt text; the error handler (app/errors.py) additionally
replaces every 5xx message with a fixed, client-safe sentence."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol

from app import config

# --- Errors --------------------------------------------------------------------------------


class LLMError(Exception):
    """Base: a failure of the generation step. `message` is for server-side
    logs; app/errors.py never forwards a 5xx message to the client."""

    status_code: int = 500
    code: str = "llm_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class LLMUnavailableError(LLMError):
    """No provider configured (LLM_PROVIDER=none or no API key)."""

    status_code = 503
    code = "llm_unavailable"


class LLMQuotaError(LLMError):
    """The provider refused for rate or quota reasons (HTTP 429). Retryable later."""

    status_code = 503
    code = "llm_quota_exceeded"


class LLMTimeoutError(LLMError):
    """The provider did not answer within LLM_TIMEOUT_SECONDS (one attempt, no hidden retry)."""

    status_code = 504
    code = "llm_timeout"


class LLMProviderError(LLMError):
    """Any other provider-side failure (5xx, unexpected 4xx, transport error)."""

    status_code = 502
    code = "llm_provider_error"


class LLMBlockedError(LLMError):
    """The provider returned no usable candidate (safety block, recitation, other finish reason)."""

    status_code = 502
    code = "llm_blocked"


class LLMTruncatedError(LLMError):
    """The output hit max_output_tokens; a truncated JSON document cannot be trusted."""

    status_code = 502
    code = "llm_truncated_output"


class LLMResponseError(LLMError):
    """The provider answered, but not with the JSON document the schema demands."""

    status_code = 502
    code = "llm_invalid_response"


# --- Data ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptParts:
    """The three parts are sent as three separate inputs, never concatenated
    into one string: the system instruction (ours), the evidence (retrieved
    text: untrusted data) and the user's question."""

    system: str
    evidence: str
    question: str


@dataclass(frozen=True)
class LLMUsage:
    prompt_tokens: int | None
    output_tokens: int | None
    thoughts_tokens: int | None
    total_tokens: int | None


@dataclass(frozen=True)
class LLMResult:
    text: str
    """The model's raw output text (expected: one JSON document)."""
    usage: LLMUsage
    finish_reason: str
    model: str
    """The model version the provider reports (may be more specific than the configured name)."""
    latency_ms: float


@dataclass(frozen=True)
class LLMIdentity:
    provider: str
    model: str
    timeout_seconds: float
    retries: int
    """Provider-side retry attempts beyond the first request; always 0 here (no hidden retries)."""


class LLMClient(Protocol):
    identity: LLMIdentity

    def generate(self, prompt: PromptParts, *, response_schema: dict[str, Any], max_output_tokens: int) -> LLMResult:
        """Blocking call; the handler runs it in a worker thread. Raises LLMError subclasses only."""
        ...


# --- Tool calling (Phase 17) ------------------------------------------------------------------
# Provider-neutral shapes for a function-calling conversation. The model only PROPOSES calls;
# the caller (app/agent/loop.py) validates and executes them and sends the results back. No
# provider-side automatic execution: the adapter must disable it.


@dataclass(frozen=True)
class ToolDeclaration:
    name: str
    description: str
    parameters: dict[str, Any]
    """JSON schema of the arguments (type object)."""


@dataclass(frozen=True)
class ToolCall:
    id: str | None
    """Provider call id when it gives one; echoed back with the result."""
    name: str
    args: dict[str, Any]
    """As the model produced them: UNVALIDATED."""


@dataclass(frozen=True)
class ToolResponse:
    call_id: str | None
    name: str
    response: dict[str, Any]


@dataclass(frozen=True)
class UserMessage:
    text: str


@dataclass(frozen=True)
class ModelMessage:
    text: str | None
    calls: tuple[ToolCall, ...]
    provider_content: Any = None
    """The provider's own turn object, replayed verbatim (Gemini needs its thought signatures back)."""


@dataclass(frozen=True)
class ToolResultMessage:
    results: tuple[ToolResponse, ...]


Message = UserMessage | ModelMessage | ToolResultMessage


@dataclass(frozen=True)
class ToolStep:
    """One model turn of a tool-calling conversation."""

    text: str | None
    calls: tuple[ToolCall, ...]
    provider_content: Any
    usage: LLMUsage
    finish_reason: str
    model: str
    latency_ms: float


class ToolCallingClient(LLMClient, Protocol):
    def generate_with_tools(self, system: str, messages: list[Message], tools: list[ToolDeclaration], *,
                            max_output_tokens: int) -> ToolStep:
        """Blocking; one model turn. Returns proposed calls and/or text, never executes anything.
        Raises LLMError subclasses only."""
        ...


# --- Configuration ----------------------------------------------------------------------------


def configured_provider() -> str:
    from app.db import load_dotenv  # local: keeps this module free of psycopg at import

    load_dotenv()
    return os.environ.get(config.LLM_PROVIDER_ENV, config.LLM_DEFAULT_PROVIDER).strip().lower() or config.LLM_DEFAULT_PROVIDER


def load_llm_if_configured() -> LLMClient | None:
    """The app's default loader. "none" or a missing API key → None (the service
    starts; POST /rag/answer answers 503 llm_unavailable). An unknown provider
    is a configuration error and stops the startup."""
    provider = configured_provider()
    if provider == "none":
        return None
    if provider == "gemini":
        from app.llm_gemini import GeminiClient

        return GeminiClient.from_env()
    raise ValueError(f"{config.LLM_PROVIDER_ENV}={provider!r} is not supported (gemini | none)")
