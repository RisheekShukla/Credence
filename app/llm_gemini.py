"""Gemini adapter for app/llm.py, through the official google-genai SDK.

This is the only module that imports `google.genai`. What it pins down,
because the SDK's defaults are not what the service wants:

* Timeout: `HttpOptions.timeout` is in MILLISECONDS; LLM_TIMEOUT_SECONDS is
  converted. Set on the client and on every request.
* Retries: the SDK retries 5 times by default with exponential backoff
  (`HttpRetryOptions.attempts` "default to 5"). We set attempts=1 (no retry) so
  a failing provider surfaces once, fast, with the real status, and the caller
  decides.
* Output: JSON mime type plus the JSON schema of the answer; the system
  instruction is passed through the dedicated `system_instruction` field, the
  evidence and the question are two separate user parts.
* Errors: the SDK's ClientError / ServerError (both carry `.code`) and the
  transport's timeouts are mapped to the LLMError hierarchy. Messages name the
  class and the HTTP status only: no prompt text, no key, no response body.
* Secrets: the key is read once by `from_env`, given to `genai.Client`, and not
  kept on this object."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from app import config
from app.llm import (
    LLMBlockedError,
    LLMIdentity,
    LLMProviderError,
    LLMQuotaError,
    LLMResponseError,
    LLMResult,
    LLMTimeoutError,
    LLMTruncatedError,
    LLMUsage,
    PromptParts,
)

log = logging.getLogger("credence.llm")

_ATTEMPTS = 1  # no hidden retries


def _http_options(timeout_seconds: float):
    from google.genai import types

    return types.HttpOptions(timeout=int(timeout_seconds * 1000), retry_options=types.HttpRetryOptions(attempts=_ATTEMPTS))


class GeminiClient:
    def __init__(self, client: Any, model: str, timeout_seconds: float = config.LLM_TIMEOUT_SECONDS) -> None:
        self._client = client  # holds the key internally; never read back
        self.identity = LLMIdentity(provider="gemini", model=model, timeout_seconds=timeout_seconds, retries=_ATTEMPTS - 1)

    @classmethod
    def from_env(cls) -> "GeminiClient | None":
        """GEMINI_API_KEY / GEMINI_MODEL from the environment, then .env. No key → None."""
        from app.db import load_dotenv

        load_dotenv()
        key = os.environ.get(config.GEMINI_API_KEY_ENV, "").strip()
        if not key:
            log.warning("%s is not set: POST /rag/answer will answer 503 llm_unavailable", config.GEMINI_API_KEY_ENV)
            return None
        model = os.environ.get(config.GEMINI_MODEL_ENV, "").strip() or config.GEMINI_DEFAULT_MODEL
        from google import genai

        client = genai.Client(api_key=key, http_options=_http_options(config.LLM_TIMEOUT_SECONDS))
        del key
        log.info("gemini client ready: model %s, timeout %.0f s, retries %d", model, config.LLM_TIMEOUT_SECONDS, _ATTEMPTS - 1)
        return cls(client, model)

    # --- generation ---------------------------------------------------------------------------

    def generate(self, prompt: PromptParts, *, response_schema: dict[str, Any], max_output_tokens: int) -> LLMResult:
        from google.genai import errors, types

        generation_config = types.GenerateContentConfig(
            system_instruction=prompt.system,
            response_mime_type="application/json",
            response_json_schema=response_schema,
            temperature=0.0,
            candidate_count=1,
            max_output_tokens=max_output_tokens,
            http_options=_http_options(self.identity.timeout_seconds),
        )
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt.evidence), types.Part.from_text(text=prompt.question)])]
        started = time.perf_counter()
        try:
            response = self._client.models.generate_content(model=self.identity.model, contents=contents, config=generation_config)
        except errors.ClientError as exc:
            if exc.code == 429:
                raise LLMQuotaError(f"gemini rejected the request: HTTP 429 (rate limit or quota)") from None
            raise LLMProviderError(f"gemini rejected the request: HTTP {exc.code}") from None
        except errors.ServerError as exc:
            raise LLMProviderError(f"gemini server error: HTTP {exc.code}") from None
        except Exception as exc:  # transport level: httpx timeouts, connection errors
            if _is_timeout(exc):
                raise LLMTimeoutError(f"gemini did not answer within {self.identity.timeout_seconds:.0f} s") from None
            raise LLMProviderError(f"gemini transport failure: {type(exc).__name__}") from None
        latency_ms = (time.perf_counter() - started) * 1000
        return _result(response, latency_ms, self.identity.model)


def _is_timeout(exc: BaseException) -> bool:
    try:
        import httpx

        if isinstance(exc, httpx.TimeoutException):
            return True
    except ImportError:  # pragma: no cover
        pass
    return isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower()


def _result(response: Any, latency_ms: float, configured_model: str) -> LLMResult:
    """Validate the SDK response shape; map blocked / truncated outcomes."""
    feedback = getattr(response, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        raise LLMBlockedError(f"gemini blocked the prompt: {_name(feedback.block_reason)}")
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        raise LLMBlockedError("gemini returned no candidates")
    candidate = candidates[0]
    finish = _name(getattr(candidate, "finish_reason", None)) or "FINISH_REASON_UNSPECIFIED"
    if finish == "MAX_TOKENS":
        raise LLMTruncatedError("gemini output hit max_output_tokens")
    if finish not in ("STOP", "FINISH_REASON_UNSPECIFIED"):
        raise LLMBlockedError(f"gemini stopped with finish reason {finish}")
    try:
        text = response.text
    except Exception as exc:
        raise LLMResponseError(f"gemini response has no text: {type(exc).__name__}") from None
    if not text or not text.strip():
        raise LLMResponseError("gemini response is empty")
    usage = getattr(response, "usage_metadata", None)
    return LLMResult(
        text=text,
        usage=LLMUsage(
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
            thoughts_tokens=getattr(usage, "thoughts_token_count", None),
            total_tokens=getattr(usage, "total_token_count", None),
        ),
        finish_reason=finish,
        model=getattr(response, "model_version", None) or configured_model,
        latency_ms=latency_ms,
    )


def _name(value: Any) -> str:
    if value is None:
        return ""
    return getattr(value, "name", None) or str(value)
