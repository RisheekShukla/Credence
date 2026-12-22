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
  kept on this object.
* Tool calling (Phase 17, `generate_with_tools`): native function declarations
  with JSON-schema parameters, `automatic_function_calling.disable=True` (the
  SDK would otherwise EXECUTE Python callables itself) and mode AUTO; the model's
  turn is returned with its proposed calls and replayed verbatim on the next
  turn (Gemini 3 requires its thought signatures back). Nothing is executed here."""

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
    Message,
    ModelMessage,
    PromptParts,
    ToolCall,
    ToolDeclaration,
    ToolResultMessage,
    ToolStep,
    UserMessage,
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
        from google.genai import types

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
        response, latency_ms = self._send(contents, generation_config)
        return _result(response, latency_ms, self.identity.model)

    def generate_with_tools(self, system: str, messages: list[Message], tools: list[ToolDeclaration], *,
                            max_output_tokens: int) -> ToolStep:
        from google.genai import types

        generation_config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[types.FunctionDeclaration(name=t.name, description=t.description, parameters_json_schema=t.parameters)
                                                     for t in tools])],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.AUTO)),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.0,
            candidate_count=1,
            max_output_tokens=max_output_tokens,
            http_options=_http_options(self.identity.timeout_seconds),
        )
        response, latency_ms = self._send(_contents(messages), generation_config)
        return _tool_step(response, latency_ms, self.identity.model)

    def _send(self, contents: list, generation_config) -> tuple[Any, float]:
        """One request, one attempt; SDK and transport errors mapped to the LLMError hierarchy."""
        from google.genai import errors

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
        return response, (time.perf_counter() - started) * 1000


def _contents(messages: list[Message]) -> list:
    from google.genai import types

    out = []
    for m in messages:
        if isinstance(m, UserMessage):
            out.append(types.Content(role="user", parts=[types.Part.from_text(text=m.text)]))
        elif isinstance(m, ModelMessage):
            if m.provider_content is not None:
                out.append(m.provider_content)  # verbatim: keeps thought signatures
            else:
                parts = ([types.Part.from_text(text=m.text)] if m.text else []) + [
                    types.Part(function_call=types.FunctionCall(id=c.id, name=c.name, args=c.args)) for c in m.calls]
                out.append(types.Content(role="model", parts=parts))
        elif isinstance(m, ToolResultMessage):
            out.append(types.Content(role="user", parts=[types.Part.from_function_response(name=r.name, response=r.response, id=r.call_id)
                                                         for r in m.results]))
        else:  # pragma: no cover - programming error
            raise TypeError(f"unknown message type {type(m).__name__}")
    return out


def _tool_step(response: Any, latency_ms: float, configured_model: str) -> ToolStep:
    """Same block / truncation rules as `_result`; a turn must carry calls or text."""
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
    if finish == "MALFORMED_FUNCTION_CALL":
        raise LLMResponseError("gemini produced a malformed function call")
    if finish not in ("STOP", "FINISH_REASON_UNSPECIFIED"):
        raise LLMBlockedError(f"gemini stopped with finish reason {finish}")
    content = getattr(candidate, "content", None)
    parts = list(getattr(content, "parts", None) or [])
    calls = tuple(ToolCall(id=getattr(fc, "id", None), name=fc.name, args=dict(fc.args or {}))
                  for part in parts if (fc := getattr(part, "function_call", None)) is not None)
    text = "".join(t for part in parts if not getattr(part, "thought", False) and (t := getattr(part, "text", None))) or None
    if not calls and not (text and text.strip()):
        raise LLMResponseError("gemini turn has neither function calls nor text")
    usage = getattr(response, "usage_metadata", None)
    return ToolStep(
        text=text, calls=calls, provider_content=content,
        usage=LLMUsage(prompt_tokens=getattr(usage, "prompt_token_count", None), output_tokens=getattr(usage, "candidates_token_count", None),
                       thoughts_tokens=getattr(usage, "thoughts_token_count", None), total_tokens=getattr(usage, "total_token_count", None)),
        finish_reason=finish, model=getattr(response, "model_version", None) or configured_model, latency_ms=latency_ms,
    )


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
