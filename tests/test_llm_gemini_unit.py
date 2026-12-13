"""The Gemini adapter against a stubbed SDK client: what it sends (three
separate parts, JSON schema, timeout in milliseconds, exactly one attempt) and
how it maps every outcome (429, other 4xx, 5xx, transport timeout, blocked
prompt, no candidates, MAX_TOKENS, empty text, usage). No network. Skipped when
google-genai is not installed."""

from types import SimpleNamespace

import httpx
import pytest

from app import config
from app.llm import (
    LLMBlockedError,
    LLMProviderError,
    LLMQuotaError,
    LLMResponseError,
    LLMTimeoutError,
    LLMTruncatedError,
    PromptParts,
)

genai = pytest.importorskip("google.genai")
from google.genai import errors, types  # noqa: E402

from app.llm_gemini import GeminiClient  # noqa: E402

PROMPT = PromptParts(system="rules", evidence="<<EVIDENCE E1 x>>text<<END E1 x>>", question="QUESTION:\nage?")
SCHEMA = {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]}


class StubModels:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def client_with(outcome) -> tuple[GeminiClient, StubModels]:
    models = StubModels(outcome)
    return GeminiClient(SimpleNamespace(models=models), "gemini-test", timeout_seconds=7.0), models


def response(text='{"status": "answered"}', finish=types.FinishReason.STOP, block=None, candidates=True, usage=True):
    cand = [SimpleNamespace(finish_reason=finish, content=SimpleNamespace(parts=[SimpleNamespace(text=text)]))] if candidates else []
    r = SimpleNamespace(
        candidates=cand,
        prompt_feedback=SimpleNamespace(block_reason=block) if block else None,
        usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=30, thoughts_token_count=5, total_token_count=155) if usage else None,
        model_version="gemini-test-001",
    )
    r.text = text  # the SDK exposes .text as a property; the stub exposes the value
    return r


def api_error(cls, code: int):
    return cls(code, {"error": {"code": code, "message": "provider detail that must not leak", "status": "X"}})


def test_request_shape_timeout_units_and_single_attempt() -> None:
    client, models = client_with(response())
    result = client.generate(PROMPT, response_schema=SCHEMA, max_output_tokens=321)

    call = models.calls[0]
    assert call["model"] == "gemini-test"
    cfg = call["config"]
    assert cfg.system_instruction == "rules" and cfg.response_mime_type == "application/json" and cfg.response_json_schema == SCHEMA
    assert cfg.temperature == 0.0 and cfg.max_output_tokens == 321 and cfg.candidate_count == 1
    assert cfg.http_options.timeout == 7000  # milliseconds
    assert cfg.http_options.retry_options.attempts == 1  # the SDK's default would be 5 attempts
    [content] = call["contents"]
    assert content.role == "user" and [p.text for p in content.parts] == [PROMPT.evidence, PROMPT.question]
    assert PROMPT.evidence not in cfg.system_instruction and PROMPT.question not in cfg.system_instruction
    assert result.text == '{"status": "answered"}' and result.finish_reason == "STOP" and result.model == "gemini-test-001"
    assert (result.usage.prompt_tokens, result.usage.output_tokens, result.usage.thoughts_tokens, result.usage.total_tokens) == (120, 30, 5, 155)
    assert result.latency_ms >= 0 and client.identity.retries == 0 and client.identity.timeout_seconds == 7.0


@pytest.mark.parametrize(
    "outcome, expected, status, code",
    [
        (api_error(errors.ClientError, 429), LLMQuotaError, 503, "llm_quota_exceeded"),
        (api_error(errors.ClientError, 400), LLMProviderError, 502, "llm_provider_error"),
        (api_error(errors.ServerError, 503), LLMProviderError, 502, "llm_provider_error"),
        (httpx.ReadTimeout("read timed out"), LLMTimeoutError, 504, "llm_timeout"),
        (httpx.ConnectError("refused"), LLMProviderError, 502, "llm_provider_error"),
        (response(block=SimpleNamespace(name="PROHIBITED_CONTENT")), LLMBlockedError, 502, "llm_blocked"),
        (response(candidates=False), LLMBlockedError, 502, "llm_blocked"),
        (response(finish=types.FinishReason.SAFETY), LLMBlockedError, 502, "llm_blocked"),
        (response(finish=types.FinishReason.MAX_TOKENS), LLMTruncatedError, 502, "llm_truncated_output"),
        (response(text=""), LLMResponseError, 502, "llm_invalid_response"),
    ],
)
def test_every_outcome_maps_to_the_llm_error_hierarchy_without_leaking_detail(outcome, expected, status, code) -> None:
    client, _ = client_with(outcome)
    with pytest.raises(expected) as exc:
        client.generate(PROMPT, response_schema=SCHEMA, max_output_tokens=10)
    assert exc.value.status_code == status and exc.value.code == code
    assert "must not leak" not in exc.value.message and PROMPT.evidence not in exc.value.message


def test_from_env_requires_a_key_and_never_keeps_it(monkeypatch, caplog) -> None:
    monkeypatch.setenv(config.GEMINI_API_KEY_ENV, "")
    assert GeminiClient.from_env() is None
    monkeypatch.setenv(config.GEMINI_API_KEY_ENV, "secret-key-123")
    monkeypatch.setenv(config.GEMINI_MODEL_ENV, "gemini-custom")
    with caplog.at_level("INFO", logger="credence.llm"):
        client = GeminiClient.from_env()  # builds the SDK client; no request is made
    assert client is not None and client.identity.model == "gemini-custom" and client.identity.provider == "gemini"
    assert "secret-key-123" not in caplog.text and "secret-key-123" not in repr(client.identity)
    assert not any("secret-key-123" in str(v) for v in vars(client).values() if not isinstance(v, genai.Client))
