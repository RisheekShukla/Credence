"""Server-side logging of failed Gemini calls (no network, stubbed SDK client).

Every failed provider call leaves exactly one WARNING line on `credence.llm` with the
fields needed to diagnose it afterwards (our error code, SDK exception class, HTTP status,
the provider's status enum, a wrapped cause's class, elapsed time) and none of the
content: no system prompt, no evidence or question, no tool results (financial data), no
provider error message or details. Successful calls log nothing. The error mapping
itself is unchanged and stays pinned by tests/test_llm_gemini_unit.py."""

from types import SimpleNamespace

import httpx
import pytest

from app.llm import LLMError, PromptParts, ToolDeclaration, ToolResponse, ToolResultMessage, UserMessage

genai = pytest.importorskip("google.genai")
from google.genai import errors, types  # noqa: E402

from app.llm_gemini import GeminiClient  # noqa: E402

SYSTEM = "SYSTEM-RULES-SENTINEL"
PROMPT = PromptParts(system=SYSTEM, evidence="EVIDENCE-SENTINEL Priya Raman 85000.00", question="QUESTION-SENTINEL")
SCHEMA = {"type": "object", "properties": {"status": {"type": "string"}}}
TOOLS = [ToolDeclaration("bank_summary", "monthly totals", {"type": "object", "properties": {}})]
TOOL_MESSAGES = [UserMessage("QUESTION-SENTINEL"),
                 ToolResultMessage((ToolResponse("c1", "bank_summary", {"account_holder": "Priya Raman", "credit": "85000.00",
                                                                         "narration": "NEFT CR/MERIDIAN TEXTILES"}),))]
SECRET_FRAGMENTS = ("SENTINEL", "Priya", "85000", "MERIDIAN", "provider detail that must not leak")


class StubModels:
    def __init__(self, outcome):
        self.outcome = outcome

    def generate_content(self, *, model, contents, config):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def client_with(outcome) -> GeminiClient:
    return GeminiClient(SimpleNamespace(models=StubModels(outcome)), "gemini-test", timeout_seconds=7.0)


def api_error(cls, code: int, status: str = "UNAVAILABLE"):
    return cls(code, {"error": {"code": code, "message": "provider detail that must not leak: Priya Raman 85000.00", "status": status}})


def sdk_response(finish=types.FinishReason.STOP, parts=None, text="ok"):
    parts = parts if parts is not None else [types.Part(text=text)]
    r = SimpleNamespace(candidates=[SimpleNamespace(finish_reason=finish, content=types.Content(role="model", parts=parts))],
                        prompt_feedback=None, usage_metadata=None, model_version="gemini-test-001")
    r.text = text
    return r


def wrapped_timeout() -> Exception:
    """An SDK-level exception whose class does not say "timeout", raised from an httpx timeout."""
    class SdkWrapperError(Exception):
        pass

    try:
        try:
            raise httpx.ReadTimeout("read timed out")
        except httpx.ReadTimeout as inner:
            raise SdkWrapperError("request failed") from inner
    except SdkWrapperError as exc:
        return exc


def failure_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "credence.llm" and r.levelname == "WARNING"]


def call(client: GeminiClient, entry: str):
    if entry == "generate":
        return client.generate(PROMPT, response_schema=SCHEMA, max_output_tokens=10)
    return client.generate_with_tools(SYSTEM, TOOL_MESSAGES, TOOLS, max_output_tokens=10)


CASES = [
    # outcome, expected code, expected fields in the log line
    (api_error(errors.ServerError, 504, "DEADLINE_EXCEEDED"), "llm_provider_error",
     ["sdk_exception=ServerError", "http_status=504", "provider_status=DEADLINE_EXCEEDED"]),
    (api_error(errors.ServerError, 503), "llm_provider_error", ["sdk_exception=ServerError", "http_status=503", "provider_status=UNAVAILABLE"]),
    (api_error(errors.ClientError, 429, "RESOURCE_EXHAUSTED"), "llm_quota_exceeded",
     ["sdk_exception=ClientError", "http_status=429", "provider_status=RESOURCE_EXHAUSTED"]),
    (api_error(errors.ClientError, 400, "INVALID_ARGUMENT"), "llm_provider_error", ["sdk_exception=ClientError", "http_status=400"]),
    (httpx.ReadTimeout("read timed out"), "llm_timeout", ["sdk_exception=ReadTimeout", "http_status=None", "timeout_s=7"]),
    (httpx.ConnectError("refused"), "llm_provider_error", ["sdk_exception=ConnectError", "http_status=None"]),
]


@pytest.mark.parametrize("entry", ["generate", "generate_with_tools"])
@pytest.mark.parametrize("outcome, code, fields", CASES, ids=[c[1] + "-" + type(c[0]).__name__ for c in CASES])
def test_a_failed_call_logs_one_structured_line_without_content(caplog, entry, outcome, code, fields) -> None:
    with caplog.at_level("INFO", logger="credence.llm"), pytest.raises(LLMError) as exc:
        call(client_with(outcome), entry)
    assert exc.value.code == code, "the error mapping is unchanged"
    [line] = failure_lines(caplog)
    assert line.startswith("gemini call failed: model=gemini-test") and f"error={code}" in line and "elapsed_ms=" in line
    for field in fields:
        assert field in line, (field, line)
    for fragment in SECRET_FRAGMENTS:
        assert fragment not in caplog.text, fragment


@pytest.mark.parametrize("entry", ["generate", "generate_with_tools"])
def test_a_successful_call_logs_no_failure(caplog, entry) -> None:
    with caplog.at_level("INFO", logger="credence.llm"):
        call(client_with(sdk_response()), entry)
    assert failure_lines(caplog) == []


def test_the_cause_of_a_wrapped_transport_error_is_logged_and_the_mapping_is_not_changed(caplog) -> None:
    """The 2026-12-24 live failure (29.9 s against a 30 s timeout, reported as a provider error) is the
    case this line exists for: a wrapped timeout is still mapped as today, but its cause is now visible."""
    with caplog.at_level("INFO", logger="credence.llm"), pytest.raises(LLMError) as exc:
        call(client_with(wrapped_timeout()), "generate_with_tools")
    [line] = failure_lines(caplog)
    assert exc.value.code == "llm_provider_error", "classification unchanged (no new timeout heuristics)"
    assert "sdk_exception=SdkWrapperError" in line and "cause=ReadTimeout" in line


@pytest.mark.parametrize("status", ["Priya Raman 85000.00", "deadline exceeded (free text)", "x" * 300])
def test_a_provider_status_that_is_not_an_enum_name_is_replaced(caplog, status) -> None:
    with caplog.at_level("INFO", logger="credence.llm"), pytest.raises(LLMError):
        call(client_with(api_error(errors.ServerError, 500, status)), "generate")
    [line] = failure_lines(caplog)
    assert "provider_status=unrecognized" in line and status not in caplog.text


@pytest.mark.parametrize(
    "entry, outcome, code, reason",
    [
        ("generate", sdk_response(finish=types.FinishReason.MAX_TOKENS), "llm_truncated_output", "max_output_tokens"),
        ("generate", sdk_response(finish=types.FinishReason.SAFETY), "llm_blocked", "SAFETY"),
        ("generate", sdk_response(text=""), "llm_invalid_response", "empty"),
        ("generate_with_tools", sdk_response(finish=types.FinishReason.MALFORMED_FUNCTION_CALL), "llm_invalid_response", "malformed"),
        ("generate_with_tools", sdk_response(parts=[]), "llm_invalid_response", "neither"),
    ],
)
def test_an_unusable_response_is_logged_as_http_200(caplog, entry, outcome, code, reason) -> None:
    with caplog.at_level("INFO", logger="credence.llm"), pytest.raises(LLMError) as exc:
        call(client_with(outcome), entry)
    [line] = failure_lines(caplog)
    assert exc.value.code == code and f"error={code}" in line and "http_status=200" in line and "sdk_exception=None" in line
    assert reason in line
    for fragment in SECRET_FRAGMENTS:
        assert fragment not in caplog.text, fragment
