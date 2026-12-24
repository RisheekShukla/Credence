"""The Gemini adapter's tool-calling turn against a stubbed SDK client (no network):
what it declares and disables, how it builds the conversation (verbatim replay of
the model's own turn, function responses with call ids) and how it maps outcomes."""

from types import SimpleNamespace

import pytest

from app.llm import LLMBlockedError, LLMResponseError, LLMTruncatedError, ModelMessage, ToolCall, ToolDeclaration, ToolResponse, ToolResultMessage, UserMessage

genai = pytest.importorskip("google.genai")
from google.genai import types  # noqa: E402

from app.llm_gemini import GeminiClient  # noqa: E402

TOOLS = [ToolDeclaration("bank_summary", "monthly totals", {"type": "object", "properties": {"month": {"type": "string"}}})]


class StubModels:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self.outcome


def turn(parts, finish=types.FinishReason.STOP):
    content = types.Content(role="model", parts=parts)
    return SimpleNamespace(candidates=[SimpleNamespace(finish_reason=finish, content=content)], prompt_feedback=None,
                           usage_metadata=SimpleNamespace(prompt_token_count=300, candidates_token_count=12, thoughts_token_count=4, total_token_count=316),
                           model_version="gemini-test-001")


def client_with(outcome):
    models = StubModels(outcome)
    return GeminiClient(SimpleNamespace(models=models), "gemini-test", timeout_seconds=7.0), models


def test_declares_tools_disables_automatic_calling_and_parses_calls() -> None:
    call_part = types.Part(function_call=types.FunctionCall(id="c1", name="bank_summary", args={"month": "2026-03"}))
    thought = types.Part(text="thinking...", thought=True)
    client, models = client_with(turn([thought, call_part]))
    step = client.generate_with_tools("rules", [UserMessage("q")], TOOLS, max_output_tokens=2048)
    cfg = models.calls[0]["config"]
    assert cfg.automatic_function_calling.disable is True
    assert cfg.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.AUTO
    fd = cfg.tools[0].function_declarations[0]
    assert (fd.name, fd.parameters_json_schema) == ("bank_summary", TOOLS[0].parameters)
    assert cfg.system_instruction == "rules" and cfg.temperature == 0.0 and cfg.max_output_tokens == 2048 and cfg.http_options.timeout == 7000
    assert cfg.response_mime_type is None, "no JSON mode with tools: the final answer is itself a function call"
    assert step.calls == (ToolCall("c1", "bank_summary", {"month": "2026-03"}),) and step.text is None, "thought text is not answer text"
    assert step.usage.prompt_tokens == 300 and step.model == "gemini-test-001"


def test_conversation_replays_the_model_turn_verbatim_and_sends_results_with_ids() -> None:
    previous = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(id="c1", name="bank_summary", args={}), thought_signature=b"sig")])
    client, models = client_with(turn([types.Part(text="done")]))
    messages = [UserMessage("q"), ModelMessage(None, (ToolCall("c1", "bank_summary", {}),), previous),
                ToolResultMessage((ToolResponse("c1", "bank_summary", {"evidence_id": "T1", "months": []}),))]
    step = client.generate_with_tools("rules", messages, TOOLS, max_output_tokens=100)
    sent = models.calls[0]["contents"]
    assert sent[1] is previous, "the provider's own turn (with its thought signature) is sent back unchanged"
    fr = sent[2].parts[0].function_response
    assert (sent[2].role, fr.id, fr.name, fr.response) == ("user", "c1", "bank_summary", {"evidence_id": "T1", "months": []})
    assert step.text == "done" and step.calls == ()


def test_model_turn_without_provider_content_is_rebuilt() -> None:
    client, models = client_with(turn([types.Part(text="ok")]))
    client.generate_with_tools("rules", [UserMessage("q"), ModelMessage("let me look", (ToolCall("c9", "bank_summary", {"month": "2026-03"}),))], TOOLS, max_output_tokens=100)
    rebuilt = models.calls[0]["contents"][1]
    assert rebuilt.role == "model" and rebuilt.parts[0].text == "let me look" and rebuilt.parts[1].function_call.id == "c9"


@pytest.mark.parametrize("parts, finish, error", [
    ([], types.FinishReason.STOP, LLMResponseError),
    ([types.Part(text="x")], types.FinishReason.MAX_TOKENS, LLMTruncatedError),
    ([types.Part(text="x")], types.FinishReason.MALFORMED_FUNCTION_CALL, LLMResponseError),
    ([types.Part(text="x")], types.FinishReason.SAFETY, LLMBlockedError),
])
def test_unusable_turns_are_mapped(parts, finish, error) -> None:
    client, _ = client_with(turn(parts, finish))
    with pytest.raises(error):
        client.generate_with_tools("rules", [UserMessage("q")], TOOLS, max_output_tokens=100)


def test_submit_findings_enums_reach_gemini_unchanged() -> None:
    """Live failure 2 (topic "salary_credit_match"): the allowed values are in the declaration Gemini receives."""
    from app.agent import findings as fnd

    client, models = client_with(turn([types.Part(function_call=types.FunctionCall(id="c1", name="submit_findings", args={"findings": []}))]))
    client.generate_with_tools("rules", [UserMessage("q")], [ToolDeclaration(fnd.SUBMIT_TOOL, fnd.SUBMIT_DESCRIPTION, fnd.SUBMIT_PARAMETERS)],
                               max_output_tokens=2048)
    fd = models.calls[0]["config"].tools[0].function_declarations[0]
    item = fd.parameters_json_schema["properties"]["findings"]["items"]
    assert item["properties"]["topic"]["enum"] == ["salary_credit", "cashflow", "transactions", "data_gap", "policy"]
    assert item["properties"]["kind"]["enum"] == ["fact", "conclusion", "requirement"]
    assert "kind" in item["required"] and "values" not in item["required"]
