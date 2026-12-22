"""Scripted stand-in for an LLMClient: no network, deterministic, inspectable.

`FakeLLM(responses)` answers calls in order. Each scripted item may be
* a dict  -> serialized to JSON and returned as the model text,
* a str   -> returned verbatim (to test malformed output),
* an Exception instance -> raised (to test the error mapping end to end),
* a callable(prompt: PromptParts) -> any of the above, computed at call time
  (used to mutate the database "during generation").
Every call is recorded in `calls` so tests can assert on the exact prompt
parts the handler sent.

Tool calling (Phase 17): `generate_with_tools` answers from a SEPARATE script,
`tool_steps`, so a test can queue slip-extraction answers and agent turns
independently. Each item may be
* a dict {"calls": [{"name": ..., "args": {...}, "id"?: ...}], "text"?: str} -> one model turn,
* an Exception instance -> raised,
* a callable(system, messages, tools) -> any of the above, computed at call time
  (used to read the tool results the loop sent back).
Every turn is recorded in `tool_calls_log`."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from app.llm import LLMIdentity, LLMResult, LLMUsage, Message, PromptParts, ToolCall, ToolDeclaration, ToolStep

Scripted = dict[str, Any] | str | Exception | Callable[[PromptParts], Any]


def answer(status: str = "answered", text: str | None = "Salaried applicants must be at least 23 [E1].",
           citations: list[dict[str, Any]] | None = None, missing: str | None = None) -> dict[str, Any]:
    if citations is None:
        citations = [{"evidence_id": "E1", "quote": None}] if status != "insufficient_evidence" else []
    return {"status": status, "answer": text, "citations": citations, "missing_information": missing}


class FakeLLM:
    def __init__(self, responses: list[Scripted] | None = None, model: str = "fake-model-1") -> None:
        self.identity = LLMIdentity(provider="fake", model=model, timeout_seconds=1.0, retries=0)
        self.responses: list[Scripted] = list(responses or [])
        self.calls: list[dict[str, Any]] = []
        self.tool_steps: list[Any] = []
        self.tool_calls_log: list[dict[str, Any]] = []

    def generate(self, prompt: PromptParts, *, response_schema: dict[str, Any], max_output_tokens: int) -> LLMResult:
        self.calls.append({"prompt": prompt, "schema": response_schema, "max_output_tokens": max_output_tokens})
        if not self.responses:
            raise AssertionError("FakeLLM was called without a scripted response")
        scripted = self.responses.pop(0)
        if callable(scripted) and not isinstance(scripted, Exception):
            scripted = scripted(prompt)
        if isinstance(scripted, Exception):
            raise scripted
        text = json.dumps(scripted) if isinstance(scripted, dict) else str(scripted)
        return LLMResult(text=text, usage=LLMUsage(prompt_tokens=100 + len(prompt.evidence) // 4, output_tokens=len(text) // 4, thoughts_tokens=0,
                                                   total_tokens=100 + len(prompt.evidence) // 4 + len(text) // 4),
                         finish_reason="STOP", model=self.identity.model, latency_ms=1.5)

    def generate_with_tools(self, system: str, messages: list[Message], tools: list[ToolDeclaration], *, max_output_tokens: int) -> ToolStep:
        self.tool_calls_log.append({"system": system, "messages": list(messages), "tools": list(tools), "max_output_tokens": max_output_tokens})
        if not self.tool_steps:
            raise AssertionError("FakeLLM.generate_with_tools was called without a scripted step")
        scripted = self.tool_steps.pop(0)
        if callable(scripted) and not isinstance(scripted, Exception):
            scripted = scripted(system, messages, tools)
        if isinstance(scripted, Exception):
            raise scripted
        n = len(self.tool_calls_log)
        calls = tuple(ToolCall(id=c.get("id", f"call-{n}-{i}"), name=c["name"], args=c.get("args", {})) for i, c in enumerate(scripted.get("calls", [])))
        text = scripted.get("text")
        return ToolStep(text=text, calls=calls, provider_content=None,
                        usage=LLMUsage(prompt_tokens=200 * n, output_tokens=20 + 10 * len(calls), thoughts_tokens=0, total_tokens=200 * n + 20 + 10 * len(calls)),
                        finish_reason="STOP", model=self.identity.model, latency_ms=2.0)
