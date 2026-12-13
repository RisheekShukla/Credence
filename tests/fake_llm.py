"""Scripted stand-in for an LLMClient: no network, deterministic, inspectable.

`FakeLLM(responses)` answers calls in order. Each scripted item may be
* a dict  -> serialized to JSON and returned as the model text,
* a str   -> returned verbatim (to test malformed output),
* an Exception instance -> raised (to test the error mapping end to end),
* a callable(prompt: PromptParts) -> any of the above, computed at call time
  (used to mutate the database "during generation").
Every call is recorded in `calls` so tests can assert on the exact prompt
parts the handler sent."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from app.llm import LLMIdentity, LLMResult, LLMUsage, PromptParts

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
