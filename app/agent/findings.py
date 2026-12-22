"""The model's final answer (`submit_findings`) and its deterministic validation (Phase 17).

The model ends the loop by calling `submit_findings` with structured findings,
each citing the evidence ids (T1, T2 …) of tool results it saw. Validation never
rewrites a finding; it keeps it or drops it with a reason:

  unknown_evidence             an id that is not a successful tool result of this run
  salary_outcome_mismatch      the finding states a salary outcome different from the one the
                               cited salary_credit_match result computed (this is how a
                               provisional or ambiguous result cannot be upgraded)
  salary_outcome_without_evidence  a salary outcome stated without citing salary_credit_match
  unsupported_value            an amount (digits with two decimals, e.g. 85,000.00) or an ISO date in
                               the claim that does not appear in any cited tool result
  overstated_certainty         "verified", "confirmed", "proven", "conclusive" … (nothing here is
                               verified: inputs are caller-submitted, identity is not checked);
                               negated forms ("not verified") are allowed
  decision_language            "approve", "reject", "eligible", "creditworthy" … (the system never decides)

Open questions (what the reviewer should still check) are dropped only for decision
language: asking the reviewer to "confirm" or "verify" something is their purpose.

Kept findings carry the deterministic outcome copied by the SERVER from the cited
result, so the reported outcome never comes from the model's text."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app import config

SUBMIT_TOOL = "submit_findings"
SALARY_TOOL = "salary_credit_match"
SALARY_OUTCOMES = ("matched", "matched_with_discrepancy", "provisional_match", "ambiguous", "not_found", "inconclusive", "not_checkable")
TOPICS = ("salary_credit", "cashflow", "transactions", "data_gap")

_NEGATED = re.compile(r"\b(?:not|never|cannot be|can ?not be|could not be|is not|are not|was not|were not)\s+(?:been\s+|yet\s+|independently\s+)*"
                      r"(?:verified|confirmed|proven)\b", re.IGNORECASE)
_CERTAINTY = re.compile(r"\b(?:verif(?:y|ies|ied|ication)|confirm(?:s|ed|ation)?|prov(?:e|es|ed|en)|guarantee[sd]?|conclusive(?:ly)?|definitely|certainly|undoubtedly)\b",
                        re.IGNORECASE)
_DECISION = re.compile(r"\b(?:approv(?:e|es|ed|al)|reject(?:s|ed|ion)?|declin(?:e|es|ed)|eligib(?:le|ility)|ineligible|creditworth(?:y|iness)|sanction(?:s|ed)?|"
                       r"recommend(?:s|ed)? (?:the )?loan)\b", re.IGNORECASE)


_AMOUNT = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{2,3})*(?:\.\d{2})(?![\d])|(?<![\d.,])\d+\.\d{2}(?![\d])")
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _leaves(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set().union(*(_leaves(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_leaves(v) for v in value)) if value else set()
    return {str(value)} if value is not None else set()


def unsupported_values(claim: str, cited_results: list[dict[str, Any]]) -> list[str]:
    """Amounts and ISO dates in the claim that no cited result contains (amounts compared without separators)."""
    leaves = set().union(*(_leaves(r) for r in cited_results)) if cited_results else set()
    missing = [a for a in _AMOUNT.findall(claim) if a.replace(",", "") not in leaves]
    text = " ".join(leaves)
    missing += [d for d in _ISO_DATE.findall(claim) if d not in text]
    return missing


class FindingIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str = Field(min_length=1, max_length=400)
    topic: Literal["salary_credit", "cashflow", "transactions", "data_gap"]
    evidence: list[str] = Field(min_length=1, max_length=5)
    salary_outcome: Literal["matched", "matched_with_discrepancy", "provisional_match", "ambiguous", "not_found", "inconclusive", "not_checkable", "not_applicable"]


class SubmitArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: list[FindingIn] = Field(max_length=config.AGENT_MAX_FINDINGS)
    open_questions: list[str] = Field(default_factory=list, max_length=5)


SUBMIT_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array", "maxItems": config.AGENT_MAX_FINDINGS,
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string", "maxLength": 400, "description": "One factual sentence, using only values from the cited tool results."},
                    "topic": {"type": "string", "enum": list(TOPICS)},
                    "evidence": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "string"},
                                 "description": "evidence_id values (T1, T2 …) of the tool results that support the claim."},
                    "salary_outcome": {"type": "string", "enum": list(SALARY_OUTCOMES) + ["not_applicable"],
                                       "description": "Exactly the outcome of the cited salary_credit_match result; not_applicable when none is cited."},
                },
                "required": ["claim", "topic", "evidence", "salary_outcome"],
            },
        },
        "open_questions": {"type": "array", "maxItems": 5, "items": {"type": "string", "maxLength": 200},
                           "description": "What a human reviewer still needs to check."},
    },
    "required": ["findings"],
}
SUBMIT_DESCRIPTION = ("Finish: submit your findings for the human reviewer. Call it alone, once, after the data tools. Every finding must cite "
                      "evidence ids from tool results; a finding about the salary credit must state the salary_credit_match outcome exactly.")


@dataclass
class EvidenceRef:
    tool: str
    salary_outcome: str | None
    result: dict[str, Any] = field(default_factory=dict)


@dataclass
class Finding:
    id: str
    claim: str
    topic: str
    evidence: list[str]
    salary_outcome: str | None
    """Copied by the server from the cited salary_credit_match result; None when none is cited."""


@dataclass
class DroppedFinding:
    claim: str
    evidence: list[str]
    reason: str


@dataclass
class Validated:
    findings: list[Finding] = field(default_factory=list)
    dropped: list[DroppedFinding] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    open_questions_dropped: int = 0


def language_problem(text: str) -> str | None:
    if _DECISION.search(text):
        return "decision_language"
    if _CERTAINTY.search(_NEGATED.sub(" ", text)):
        return "overstated_certainty"
    return None


def validate(args: SubmitArgs, evidence: dict[str, EvidenceRef]) -> Validated:
    out = Validated()
    for f in args.findings:
        def drop(reason: str) -> None:
            out.dropped.append(DroppedFinding(f.claim, list(f.evidence), reason))

        if any(e not in evidence for e in f.evidence):
            drop("unknown_evidence")
            continue
        salary = [evidence[e].salary_outcome for e in f.evidence if evidence[e].tool == SALARY_TOOL]
        if salary:
            if f.salary_outcome != salary[-1]:
                drop("salary_outcome_mismatch")
                continue
        elif f.salary_outcome != "not_applicable":
            drop("salary_outcome_without_evidence")
            continue
        if unsupported_values(f.claim, [evidence[e].result for e in f.evidence]):
            drop("unsupported_value")
            continue
        if (problem := language_problem(f.claim)) is not None:
            drop(problem)
            continue
        out.findings.append(Finding(f"F{len(out.findings) + 1}", f.claim, f.topic, list(f.evidence), salary[-1] if salary else None))
    for q in args.open_questions:
        # A question for the reviewer may ask them to confirm or verify something; only decision language is refused.
        if language_problem(q) != "decision_language":
            out.open_questions.append(q)
        else:
            out.open_questions_dropped += 1
    return out
