"""The model's final answer (`submit_findings`) and its deterministic validation (Phase 17).

The model ends the loop by calling `submit_findings` with structured findings,
each citing the evidence ids (T1, T2 …) of tool results it saw. A finding is one of
two kinds:

  fact        restates values from tool results. It may cite any result (also the
              salary_credit_match result: its slip and transaction fields are facts), carries
              no salary outcome (`salary_outcome: not_applicable`) and must not use outcome
              language ("matched", "provisional", "the salary was credited" …).
  conclusion  states the deterministic salary_credit_match outcome. It must cite that
              result and repeat its outcome exactly (this is how a provisional or
              ambiguous result cannot be upgraded).
  requirement states what the lending policy says (agent + RAG). It cites ONLY policy
              passages (P1, P2 … from policy_lookup), carries topic "policy", no salary
              outcome and no field values, and a `quote` copied from one cited passage.

POLICY AND APPLICANT STAY APART. Facts and conclusions describe the applicant's documents and
never cite a policy passage or carry a quote; requirements describe the policy and never cite
an applicant tool. No finding of any kind compares the applicant with the policy ("meets",
"satisfies", "qualifies", "complies", "sufficient"): that judgement is the reviewer's.

A REQUIREMENT IS CHECKED, NOT UNDERSTOOD. The server checks that the quote occurs (normalized:
whitespace, case) in a cited passage, that every number in the claim occurs in the quote or in
the cited passages' headings, and that decision, certainty or comparison words in the claim are
words of the quote itself (policy text may say "eligible" or "verified"; the model may not add
them). A kept requirement says `quote_check: "found_in_source"` and `interpretation:
"not_verified"`: a quote that exists does not prove the claim reads it correctly (a negation or
condition can be lost, the passage may not apply, another section may change it). The reviewer
compares claim and quote; the response shows both.

Every amount (digits with two decimals, e.g. 85,000.00) and ISO date in a claim must be
the value of a field the finding names in `values` ({evidence: "T1", field:
"slip.net_salary"}), resolved by the server in that cited result: a number that merely
occurs somewhere in the evidence is not enough. The check runs in that direction only: a
named field whose number the claim describes in words ("equals the gross salary") is fine,
since an extra field cannot make a wrong number pass. What is not checked: whether the words
around a number describe that field correctly (the named fields and their resolved values are
returned with the finding, so a reviewer can see them).

Validation never rewrites a finding; it keeps it or drops it with a reason:

  unknown_evidence             an id that is not a successful tool result of this run, or a value
                               naming an evidence id the finding does not cite
  salary_outcome_mismatch      a conclusion states an outcome different from the cited result's
  salary_outcome_without_evidence  a conclusion that does not cite salary_credit_match
  outcome_in_fact              a fact with a salary outcome, or using outcome language
  unknown_field                a named field that does not exist (or is not a single value) in its result
  unsupported_value            an amount or ISO date in the claim that is not the value of a named field
  overstated_certainty         "verified", "confirmed", "proven", "conclusive" … (nothing here is
                               verified: inputs are caller-submitted, identity is not checked);
                               negated forms ("not verified") are allowed
  decision_language            "approve", "reject", "eligible", "creditworthy" … (the system never decides)
  policy_comparison            "meets", "satisfies", "qualifies", "complies", "sufficient" … (any kind)
  policy_in_applicant_finding  a fact or conclusion citing a policy passage, carrying a quote or topic "policy"
  mixed_evidence               a requirement citing non-policy evidence, naming values, carrying a salary
                               outcome, or with a topic other than "policy"
  quote_missing                a requirement without a quote of at least AGENT_POLICY_QUOTE_MIN_CHARS characters
  quote_not_in_source          the quote does not occur in any cited passage
  unsupported_policy_value     a number in a requirement's claim that is neither in the quote nor in the
                               cited passages' headings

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
from app.answer_eval import numbers_in, normalize_text

SUBMIT_TOOL = "submit_findings"
SALARY_TOOL = "salary_credit_match"
POLICY_TOOL = "policy_lookup"
SALARY_OUTCOMES = ("matched", "matched_with_discrepancy", "provisional_match", "ambiguous", "not_found", "inconclusive", "not_checkable")
TOPICS = ("salary_credit", "cashflow", "transactions", "data_gap", "policy")
KINDS = ("fact", "conclusion", "requirement")
MAX_VALUES = 6
ENUM_FIELDS = {"topic": TOPICS, "kind": KINDS, "salary_outcome": SALARY_OUTCOMES + ("not_applicable",)}
"""Fields whose allowed values a rejection message lists explicitly."""

_NEGATED = re.compile(r"\b(?:not|never|cannot be|can ?not be|could not be|is not|are not|was not|were not)\s+(?:been\s+|yet\s+|independently\s+)*"
                      r"(?:verified|confirmed|proven)\b", re.IGNORECASE)
_CERTAINTY = re.compile(r"\b(?:verif(?:y|ies|ied|ication)|confirm(?:s|ed|ation)?|prov(?:e|es|ed|en)|guarantee[sd]?|conclusive(?:ly)?|definitely|certainly|undoubtedly)\b",
                        re.IGNORECASE)
_COMPARISON = re.compile(r"\b(?:meets?|meeting|satisf(?:y|ies|ied|ying)|qualif(?:y|ies|ied|ying)|compl(?:y|ies|ied|ying|iant|iance)|non-compliant|"
                         r"(?:in)?sufficient(?:ly)?|in line with (?:the )?policy|within (?:the )?policy)\b", re.IGNORECASE)
_DECISION = re.compile(r"\b(?:approv(?:e|es|ed|al)|reject(?:s|ed|ion)?|declin(?:e|es|ed)|eligib(?:le|ility)|ineligible|creditworth(?:y|iness)|sanction(?:s|ed)?|"
                       r"recommend(?:s|ed)? (?:the )?loan)\b", re.IGNORECASE)


_AMOUNT = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{2,3})*(?:\.\d{2})(?![\d])|(?<![\d.,])\d+\.\d{2}(?![\d])")
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


_OUTCOME_LANGUAGE = re.compile(
    r"\b(?:match(?:ed|es|ing)?|provisional(?:ly)?|ambiguous|inconclusive|outcome)\b|\bnot[ _](?:found|checkable)\b"
    r"|\bsalary\b[^.]{0,40}?\b(?:credited|received|paid|deposited|arrived|reached)\b", re.IGNORECASE)
_MISSING = object()


def resolve_field(result: dict[str, Any], path: str) -> Any:
    """`slip.net_salary`, `months.0.credits_total`: dict keys and list indexes. A single value (not a dict or list), else _MISSING."""
    node: Any = result
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return _MISSING
    return _MISSING if isinstance(node, (dict, list)) else node


def _tokens(text: str) -> set[str]:
    """Amounts (separators removed) and ISO dates in a claim or a field value."""
    return {a.replace(",", "") for a in _AMOUNT.findall(text)} | set(_ISO_DATE.findall(text))


def value_problem(claim: str, values: list[tuple[str, str]], results: dict[str, dict[str, Any]]) -> tuple[str | None, list[Any]]:
    """Check the claim's amounts and dates against the named fields. Returns (drop reason or None, resolved values)."""
    resolved = []
    for eid, path in values:
        v = resolve_field(results[eid], path)
        if v is _MISSING:
            return "unknown_field", []
        resolved.append(v)
    field_tokens = set().union(*(_tokens(str(v)) for v in resolved if v is not None))
    if not _tokens(claim) <= field_tokens:
        return "unsupported_value", resolved
    return None, resolved


class ValueRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence: str
    field: str = Field(min_length=1, max_length=100)


class FindingIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["fact", "conclusion", "requirement"]
    claim: str = Field(min_length=1, max_length=400)
    topic: Literal["salary_credit", "cashflow", "transactions", "data_gap", "policy"]
    evidence: list[str] = Field(min_length=1, max_length=5)
    salary_outcome: Literal["matched", "matched_with_discrepancy", "provisional_match", "ambiguous", "not_found", "inconclusive", "not_checkable", "not_applicable"]
    values: list[ValueRef] = Field(default_factory=list, max_length=MAX_VALUES)
    quote: str | None = Field(None, max_length=config.AGENT_POLICY_QUOTE_MAX_CHARS)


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
                    "kind": {"type": "string", "enum": list(KINDS),
                             "description": "fact: restates values from tool results, no outcome. conclusion: states the salary_credit_match outcome. "
                                            "requirement: states what a policy passage (P id) requires, with a verbatim quote."},
                    "claim": {"type": "string", "maxLength": 400, "description": "One sentence, using only values from the cited tool results."},
                    "topic": {"type": "string", "enum": list(TOPICS), "description": "One of: " + ", ".join(TOPICS) + "."},
                    "evidence": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "string"},
                                 "description": "evidence_id values (T1, T2 …) of the tool results that support the claim."},
                    "salary_outcome": {"type": "string", "enum": list(SALARY_OUTCOMES) + ["not_applicable"],
                                       "description": "conclusion: exactly the outcome of the cited salary_credit_match result. fact: not_applicable."},
                    "values": {"type": "array", "maxItems": MAX_VALUES,
                               "description": "For every amount and date in the claim: the tool-result field it comes from.",
                               "items": {"type": "object",
                                         "properties": {"evidence": {"type": "string", "description": "evidence_id of a cited result"},
                                                        "field": {"type": "string", "description": "dotted path in that result, e.g. slip.net_salary or months.0.credits_total"}},
                                         "required": ["evidence", "field"]}},
                    "quote": {"type": "string", "maxLength": config.AGENT_POLICY_QUOTE_MAX_CHARS,
                              "description": "requirement only: words copied exactly from one cited policy passage."},
                },
                "required": ["kind", "claim", "topic", "evidence", "salary_outcome"],
            },
        },
        "open_questions": {"type": "array", "maxItems": 5, "items": {"type": "string", "maxLength": 200},
                           "description": "What a human reviewer still needs to check."},
    },
    "required": ["findings"],
}
SUBMIT_DESCRIPTION = ("Finish: submit your findings for the human reviewer. Call it alone, once, after the data tools. Every finding cites "
                      "evidence ids from tool results. A fact restates values (salary_outcome not_applicable); a conclusion states the "
                      "salary_credit_match outcome exactly. Name the field of every amount and date in values. A requirement states what "
                      "a policy passage says, cites only P ids and quotes the passage exactly. Never compare the applicant with the policy.")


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
    """Conclusions: copied by the server from the cited salary_credit_match result. Facts: None."""
    kind: str = "fact"
    values: list[dict[str, Any]] = field(default_factory=list)
    """{evidence, field, value}: the value resolved by the server, not taken from the model."""
    quote: str | None = None
    """Requirements: the model's quote, as submitted (found in `source`)."""
    quote_check: str | None = None
    """Requirements: "found_in_source" (always, for a kept one). Others: None."""
    interpretation: str | None = None
    """Requirements: "not_verified": the quote exists; whether the claim reads it correctly is the reviewer's check."""
    source: dict[str, Any] | None = None
    """Requirements: the cited passage that contains the quote: evidence id, document, section, pages, chunk."""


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


def _words_not_in(pattern: re.Pattern[str], claim: str, quote: str) -> bool:
    """True when the claim uses a word of `pattern` that the quote does not contain (policy words are allowed, added ones are not)."""
    q = normalize_text(quote)
    return any(m.group(0).casefold() not in q for m in pattern.finditer(claim))


def requirement_problem(f: "FindingIn", evidence: dict[str, EvidenceRef]) -> tuple[str | None, dict[str, Any] | None]:
    """(drop reason or None, the cited passage containing the quote)."""
    if any(evidence[e].tool != POLICY_TOOL for e in f.evidence) or f.values or f.salary_outcome != "not_applicable" or f.topic != "policy":
        return "mixed_evidence", None
    quote = (f.quote or "").strip()
    if len(quote) < config.AGENT_POLICY_QUOTE_MIN_CHARS:
        return "quote_missing", None
    cited = [(e, evidence[e].result) for e in f.evidence]
    source = next(((e, r) for e, r in cited if normalize_text(quote) in normalize_text(r.get("text", ""))), None)
    if source is None:
        return "quote_not_in_source", None
    allowed = numbers_in(quote).union(*(numbers_in(" ".join(r.get("headings") or [])) for _, r in cited))
    if not numbers_in(f.claim) <= allowed:
        return "unsupported_policy_value", None
    if _words_not_in(_DECISION, f.claim, quote):
        return "decision_language", None
    if _words_not_in(_CERTAINTY, _NEGATED.sub(" ", f.claim), quote):
        return "overstated_certainty", None
    if _words_not_in(_COMPARISON, f.claim, quote):
        return "policy_comparison", None
    eid, r = source
    return None, {"evidence": eid, "document": r.get("document"), "section": r.get("section"), "pages": r.get("pages"),
                  "chunk_id": r.get("chunk_id"), "chunk_index": r.get("chunk_index")}


def validate(args: SubmitArgs, evidence: dict[str, EvidenceRef]) -> Validated:
    out = Validated()
    for f in args.findings:
        def drop(reason: str) -> None:
            out.dropped.append(DroppedFinding(f.claim, list(f.evidence), reason))

        if any(e not in evidence for e in f.evidence) or any(v.evidence not in f.evidence for v in f.values):
            drop("unknown_evidence")
            continue
        if f.kind == "requirement":
            problem, source = requirement_problem(f, evidence)
            if problem is not None:
                drop(problem)
                continue
            out.findings.append(Finding(f"F{len(out.findings) + 1}", f.claim, f.topic, list(f.evidence), None, f.kind, [],
                                        f.quote.strip(), "found_in_source", "not_verified", source))
            continue
        if any(evidence[e].tool == POLICY_TOOL for e in f.evidence) or f.quote is not None or f.topic == "policy":
            drop("policy_in_applicant_finding")
            continue
        salary = [evidence[e].salary_outcome for e in f.evidence if evidence[e].tool == SALARY_TOOL]
        if f.kind == "conclusion":
            if not salary:
                drop("salary_outcome_without_evidence")
                continue
            if f.salary_outcome != salary[-1]:
                drop("salary_outcome_mismatch")
                continue
        elif f.salary_outcome != "not_applicable" or _OUTCOME_LANGUAGE.search(f.claim):
            drop("outcome_in_fact")
            continue
        problem, resolved = value_problem(f.claim, [(v.evidence, v.field) for v in f.values], {e: evidence[e].result for e in f.evidence})
        if problem is not None:
            drop(problem)
            continue
        if (problem := language_problem(f.claim)) is not None:
            drop(problem)
            continue
        if _COMPARISON.search(f.claim):
            drop("policy_comparison")
            continue
        out.findings.append(Finding(f"F{len(out.findings) + 1}", f.claim, f.topic, list(f.evidence),
                                    salary[-1] if f.kind == "conclusion" else None, f.kind,
                                    [{"evidence": v.evidence, "field": v.field, "value": r} for v, r in zip(f.values, resolved)]))
    for q in args.open_questions:
        # A question for the reviewer may ask them to confirm or verify something; only decision language is refused.
        if language_problem(q) != "decision_language":
            out.open_questions.append(q)
        else:
            out.open_questions_dropped += 1
    return out


def describe_errors(errors: list[dict[str, Any]], limit: int = 5) -> str:
    """Pydantic errors as a message for the model: the location, the problem, and for enum fields the allowed values (never the input)."""
    parts = []
    for e in errors[:limit]:
        loc = ".".join(map(str, e["loc"]))
        allowed = ENUM_FIELDS.get(str(e["loc"][-1])) if e["loc"] else None
        parts.append(f"{loc}: invalid value; allowed values: {' | '.join(allowed)}" if allowed and e["type"] == "literal_error" else f"{loc}: {e['msg']}")
    more = f" (+{len(errors) - limit} more)" if len(errors) > limit else ""
    return "; ".join(parts) + more
