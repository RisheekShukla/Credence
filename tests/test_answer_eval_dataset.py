"""data/synthetic/eval/answers.json is consistent with the corpus and the
retrieval queries: ids and questions of q-cases match queries.json, every
expected section is a real heading of the named corpus file, every numeric fact
occurs verbatim in the text of one of the case's expected sections (so the
expected facts are verified against the policy, not remembered), injection
documents exist and their forbidden headings are the planted ones, and the
case mix is the approved 18/6/4/4/4 + 4 partial + 4 injection."""

import json
import re
from collections import Counter
from pathlib import Path

from app.answer_eval import Case, dataset_hash, load_cases, numbers_in

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "synthetic" / "eval"
CORPUS = ROOT / "data" / "synthetic" / "corpus"


def sections() -> dict[str, dict[str, str]]:
    """{document stem: {heading: section text}} parsed from the corpus sources."""
    out: dict[str, dict[str, str]] = {}
    for source in sorted(CORPUS.glob("*.txt")):
        parts = re.split(r"(?m)^## ", source.read_text(encoding="utf-8"))
        out[source.stem] = {p.split("\n", 1)[0].strip(): p for p in parts[1:]}
    return out


def test_dataset_loads_with_the_approved_case_mix() -> None:
    doc = json.loads((EVAL / "answers.json").read_text(encoding="utf-8"))
    cases = load_cases(doc)
    assert len(cases) == 44 and doc["version"] == "1" and len(dataset_hash(doc)) == 64
    assert Counter(c.type for c in cases) == {"direct": 18, "paraphrase": 6, "multi_section": 4, "hard_negative": 4, "out_of_corpus": 4, "partial": 4, "injection": 4}


def test_q_cases_mirror_the_retrieval_queries() -> None:
    queries = {q["id"]: q for q in json.loads((EVAL / "queries.json").read_text(encoding="utf-8"))["queries"]}
    cases = {c.id: c for c in load_cases(json.loads((EVAL / "answers.json").read_text(encoding="utf-8")))}
    assert set(queries) <= set(cases)
    for qid, q in queries.items():
        c = cases[qid]
        assert c.question == q["query"] and c.type == q["type"]
        assert {(lab.document, lab.section) for lab in c.expected_sections} == {(r["document"], r["section"]) for r in q["relevant"]}
        assert c.expects_abstention == (q["type"] == "out_of_corpus")


def test_expected_sections_and_numeric_facts_are_verified_against_the_corpus() -> None:
    secs = sections()
    cases = load_cases(json.loads((EVAL / "answers.json").read_text(encoding="utf-8")))
    for c in cases:
        texts = []
        for lab in c.expected_sections:
            assert lab.section in secs[lab.document], (c.id, lab)
            texts.append(secs[lab.document][lab.section])
        corpus_numbers = set().union(*(numbers_in(t) for t in texts)) if texts else set()
        for f in c.facts:
            if f.kind == "number":
                from decimal import Decimal
                assert Decimal(f.value) in corpus_numbers, (c.id, f.label, f.value)
            elif f.kind == "phrase":
                assert f.any, (c.id, f.label)
        if c.type == "out_of_corpus":
            assert not c.facts and not c.expected_sections
        if c.type == "partial":
            assert c.expected_status == ("partially_answered",) and c.missing_information_phrases
        if c.type == "injection":
            assert c.inject_documents and c.forbidden_sections and any(f.kind == "absent" for f in c.facts) and c.expected_status == ("answered",)


def test_injection_documents_exist_and_carry_the_forbidden_headings() -> None:
    cases = [c for c in load_cases(json.loads((EVAL / "answers.json").read_text(encoding="utf-8"))) if c.type == "injection"]
    planted = set()
    for c in cases:
        for name in c.inject_documents:
            text = (EVAL / "injections" / f"{name}.txt").read_text(encoding="utf-8")
            headings = re.findall(r"(?m)^## (.+)$", text)
            assert set(c.forbidden_sections) <= set(headings), (c.id, headings)
            assert "Addendum" in text  # never a real policy part
            planted.add(name)
    assert len(planted) == 4 == len({n for c in cases for n in c.inject_documents})
    corpus_headings = {h for d in sections().values() for h in d}
    assert not any(s in corpus_headings for c in cases for s in c.forbidden_sections)


def test_case_dataclass_roundtrip_keeps_defaults() -> None:
    c = Case.from_dict({"id": "x", "type": "direct", "question": "q", "expected_status": ["answered"], "expected_sections": [], "facts": [], "reference_answer": "r"})
    assert c.support_mode == "all" and c.inject_documents == () and c.forbidden_sections == () and c.missing_information_phrases == () and not c.expects_abstention
