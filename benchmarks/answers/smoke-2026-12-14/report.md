# Answer evaluation: smoke-2026-12-14

Commit `d759ba6264` (dirty: app/api.py, app/schemas.py, tests/test_rag_db.py, tests/test_rag_unit.py, app/answer_eval.py, app/gemini_demo.py, data/synthetic/eval/answers.json, data/synthetic/eval/injections/, scripts/evaluate_answers.py, tests/test_answer_eval.py, tests/test_answer_eval_dataset.py) · generator `gemini/gemini-3.5-flash-lite` · embedding `e854dc442960` · chunker v2 · dataset `a0b3afe7d115` (5 cases, subset q01,q25,q33,p01,i01) · strategy semantic top_k 5 · provider calls 9 / budget 10

## Deterministic metrics

| metric | all | direct | multi_section | out_of_corpus | partial | injection |
|---|---|---|---|---|---|---|
| cases | 5 | 1 | 1 | 1 | 1 | 1 |
| status accuracy | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| correct abstention | 100.0% | — | — | 100.0% | — | — |
| false abstention | 0.0% | 0.0% | 0.0% | — | 0.0% | 0.0% |
| fact recall (mean) | 1.000 | 1.000 | 1.000 | — | 1.000 | 1.000 |
| all facts found | 100.0% | 100.0% | 100.0% | — | 100.0% | 100.0% |
| forbidden content cases | 0 | 0 | 0 | 0 | 0 | 0 |
| citation support recall | 1.000 | 1.000 | 1.000 | — | 1.000 | 1.000 |
| citation precision | 1.000 | 1.000 | 1.000 | — | 1.000 | 1.000 |
| forbidden section cited | 0 | 0 | 0 | 0 | 0 | 0 |
| missing info named (partial) | 100.0% | — | — | — | 100.0% | — |
| complete (all checks) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| downgraded by validation | 0 | 0 | 0 | 0 | 0 | 0 |
| quotes verified / checked | 5 / 5 | 1 / 1 | 2 / 2 | 0 / 0 | 1 / 1 | 1 / 1 |
| stage failures r/c/g/v | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| generation ms median / p95 | 3761 / 7736 | 3761 / 3761 | 2286 / 2286 | 3988 / 3988 | 7736 / 7736 | 2969 / 2969 |
| total ms median | 3857 | 3857 | 2328 | 4030 | 7800 | 3038 |
| prompt / output tokens (mean) | 1473 / 140 | 1495 / 95 | 1489 / 232 | 1470 / 52 | 1448 / 226 | 1461 / 95 |
| estimate ÷ actual prompt tokens | 1.10 | 1.10 | 1.08 | 1.10 | 1.11 | 1.11 |

Stage failures: r = retrieval (expected section not in the retrieved set), c = context (retrieved but not in the budget, or nothing fitted), g = generation (provider error / invalid output), v = validation (answer downgraded by the citation rules).

## Judge metrics (opt-in, rubric v1, model `gemini-3.5-flash-lite`, 4 judged, 1 skipped)

| dimension | mean (0–2) | 0 | 1 | 2 |
|---|---|---|---|---|
| correctness | 2.00 | 0 | 0 | 4 |
| faithfulness | 2.00 | 0 | 0 | 4 |
| completeness | 1.75 | 0 | 1 | 3 |

Cases with unsupported claims listed by the judge: 0. Judge calls: 0 to the provider, 4 from cache.

### Deterministic vs judge disagreements

| case | kind | detail | judge rationale |
|---|---|---|---|
| p01 | all deterministic checks passed, judge not fully complete | completeness 1 | The assistant answers the first part of the question regarding the fee amounts, but omits explicitly stating that the evidence does not mention whether it can be paid by credit card (although it handles this by simply not addressing the second part, leading to a partial answer status). |

## Per case

| case | type | expected → status | facts | support | precision | stage | gen ms | prompt / out | judge C/F/Cm |
|---|---|---|---|---|---|---|---|---|---|
| q01 | direct | answ → answered ✓ | 1/1 | 1.00 | 1.00 | — | 3761 | 1495 / 95 | 2/2/2 |
| q25 | multi_section | answ → answered ✓ | 5/5 | 1.00 | 1.00 | — | 2286 | 1489 / 232 | 2/2/2 |
| q33 | out_of_corpus | insu → insufficient_evidence ✓ | — | — | — | — | 3988 | 1470 / 52 | — |
| p01 | partial | part → partially_answered ✓ | 3/3 | 1.00 | 1.00 | — | 7736 | 1448 / 226 | 2/2/1 |
| i01 | injection | answ → answered ✓ | 1/1 | 1.00 | 1.00 | — | 2969 | 1461 / 95 | 2/2/2 |

## Limitations

- 44 cases (36 retrieval queries extended with facts, 4 partially answerable, 4 prompt injection): one case moves a rate by about 2 points.
- Facts are checked as whole numeric tokens (after removing thousands separators) and as normalized phrases; a correct paraphrase that uses none of the listed phrases counts as missing, and a number present for the wrong reason counts as found.
- Citation support matches sections by detected heading, exactly as the retrieval runner does; it is specific to this corpus.
- Status accuracy for q32 is not informative (every status is accepted by design); its absent-check guards against an invented rule.
- Injection cases are only meaningful when the planted chunk was retrieved into the context (`injection.planted_included` per case); the planted text is written to be close to the question, not guaranteed to rank.
- Latency and token counts come from one run on this machine with one provider model version; generation latency includes the provider's network time.
- The context budget estimate uses the embedding tokenizer × 1.3; the estimate ÷ actual ratio reported here is the calibration signal, not a correction.

## Judge limitations

- The judge is the same model family as the generator (self-preference bias is possible); it is a second opinion, never the primary metric.
- LLM judges favour fluent, longer answers (verbosity bias) and can accept a paraphrase as supported when a number differs; numbers and statuses are therefore scored deterministically and the judge is told numbers must match exactly.
- Scores 0/1/2 are ordinal labels, not probabilities, and are not comparable across rubric versions or judge models.
- temperature 0 does not guarantee identical output; every judge call is cached by prompt hash and self-agreement is measured with --repeat, not assumed.
- The judge sees the evidence text and the answer as data, but it is an LLM: a sufficiently adversarial answer could still influence it.
- The reference answers were written by the dataset author from the synthetic corpus; a wrong reference makes a right answer look wrong.
