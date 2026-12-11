# Strategy and candidate-depth sweep — hybrid-2026-12-11

Same corpus, queries, model and isolation for every column (one run, one snapshot). Hybrid columns differ only in the candidate depth requested from EACH strategy; top_k was 50 for every request, so a hybrid list holds at most (semantic candidates + keyword candidates) distinct chunks and metrics at K beyond that length see a shorter list, never a deeper fetch.

| strategy | fusion | mean candidates (sem / kw / fused) | Hit@1 | Recall@5 | Precision@5 | Recall@10 | MRR@10 | median ms | p95 ms | failures |
|---|---|---|---|---|---|---|---|---|---|---|
| semantic | — | — | 0.938 | 0.969 | 0.225 | 1.000 | 0.958 | 33.7 | 71.9 | 3 |
| keyword | — | — | 0.812 | 0.891 | 0.206 | 0.938 | 0.855 | 41.9 | 97.3 | 7 |
| hybrid_d10 | RRF k=60, depth 10 | 10.0 / 9.2 / 14.0 | 0.906 | 0.969 | 0.225 | 1.000 | 0.933 | 74.0 | 87.0 | 4 |
| hybrid_d20 | RRF k=60, depth 20 | 20.0 / 16.4 / 25.8 | 0.906 | 0.938 | 0.219 | 0.969 | 0.927 | 75.6 | 100.3 | 4 |
| hybrid_d50 | RRF k=60, depth 50 | 49.0 / 21.9 / 49.0 | 0.906 | 0.938 | 0.219 | 0.984 | 0.931 | 70.7 | 97.6 | 4 |

## First relevant rank per in-corpus query

`—` = no relevant chunk in the returned list. Focus queries are marked with `*`.

| query | type | semantic | keyword | hybrid_d10 | hybrid_d20 | hybrid_d50 |
|---|---|---|---|---|---|---|
| q01 | direct | 1 | 1 | 1 | 1 | 1 |
| q02 | direct | 1 | 1 | 1 | 1 | 1 |
| q03 | direct | 1 | 1 | 1 | 1 | 1 |
| q04 | direct | 1 | 1 | 1 | 1 | 1 |
| q05 | direct | 1 | 1 | 1 | 1 | 1 |
| q06 | direct | 1 | 1 | 1 | 1 | 1 |
| q07 | direct | 1 | 1 | 1 | 1 | 1 |
| q08 | direct | 1 | 1 | 1 | 1 | 1 |
| q09* | direct | 1 | 5 | 3 | 3 | 3 |
| q10 | direct | 1 | 1 | 1 | 1 | 1 |
| q11 | direct | 1 | 1 | 1 | 1 | 1 |
| q12 | direct | 1 | 1 | 1 | 1 | 1 |
| q13 | direct | 1 | 1 | 1 | 1 | 1 |
| q14 | direct | 1 | 1 | 1 | 1 | 1 |
| q15 | direct | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) |
| q16 | direct | 1 | 1 | 1 | 1 | 1 |
| q17 | direct | 1 | 1 | 1 | 1 | 1 |
| q18 | direct | 1 | 1 | 1 | 1 | 1 |
| q19* | paraphrase | 1 | 6 | 1 | 1 | 1 |
| q20* | paraphrase | 1 | 31 | 5 | 12 | 8 |
| q21 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| q22 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| q23* | paraphrase | 1 (R@5 1.00) | 19 (R@5 0.00) | 3 (R@5 0.50) | 3 (R@5 0.50) | 3 (R@5 0.50) |
| q24 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| q25* | multi_section | 3 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) |
| q26 | multi_section | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) |
| q27* | multi_section | 3 (R@5 0.50) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) |
| q28* | multi_section | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) |
| q29* | hard_negative | 1 | 2 | 1 | 1 | 1 |
| q30 | hard_negative | 1 | 1 | 1 | 1 | 1 |
| q31* | hard_negative | 1 | 2 | 1 | 1 | 1 |
| q32 | hard_negative | 1 | 1 | 1 | 1 | 1 |

