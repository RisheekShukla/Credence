# Strategy and candidate-depth sweep — rerank-2026-12-12

Same corpus, queries, model and isolation for every column (one run, one snapshot). Hybrid columns differ only in the candidate depth requested from EACH strategy; top_k was 50 for every request, so a hybrid list holds at most (semantic candidates + keyword candidates) distinct chunks and metrics at K beyond that length see a shorter list, never a deeper fetch. Rerank columns score the whole candidate pool (semantic top-N, or the union of semantic and keyword top-N) with the cross-encoder; `pool recall` is the mean section recall of that pool BEFORE reranking (the ceiling), `rerank ms` the mean cross-encoder inference time per query.

| strategy | config | mean candidates (sem / kw / pool) | pool recall | Hit@1 | Recall@5 | Precision@5 | Recall@10 | MRR@10 | median ms | p95 ms | rerank ms | failures |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| semantic | — | — | — | 0.938 | 0.969 | 0.225 | 1.000 | 0.958 | 30.6 | 35.0 | — | 3 |
| keyword | — | — | — | 0.812 | 0.891 | 0.206 | 0.938 | 0.855 | 25.6 | 36.0 | — | 7 |
| hybrid_d10 | RRF k=60, depth 10 | 10.0 / 9.2 / 14.0 | — | 0.906 | 0.969 | 0.225 | 1.000 | 0.933 | 42.9 | 51.7 | — | 4 |
| rerank_sem_d10 | cross-encoder over the semantic pool, depth 10 | 10.0 / — / 10.0 | 1.000 | 0.938 | 0.969 | 0.225 | 1.000 | 0.969 | 158.6 | 186.5 | 119.9 | 4 |
| rerank_sem_d20 | cross-encoder over the semantic pool, depth 20 | 20.0 / — / 20.0 | 1.000 | 0.938 | 0.969 | 0.225 | 0.984 | 0.969 | 321.4 | 1005.7 | 369.0 | 4 |
| rerank_sem_d50 | cross-encoder over the semantic pool, depth 50 | 49.0 / — / 49.0 | 1.000 | 0.938 | 0.969 | 0.225 | 0.984 | 0.969 | 1029.7 | 1927.7 | 1031.6 | 4 |
| rerank_hyb_d10 | cross-encoder over the hybrid pool, depth 10 | 10.0 / 9.2 / 14.0 | 1.000 | 0.938 | 0.969 | 0.225 | 1.000 | 0.969 | 271.7 | 976.0 | 310.0 | 4 |
| rerank_hyb_d20 | cross-encoder over the hybrid pool, depth 20 | 20.0 / 16.4 / 25.8 | 1.000 | 0.938 | 0.969 | 0.225 | 0.984 | 0.969 | 427.1 | 1593.7 | 563.9 | 4 |
| rerank_hyb_d50 | cross-encoder over the hybrid pool, depth 50 | 49.0 / 21.9 / 49.0 | 1.000 | 0.938 | 0.969 | 0.225 | 0.984 | 0.969 | 1344.2 | 2120.1 | 1227.1 | 4 |

## First relevant rank per in-corpus query

`—` = no relevant chunk in the returned list. Focus queries are marked with `*`.

| query | type | semantic | keyword | hybrid_d10 | rerank_sem_d10 | rerank_sem_d20 | rerank_sem_d50 | rerank_hyb_d10 | rerank_hyb_d20 | rerank_hyb_d50 |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q02 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q03 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q04 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q05 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q06 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q07 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q08 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q09* | direct | 1 | 5 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| q10 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q11 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q12 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q13 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q14 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q15 | direct | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) |
| q16 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q17 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q18 | direct | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q19* | paraphrase | 1 | 6 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q20* | paraphrase | 1 | 31 | 5 | 1 | 1 | 1 | 1 | 1 | 1 |
| q21 | paraphrase | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q22 | paraphrase | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q23* | paraphrase | 1 (R@5 1.00) | 19 (R@5 0.00) | 3 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) |
| q24 | paraphrase | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q25* | multi_section | 3 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) |
| q26 | multi_section | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) | 1 (R@5 1.00) |
| q27* | multi_section | 3 (R@5 0.50) | 1 (R@5 1.00) | 1 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) | 2 (R@5 1.00) |
| q28* | multi_section | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) | 1 (R@5 0.50) |
| q29* | hard_negative | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q30 | hard_negative | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q31* | hard_negative | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q32 | hard_negative | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

## Candidate pool per in-corpus query (rerank blocks)

Per block: `pool size · section recall of the pool · first relevant pool rank → first relevant rank after reranking`. A pool recall below 1.00 cannot be repaired by any reranker; a pool rank far from the reranked rank is what the cross-encoder changed.

| query | type | rerank_sem_d10 | rerank_sem_d20 | rerank_sem_d50 | rerank_hyb_d10 | rerank_hyb_d20 | rerank_hyb_d50 |
|---|---|---|---|---|---|---|---|
| q01 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 13 · 1.00 · 1 → 1 | 28 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q02 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 14 · 1.00 · 1 → 1 | 27 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q03 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 12 · 1.00 · 1 → 1 | 24 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q04 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 14 · 1.00 · 1 → 1 | 23 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q05 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 15 · 1.00 · 1 → 1 | 25 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q06 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 13 · 1.00 · 1 → 1 | 21 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q07 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 14 · 1.00 · 1 → 1 | 26 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q08 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 14 · 1.00 · 1 → 1 | 29 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q09* | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 10 · 1.00 · 3 → 1 | 20 · 1.00 · 3 → 1 | 49 · 1.00 · 3 → 1 |
| q10 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 15 · 1.00 · 1 → 1 | 28 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q11 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 12 · 1.00 · 1 → 1 | 27 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q12 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 16 · 1.00 · 1 → 1 | 25 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q13 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 15 · 1.00 · 1 → 1 | 22 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q14 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 17 · 1.00 · 1 → 1 | 31 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q15 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 13 · 1.00 · 1 → 1 | 29 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q16 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 14 · 1.00 · 1 → 1 | 30 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q17 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 18 · 1.00 · 1 → 1 | 27 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q18 | direct | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 16 · 1.00 · 1 → 1 | 28 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q19* | paraphrase | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 13 · 1.00 · 1 → 1 | 24 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q20* | paraphrase | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 17 · 1.00 · 5 → 1 | 29 · 1.00 · 12 → 1 | 49 · 1.00 · 8 → 1 |
| q21 | paraphrase | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 16 · 1.00 · 1 → 1 | 32 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q22 | paraphrase | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 13 · 1.00 · 1 → 1 | 21 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q23* | paraphrase | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 18 · 1.00 · 3 → 1 | 33 · 1.00 · 3 → 1 | 49 · 1.00 · 3 → 1 |
| q24 | paraphrase | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 15 · 1.00 · 1 → 1 | 30 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q25* | multi_section | 10 · 1.00 · 3 → 2 | 20 · 1.00 · 3 → 2 | 49 · 1.00 · 3 → 2 | 13 · 1.00 · 1 → 2 | 24 · 1.00 · 1 → 2 | 49 · 1.00 · 1 → 2 |
| q26 | multi_section | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 11 · 1.00 · 1 → 1 | 26 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q27* | multi_section | 10 · 1.00 · 3 → 2 | 20 · 1.00 · 3 → 2 | 49 · 1.00 · 3 → 2 | 14 · 1.00 · 1 → 2 | 28 · 1.00 · 1 → 2 | 49 · 1.00 · 1 → 2 |
| q28* | multi_section | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 14 · 1.00 · 1 → 1 | 26 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q29* | hard_negative | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 13 · 1.00 · 1 → 1 | 23 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q30 | hard_negative | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 14 · 1.00 · 1 → 1 | 24 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q31* | hard_negative | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 15 · 1.00 · 1 → 1 | 26 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |
| q32 | hard_negative | 10 · 1.00 · 1 → 1 | 20 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 | 14 · 1.00 · 1 → 1 | 26 · 1.00 · 1 → 1 | 49 · 1.00 · 1 → 1 |

