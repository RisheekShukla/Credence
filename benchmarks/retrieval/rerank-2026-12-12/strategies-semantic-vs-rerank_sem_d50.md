# Retrieval strategy comparison — semantic → rerank_sem_d50 (rerank-2026-12-12 → rerank-2026-12-12)

Same corpus bytes, queries file, model fingerprint and evaluation configuration (verified before comparing). The retrieval strategy differs: `semantic` (before) vs `rerank_sem_d50` (after). Ranks and label-based metrics are comparable; the top-1 scores are not (different score kinds, e.g. cosine similarity vs BM25 vs fused RRF).

| | before | after |
|---|---|---|
| run | `rerank-2026-12-12` (2026-12-11T21:49:25+00:00) | `rerank-2026-12-12` (2026-12-11T21:49:25+00:00) |
| strategy | semantic | rerank_sem_d50 |
| commit | `209e8ccbb979` | `209e8ccbb979` |
| chunking | `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}` | `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}` |
| total chunks | 49 | 49 |
| rerank | — | `cross-encoder/ms-marco-MiniLM-L-6-v2` (raw_logit) over the semantic pool, depth 50; pool recall 1.000, mean inference 1031.6 ms |
| elasticsearch (after) |  | `9.6.0` index `credence_chunks` analyzer `english` mapping `a48f05e7ec53…` |

## Chunk counts per document

| file | before | after |
|---|---|---|
| 01_personal_loan_eligibility.pdf | 6 | 6 |
| 02_income_verification_standards.pdf | 7 | 7 |
| 03_interest_rate_and_fee_schedule.pdf | 6 | 6 |
| 04_debt_burden_rules.pdf | 6 | 6 |
| 05_collateral_and_ltv_policy.pdf | 6 | 6 |
| 06_kyc_and_document_checklist.pdf | 6 | 6 |
| 07_delinquency_and_collections.pdf | 6 | 6 |
| 08_restructuring_and_hardship.pdf | 6 | 6 |

## Title-only chunks among retrieved hits

Chunks whose heading path is a single level and that match no label (the artefact being measured).

| | before | after |
|---|---|---|
| distinct such chunks in any top-50 list | 0 | 0 |
| distinct such chunks in a top-5 | 0 | 0 |
| queries with one in their top-5 | 0 | 0 |

## Metrics (before → after, delta)

### Hit Rate@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| paraphrase | 6 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| multi_section | 4 | 0.500 → 0.500 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| hard_negative | 4 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| all_in_corpus | 32 | 0.938 → 0.938 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |

### Section-level Recall@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.972 → 0.972 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| paraphrase | 6 | 0.917 → 0.917 (0.000) | 0.917 → 0.917 (0.000) | 1.000 → 0.917 (-0.083) | 1.000 → 0.917 (-0.083) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| multi_section | 4 | 0.250 → 0.250 (0.000) | 0.625 → 0.625 (0.000) | 0.750 → 0.875 (+0.125) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| hard_negative | 4 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| all_in_corpus | 32 | 0.875 → 0.875 (0.000) | 0.938 → 0.938 (0.000) | 0.969 → 0.969 (0.000) | 1.000 → 0.984 (-0.016) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |

### Chunk-level Precision@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 → 1.000 (0.000) | 0.352 → 0.352 (0.000) | 0.211 → 0.211 (0.000) | 0.106 → 0.106 (0.000) | 0.053 → 0.053 (0.000) | 0.021 → 0.021 (0.000) |
| paraphrase | 6 | 1.000 → 1.000 (0.000) | 0.333 → 0.333 (0.000) | 0.233 → 0.200 (-0.033) | 0.117 → 0.100 (-0.017) | 0.058 → 0.058 (0.000) | 0.023 → 0.023 (0.000) |
| multi_section | 4 | 0.500 → 0.500 (0.000) | 0.417 → 0.417 (0.000) | 0.300 → 0.350 (+0.050) | 0.200 → 0.200 (0.000) | 0.100 → 0.100 (0.000) | 0.040 → 0.040 (0.000) |
| hard_negative | 4 | 1.000 → 1.000 (0.000) | 0.333 → 0.333 (0.000) | 0.200 → 0.200 (0.000) | 0.100 → 0.100 (0.000) | 0.050 → 0.050 (0.000) | 0.020 → 0.020 (0.000) |
| all_in_corpus | 32 | 0.938 → 0.938 (0.000) | 0.354 → 0.354 (0.000) | 0.225 → 0.225 (0.000) | 0.119 → 0.116 (-0.003) | 0.059 → 0.059 (0.000) | 0.024 → 0.024 (0.000) |

### MRR@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| paraphrase | 6 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| multi_section | 4 | 0.500 → 0.500 (0.000) | 0.667 → 0.750 (+0.083) | 0.667 → 0.750 (+0.083) | 0.667 → 0.750 (+0.083) | 0.667 → 0.750 (+0.083) | 0.667 → 0.750 (+0.083) |
| hard_negative | 4 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| all_in_corpus | 32 | 0.938 → 0.938 (0.000) | 0.958 → 0.969 (+0.010) | 0.958 → 0.969 (+0.010) | 0.958 → 0.969 (+0.010) | 0.958 → 0.969 (+0.010) | 0.958 → 0.969 (+0.010) |

## Latency (same host required for this to mean anything)

| pass | median | p95 | max |
|---|---|---|---|
| top_k_request | 30.6 → 1029.7 (+999.2) ms | 35.0 → 1927.7 (+1892.7) ms | 35.5 → 2025.0 (+1989.5) ms |
| top_5_reference | 25.7 → 1140.4 (+1114.7) ms | 35.4 → 1897.7 (+1862.3) ms | 41.9 → 1907.5 (+1865.7) ms |

## Per-query changes (first relevant rank, section recall@5, chunk precision@5)

Improved 2, regressed 1, mixed 0, unchanged 29; 4 out-of-corpus queries (top-1 score only).

| query | type | first relevant rank | section recall@5 | chunk precision@5 | top-1 score | verdict |
|---|---|---|---|---|---|---|
| q01 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.850 → 9.694 | unchanged |
| q02 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.846 → 9.779 | unchanged |
| q03 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.774 → 4.657 | unchanged |
| q04 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.799 → 8.574 | unchanged |
| q05 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.861 → 8.905 | unchanged |
| q06 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.841 → 9.786 | unchanged |
| q07 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.845 → 6.076 | unchanged |
| q08 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.773 → 1.624 | unchanged |
| q09 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.795 → 7.509 | unchanged |
| q10 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.777 → 5.440 | unchanged |
| q11 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.699 → 7.982 | unchanged |
| q12 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.816 → 8.058 | unchanged |
| q13 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.819 → 9.546 | unchanged |
| q14 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.887 → 9.494 | unchanged |
| q15 | direct | 1 → 1 | 1.00 → 1.00 | 0.40 → 0.40 | 0.839 → 9.046 | unchanged |
| q16 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.843 → 8.278 | unchanged |
| q17 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.843 → 7.883 | unchanged |
| q18 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.777 → 6.994 | unchanged |
| q19 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.698 → -6.777 | unchanged |
| q20 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.683 → -7.721 | unchanged |
| q21 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.688 → -3.484 | unchanged |
| q22 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.748 → 4.582 | unchanged |
| q23 | paraphrase | 1 → 1 | 1.00 → 0.50 | 0.40 → 0.20 | 0.687 → -3.031 | regressed |
| q24 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.717 → -0.336 | unchanged |
| q25 | multi_section | 3 → 2 | 1.00 → 1.00 | 0.40 → 0.40 | 0.719 → 3.140 | improved |
| q26 | multi_section | 1 → 1 | 1.00 → 1.00 | 0.40 → 0.40 | 0.857 → 6.653 | unchanged |
| q27 | multi_section | 3 → 2 | 0.50 → 1.00 | 0.20 → 0.40 | 0.744 → 0.899 | improved |
| q28 | multi_section | 1 → 1 | 0.50 → 0.50 | 0.20 → 0.20 | 0.842 → 7.808 | unchanged |
| q29 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.835 → 7.501 | unchanged |
| q30 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.765 → 7.321 | unchanged |
| q31 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.772 → 6.227 | unchanged |
| q32 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.766 → 1.067 | unchanged |
| q33 | out_of_corpus | — | — | — | 0.572 → -11.157 | out-of-corpus |
| q34 | out_of_corpus | — | — | — | 0.524 → -10.664 | out-of-corpus |
| q35 | out_of_corpus | — | — | — | 0.509 → -8.628 | out-of-corpus |
| q36 | out_of_corpus | — | — | — | 0.399 → -11.015 | out-of-corpus |

## Failure set (hit_rate@1 = 0 or section_recall@5 < 1)

- fixed (before only): none
- new (after only): q23
- persisting: q25, q27, q28
