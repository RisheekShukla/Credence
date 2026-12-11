# Retrieval strategy comparison — semantic → keyword (hybrid-2026-12-11 → hybrid-2026-12-11)

Same corpus bytes, queries file, model fingerprint and evaluation configuration (verified before comparing). The retrieval strategy differs: `semantic` (before) vs `keyword` (after). Ranks and label-based metrics are comparable; the top-1 scores are not (different score kinds, e.g. cosine similarity vs BM25 vs fused RRF).

| | before | after |
|---|---|---|
| run | `hybrid-2026-12-11` (2026-12-11T12:07:55+00:00) | `hybrid-2026-12-11` (2026-12-11T12:07:55+00:00) |
| strategy | semantic | keyword |
| commit | `87ec75aa9ace` | `87ec75aa9ace` |
| chunking | `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}` | `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}` |
| total chunks | 49 | 49 |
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
| direct | 18 | 1.000 → 0.944 (-0.056) | 1.000 → 0.944 (-0.056) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| paraphrase | 6 | 1.000 → 0.500 (-0.500) | 1.000 → 0.500 (-0.500) | 1.000 → 0.500 (-0.500) | 1.000 → 0.667 (-0.333) | 1.000 → 0.833 (-0.167) | 1.000 → 1.000 (0.000) |
| multi_section | 4 | 0.500 → 1.000 (+0.500) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| hard_negative | 4 | 1.000 → 0.500 (-0.500) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| all_in_corpus | 32 | 0.938 → 0.812 (-0.125) | 1.000 → 0.875 (-0.125) | 1.000 → 0.906 (-0.094) | 1.000 → 0.938 (-0.062) | 1.000 → 0.969 (-0.031) | 1.000 → 1.000 (0.000) |

### Section-level Recall@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.972 → 0.917 (-0.056) | 1.000 → 0.944 (-0.056) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| paraphrase | 6 | 0.917 → 0.500 (-0.417) | 0.917 → 0.500 (-0.417) | 1.000 → 0.500 (-0.500) | 1.000 → 0.667 (-0.333) | 1.000 → 0.750 (-0.250) | 1.000 → 0.917 (-0.083) |
| multi_section | 4 | 0.250 → 0.500 (+0.250) | 0.625 → 0.625 (0.000) | 0.750 → 0.875 (+0.125) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| hard_negative | 4 | 1.000 → 0.500 (-0.500) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| all_in_corpus | 32 | 0.875 → 0.734 (-0.141) | 0.938 → 0.828 (-0.109) | 0.969 → 0.891 (-0.078) | 1.000 → 0.938 (-0.062) | 1.000 → 0.953 (-0.047) | 1.000 → 0.984 (-0.016) |

### Chunk-level Precision@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 → 0.944 (-0.056) | 0.352 → 0.333 (-0.019) | 0.211 → 0.211 (0.000) | 0.106 → 0.106 (0.000) | 0.053 → 0.053 (0.000) | 0.021 → 0.021 (0.000) |
| paraphrase | 6 | 1.000 → 0.500 (-0.500) | 0.333 → 0.167 (-0.167) | 0.233 → 0.100 (-0.133) | 0.117 → 0.067 (-0.050) | 0.058 → 0.042 (-0.017) | 0.023 → 0.020 (-0.003) |
| multi_section | 4 | 0.500 → 1.000 (+0.500) | 0.417 → 0.417 (0.000) | 0.300 → 0.350 (+0.050) | 0.200 → 0.200 (0.000) | 0.100 → 0.100 (0.000) | 0.040 → 0.040 (0.000) |
| hard_negative | 4 | 1.000 → 0.500 (-0.500) | 0.333 → 0.333 (0.000) | 0.200 → 0.200 (0.000) | 0.100 → 0.100 (0.000) | 0.050 → 0.050 (0.000) | 0.020 → 0.020 (0.000) |
| all_in_corpus | 32 | 0.938 → 0.812 (-0.125) | 0.354 → 0.312 (-0.042) | 0.225 → 0.206 (-0.019) | 0.119 → 0.109 (-0.009) | 0.059 → 0.056 (-0.003) | 0.024 → 0.023 (-0.001) |

### MRR@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 → 0.944 (-0.056) | 1.000 → 0.944 (-0.056) | 1.000 → 0.956 (-0.044) | 1.000 → 0.956 (-0.044) | 1.000 → 0.956 (-0.044) | 1.000 → 0.956 (-0.044) |
| paraphrase | 6 | 1.000 → 0.500 (-0.500) | 1.000 → 0.500 (-0.500) | 1.000 → 0.500 (-0.500) | 1.000 → 0.528 (-0.472) | 1.000 → 0.537 (-0.463) | 1.000 → 0.542 (-0.458) |
| multi_section | 4 | 0.500 → 1.000 (+0.500) | 0.667 → 1.000 (+0.333) | 0.667 → 1.000 (+0.333) | 0.667 → 1.000 (+0.333) | 0.667 → 1.000 (+0.333) | 0.667 → 1.000 (+0.333) |
| hard_negative | 4 | 1.000 → 0.500 (-0.500) | 1.000 → 0.750 (-0.250) | 1.000 → 0.750 (-0.250) | 1.000 → 0.750 (-0.250) | 1.000 → 0.750 (-0.250) | 1.000 → 0.750 (-0.250) |
| all_in_corpus | 32 | 0.938 → 0.812 (-0.125) | 0.958 → 0.844 (-0.115) | 0.958 → 0.850 (-0.108) | 0.958 → 0.855 (-0.103) | 0.958 → 0.857 (-0.101) | 0.958 → 0.858 (-0.100) |

## Latency (same host required for this to mean anything)

| pass | median | p95 | max |
|---|---|---|---|
| top_k_request | 33.7 → 41.9 (+8.2) ms | 71.9 → 97.3 (+25.4) ms | 188.1 → 151.6 (-36.6) ms |
| top_5_reference | 29.0 → 30.9 (+1.9) ms | 62.9 → 81.1 (+18.2) ms | 65.1 → 413.2 (+348.1) ms |

## Per-query changes (first relevant rank, section recall@5, chunk precision@5)

Improved 2, regressed 6, mixed 0, unchanged 24; 4 out-of-corpus queries (top-1 score only).

| query | type | first relevant rank | section recall@5 | chunk precision@5 | top-1 score | verdict |
|---|---|---|---|---|---|---|
| q01 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.850 → 18.146 | unchanged |
| q02 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.846 → 13.642 | unchanged |
| q03 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.774 → 16.918 | unchanged |
| q04 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.799 → 21.783 | unchanged |
| q05 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.861 → 11.673 | unchanged |
| q06 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.841 → 11.232 | unchanged |
| q07 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.845 → 13.025 | unchanged |
| q08 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.773 → 10.710 | unchanged |
| q09 | direct | 1 → 5 | 1.00 → 1.00 | 0.20 → 0.20 | 0.795 → 8.090 | regressed |
| q10 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.777 → 11.390 | unchanged |
| q11 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.699 → 14.417 | unchanged |
| q12 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.816 → 11.842 | unchanged |
| q13 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.819 → 22.311 | unchanged |
| q14 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.887 → 11.538 | unchanged |
| q15 | direct | 1 → 1 | 1.00 → 1.00 | 0.40 → 0.40 | 0.839 → 21.188 | unchanged |
| q16 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.843 → 14.523 | unchanged |
| q17 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.843 → 7.496 | unchanged |
| q18 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.777 → 11.600 | unchanged |
| q19 | paraphrase | 1 → 6 | 1.00 → 0.00 | 0.20 → 0.00 | 0.698 → 6.650 | regressed |
| q20 | paraphrase | 1 → 31 | 1.00 → 0.00 | 0.20 → 0.00 | 0.683 → 7.083 | regressed |
| q21 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.688 → 11.654 | unchanged |
| q22 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.748 → 9.244 | unchanged |
| q23 | paraphrase | 1 → 19 | 1.00 → 0.00 | 0.40 → 0.00 | 0.687 → 4.117 | regressed |
| q24 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.717 → 11.261 | unchanged |
| q25 | multi_section | 3 → 1 | 1.00 → 1.00 | 0.40 → 0.40 | 0.719 → 20.895 | improved |
| q26 | multi_section | 1 → 1 | 1.00 → 1.00 | 0.40 → 0.40 | 0.857 → 21.056 | unchanged |
| q27 | multi_section | 3 → 1 | 0.50 → 1.00 | 0.20 → 0.40 | 0.744 → 9.898 | improved |
| q28 | multi_section | 1 → 1 | 0.50 → 0.50 | 0.20 → 0.20 | 0.842 → 17.718 | unchanged |
| q29 | hard_negative | 1 → 2 | 1.00 → 1.00 | 0.20 → 0.20 | 0.835 → 18.438 | regressed |
| q30 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.765 → 16.931 | unchanged |
| q31 | hard_negative | 1 → 2 | 1.00 → 1.00 | 0.20 → 0.20 | 0.772 → 15.740 | regressed |
| q32 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.766 → 13.025 | unchanged |
| q33 | out_of_corpus | — | — | — | 0.572 → 6.677 | out-of-corpus |
| q34 | out_of_corpus | — | — | — | 0.524 → 4.705 | out-of-corpus |
| q35 | out_of_corpus | — | — | — | 0.509 → — | out-of-corpus |
| q36 | out_of_corpus | — | — | — | 0.399 → — | out-of-corpus |

## Failure set (hit_rate@1 = 0 or section_recall@5 < 1)

- fixed (before only): q25, q27
- new (after only): q09, q19, q20, q23, q29, q31
- persisting: q28
