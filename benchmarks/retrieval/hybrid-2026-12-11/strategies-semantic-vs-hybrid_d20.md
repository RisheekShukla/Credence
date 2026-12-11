# Retrieval strategy comparison — semantic → hybrid_d20 (hybrid-2026-12-11 → hybrid-2026-12-11)

Same corpus bytes, queries file, model fingerprint and evaluation configuration (verified before comparing). The retrieval strategy differs: `semantic` (before) vs `hybrid_d20` (after). Ranks and label-based metrics are comparable; the top-1 scores are not (different score kinds, e.g. cosine similarity vs BM25 vs fused RRF).

| | before | after |
|---|---|---|
| run | `hybrid-2026-12-11` (2026-12-11T12:07:55+00:00) | `hybrid-2026-12-11` (2026-12-11T12:07:55+00:00) |
| strategy | semantic | hybrid_d20 |
| commit | `87ec75aa9ace` | `87ec75aa9ace` |
| chunking | `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}` | `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}` |
| total chunks | 49 | 49 |
| fusion | — | RRF k=60, depth 20 |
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
| direct | 18 | 1.000 → 0.944 (-0.056) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| paraphrase | 6 | 1.000 → 0.667 (-0.333) | 1.000 → 0.833 (-0.167) | 1.000 → 0.833 (-0.167) | 1.000 → 0.833 (-0.167) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| multi_section | 4 | 0.500 → 1.000 (+0.500) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| hard_negative | 4 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| all_in_corpus | 32 | 0.938 → 0.906 (-0.031) | 1.000 → 0.969 (-0.031) | 1.000 → 0.969 (-0.031) | 1.000 → 0.969 (-0.031) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |

### Section-level Recall@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.972 → 0.917 (-0.056) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| paraphrase | 6 | 0.917 → 0.667 (-0.250) | 0.917 → 0.750 (-0.167) | 1.000 → 0.750 (-0.250) | 1.000 → 0.833 (-0.167) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| multi_section | 4 | 0.250 → 0.500 (+0.250) | 0.625 → 0.625 (0.000) | 0.750 → 0.875 (+0.125) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| hard_negative | 4 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| all_in_corpus | 32 | 0.875 → 0.828 (-0.047) | 0.938 → 0.906 (-0.031) | 0.969 → 0.938 (-0.031) | 1.000 → 0.969 (-0.031) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |

### Chunk-level Precision@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 → 0.944 (-0.056) | 0.352 → 0.352 (0.000) | 0.211 → 0.211 (0.000) | 0.106 → 0.106 (0.000) | 0.053 → 0.053 (0.000) | 0.021 → 0.021 (0.000) |
| paraphrase | 6 | 1.000 → 0.667 (-0.333) | 0.333 → 0.278 (-0.056) | 0.233 → 0.167 (-0.067) | 0.117 → 0.100 (-0.017) | 0.058 → 0.058 (0.000) | 0.023 → 0.023 (0.000) |
| multi_section | 4 | 0.500 → 1.000 (+0.500) | 0.417 → 0.417 (0.000) | 0.300 → 0.350 (+0.050) | 0.200 → 0.200 (0.000) | 0.100 → 0.100 (0.000) | 0.040 → 0.040 (0.000) |
| hard_negative | 4 | 1.000 → 1.000 (0.000) | 0.333 → 0.333 (0.000) | 0.200 → 0.200 (0.000) | 0.100 → 0.100 (0.000) | 0.050 → 0.050 (0.000) | 0.020 → 0.020 (0.000) |
| all_in_corpus | 32 | 0.938 → 0.906 (-0.031) | 0.354 → 0.344 (-0.010) | 0.225 → 0.219 (-0.006) | 0.119 → 0.116 (-0.003) | 0.059 → 0.059 (0.000) | 0.024 → 0.024 (0.000) |

### MRR@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 → 0.944 (-0.056) | 1.000 → 0.963 (-0.037) | 1.000 → 0.963 (-0.037) | 1.000 → 0.963 (-0.037) | 1.000 → 0.963 (-0.037) | 1.000 → 0.963 (-0.037) |
| paraphrase | 6 | 1.000 → 0.667 (-0.333) | 1.000 → 0.722 (-0.278) | 1.000 → 0.722 (-0.278) | 1.000 → 0.722 (-0.278) | 1.000 → 0.736 (-0.264) | 1.000 → 0.736 (-0.264) |
| multi_section | 4 | 0.500 → 1.000 (+0.500) | 0.667 → 1.000 (+0.333) | 0.667 → 1.000 (+0.333) | 0.667 → 1.000 (+0.333) | 0.667 → 1.000 (+0.333) | 0.667 → 1.000 (+0.333) |
| hard_negative | 4 | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) | 1.000 → 1.000 (0.000) |
| all_in_corpus | 32 | 0.938 → 0.906 (-0.031) | 0.958 → 0.927 (-0.031) | 0.958 → 0.927 (-0.031) | 0.958 → 0.927 (-0.031) | 0.958 → 0.930 (-0.029) | 0.958 → 0.930 (-0.029) |

## Latency (same host required for this to mean anything)

| pass | median | p95 | max |
|---|---|---|---|
| top_k_request | 33.7 → 75.6 (+41.9) ms | 71.9 → 100.3 (+28.4) ms | 188.1 → 221.3 (+33.2) ms |
| top_5_reference | 29.0 → 78.0 (+49.0) ms | 62.9 → 105.1 (+42.2) ms | 65.1 → 132.8 (+67.7) ms |

## Per-query changes (first relevant rank, section recall@5, chunk precision@5)

Improved 2, regressed 3, mixed 0, unchanged 27; 4 out-of-corpus queries (top-1 score only).

| query | type | first relevant rank | section recall@5 | chunk precision@5 | top-1 score | verdict |
|---|---|---|---|---|---|---|
| q01 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.850 → 0.033 | unchanged |
| q02 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.846 → 0.033 | unchanged |
| q03 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.774 → 0.033 | unchanged |
| q04 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.799 → 0.033 | unchanged |
| q05 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.861 → 0.033 | unchanged |
| q06 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.841 → 0.033 | unchanged |
| q07 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.845 → 0.033 | unchanged |
| q08 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.773 → 0.033 | unchanged |
| q09 | direct | 1 → 3 | 1.00 → 1.00 | 0.20 → 0.20 | 0.795 → 0.032 | regressed |
| q10 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.777 → 0.033 | unchanged |
| q11 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.699 → 0.033 | unchanged |
| q12 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.816 → 0.033 | unchanged |
| q13 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.819 → 0.033 | unchanged |
| q14 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.887 → 0.033 | unchanged |
| q15 | direct | 1 → 1 | 1.00 → 1.00 | 0.40 → 0.40 | 0.839 → 0.033 | unchanged |
| q16 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.843 → 0.033 | unchanged |
| q17 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.843 → 0.033 | unchanged |
| q18 | direct | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.777 → 0.033 | unchanged |
| q19 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.698 → 0.032 | unchanged |
| q20 | paraphrase | 1 → 12 | 1.00 → 0.00 | 0.20 → 0.00 | 0.683 → 0.032 | regressed |
| q21 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.688 → 0.033 | unchanged |
| q22 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.748 → 0.033 | unchanged |
| q23 | paraphrase | 1 → 3 | 1.00 → 0.50 | 0.40 → 0.20 | 0.687 → 0.032 | regressed |
| q24 | paraphrase | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.717 → 0.033 | unchanged |
| q25 | multi_section | 3 → 1 | 1.00 → 1.00 | 0.40 → 0.40 | 0.719 → 0.032 | improved |
| q26 | multi_section | 1 → 1 | 1.00 → 1.00 | 0.40 → 0.40 | 0.857 → 0.033 | unchanged |
| q27 | multi_section | 3 → 1 | 0.50 → 1.00 | 0.20 → 0.40 | 0.744 → 0.032 | improved |
| q28 | multi_section | 1 → 1 | 0.50 → 0.50 | 0.20 → 0.20 | 0.842 → 0.033 | unchanged |
| q29 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.835 → 0.033 | unchanged |
| q30 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.765 → 0.033 | unchanged |
| q31 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.772 → 0.033 | unchanged |
| q32 | hard_negative | 1 → 1 | 1.00 → 1.00 | 0.20 → 0.20 | 0.766 → 0.033 | unchanged |
| q33 | out_of_corpus | — | — | — | 0.572 → 0.032 | out-of-corpus |
| q34 | out_of_corpus | — | — | — | 0.524 → 0.032 | out-of-corpus |
| q35 | out_of_corpus | — | — | — | 0.509 → 0.016 | out-of-corpus |
| q36 | out_of_corpus | — | — | — | 0.399 → 0.016 | out-of-corpus |

## Failure set (hit_rate@1 = 0 or section_recall@5 < 1)

- fixed (before only): q25, q27
- new (after only): q09, q20, q23
- persisting: q28
