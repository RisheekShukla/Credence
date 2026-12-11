# Retrieval evaluation — hybrid-2026-12-11 — hybrid_d20 strategy

Generated 2026-12-11T12:07:55+00:00 against `http://127.0.0.1:8016`.

## Provenance

- Code: commit `87ec75aa9acea7f02748c5933c26e96c5cc6a2f6` (clean working tree)
- Model: `BAAI/bge-small-en-v1.5` revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` fingerprint `e854dc442960493dfb8bcbd8f812bf69fe261037663437002b9c82668f63cce4` (384-d)
- Stored chunking config (from the ingested documents): `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}`
- Evaluation queries: `data\synthetic\eval\queries.json` sha256 `087ec53f953ed5100fcac0b4114c1d50a50b6c84bdff03ed455b1d24a2098dd0` (36 queries)
- Corpus identity (combined sha256 of the 8 PDFs): `9a983f9f599753472aff994472c563a4b2547c17ddace65e0b1e334ae4f0e4d8`
- Fusion: Reciprocal Rank Fusion, k = 60, candidate depth 20 per strategy (requested; actual candidates per query are recorded: mean semantic 20.0, mean keyword 16.4, mean fused 25.8). Keyword candidates filtered by the loaded model's fingerprint; every response asserted degraded = false.
- Elasticsearch `9.6.0` (Lucene `10.5.2`), index `credence_chunks`, analyzer `english`, query fields `['text', 'headings^2']`, settings `{'number_of_shards': '1', 'number_of_replicas': '0'}`, mapping fingerprint `a48f05e7ec536b2fb0f95247b09ab8a07d44cc3afbc2a074bf709496c03efdf9` (stored in the index: `a48f05e7ec536b2fb0f95247b09ab8a07d44cc3afbc2a074bf709496c03efdf9`).
- Isolation: the index holds exactly the corpus chunks: 49 indexed ids = 49 PostgreSQL ids of the 8 corpus documents (exact set match: True, extra 0, missing 0); every search filtered to those document ids with stored = indexed = index total asserted.
- K values [1, 3, 5, 10, 20, 50] sliced from one top-50 request per query; thresholds 0.0–1.0 step 0.01.

| Corpus file | sha256 | document_id | chunks |
|---|---|---|---|
| 01_personal_loan_eligibility.pdf | `1bc6042736b3b2bd…` | `27c5e4dd-392f-4c67-8aaa-881d0edd931d` | 6 |
| 02_income_verification_standards.pdf | `d1c913114a8c6ec3…` | `2a86d90d-bbfb-4919-b35e-020256c4b70c` | 7 |
| 03_interest_rate_and_fee_schedule.pdf | `8b117e3ae0963e51…` | `8b3e8ddb-6d91-4ff8-8b31-9722a4d1945f` | 6 |
| 04_debt_burden_rules.pdf | `e4f0820c182bf25f…` | `c0f043d4-70ef-4529-9ec1-39c2a5a78418` | 6 |
| 05_collateral_and_ltv_policy.pdf | `1ce54848e8acb712…` | `c8ce49c2-978b-4cdd-af49-3a872ada247e` | 6 |
| 06_kyc_and_document_checklist.pdf | `6b559955a00f8a88…` | `48b85211-133b-451e-bcc1-bac7c6cc6f67` | 6 |
| 07_delinquency_and_collections.pdf | `be53876ea01f33c1…` | `70a7716f-c643-4c67-ac8b-7ccf9a82e30f` | 6 |
| 08_restructuring_and_hardship.pdf | `525129c32b97da67…` | `0377ca4a-00c6-4297-9009-3487bbc7971d` | 6 |

## Metrics by query type

Section-level Recall@K counts distinct labelled sections; chunk-level Precision@K counts relevant chunks over a fixed denominator K (positions beyond the returned list count as non-relevant). Out-of-corpus queries have no labels and are excluded here.

### Hit Rate@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.944 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 0.667 | 0.833 | 0.833 | 0.833 | 1.000 | 1.000 |
| multi_section | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.906 | 0.969 | 0.969 | 0.969 | 1.000 | 1.000 |

### Section-level Recall@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.917 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 0.667 | 0.750 | 0.750 | 0.833 | 1.000 | 1.000 |
| multi_section | 4 | 0.500 | 0.625 | 0.875 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.828 | 0.906 | 0.938 | 0.969 | 1.000 | 1.000 |

### Chunk-level Precision@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.944 | 0.352 | 0.211 | 0.106 | 0.053 | 0.021 |
| paraphrase | 6 | 0.667 | 0.278 | 0.167 | 0.100 | 0.058 | 0.023 |
| multi_section | 4 | 1.000 | 0.417 | 0.350 | 0.200 | 0.100 | 0.040 |
| hard_negative | 4 | 1.000 | 0.333 | 0.200 | 0.100 | 0.050 | 0.020 |
| all_in_corpus | 32 | 0.906 | 0.344 | 0.219 | 0.116 | 0.059 | 0.024 |

### MRR@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.944 | 0.963 | 0.963 | 0.963 | 0.963 | 0.963 |
| paraphrase | 6 | 0.667 | 0.722 | 0.722 | 0.722 | 0.736 | 0.736 |
| multi_section | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.906 | 0.927 | 0.927 | 0.927 | 0.930 | 0.930 |

## Out-of-corpus queries (no relevant section exists)

| query | top-1 score | top-5 min | top-5 max |
|---|---|---|---|
| q33 | 0.032 | 0.030 | 0.032 |
| q34 | 0.032 | 0.029 | 0.032 |
| q35 | 0.016 | 0.015 | 0.016 |
| q36 | 0.016 | 0.015 | 0.016 |

## Threshold analysis (diagnostic, not a production rule)

Not computed for this strategy: fused RRF scores are sums of 1/(k + rank) terms, not similarities; a fixed 0–1 grid has no meaning. The out-of-corpus score table above is the only score-distribution view.

## Latency (end-to-end HTTP, client wall clock)

- **Top-50 request** (the one the metrics come from): median 75.6 ms, p95 100.3 ms, min 40.8 ms, max 221.3 ms over 36 requests.
- **Separate top-5 pass** (reference only, not used for metrics): median 78.0 ms, p95 105.1 ms over 36 requests.
- Metrics at K < 50 are slices of the top-50 response and have no latency of their own.

## Per-query failures (hit_rate@1 = 0 or section_recall@5 < 1)

### q09 (direct) — first relevant at rank 3, section recall@5 1.00

- expected `04_debt_burden_rules` / 4.1 Definition of the Fixed Obligation to Income Ratio: rank 3
- outranked by:
  - #1 0.032 `04_debt_burden_rules` / 4.3 Maximum FOIR by Income Band
  - #2 0.032 `02_income_verification_standards` / 2.1 Purpose and Scope of Income Verification

### q20 (paraphrase) — first relevant at rank 12, section recall@5 0.00

- expected `03_interest_rate_and_fee_schedule` / 3.4 Prepayment and Foreclosure Rules: rank 12
- outranked by:
  - #1 0.032 `01_personal_loan_eligibility` / 1.5 Exclusions and Ineligible Applicants
  - #2 0.031 `05_collateral_and_ltv_policy` / 5.4 Margin Calls on Share-Backed Loans
  - #3 0.030 `07_delinquency_and_collections` / 7.5 Write-Off Criteria and Approval
  - #4 0.030 `04_debt_burden_rules` / 4.5 Obligations Being Closed with the New Loan
  - #5 0.029 `03_interest_rate_and_fee_schedule` / 3.1 Base Rate and Risk Premium Tiers
  - #6 0.029 `01_personal_loan_eligibility` / 1.1 Minimum Age and Residency Requirements
  - #7 0.028 `07_delinquency_and_collections` / 7.1 Days Past Due Buckets
  - #8 0.027 `05_collateral_and_ltv_policy` / 5.5 Insurance of Collateral
  - #9 0.027 `05_collateral_and_ltv_policy` / 5.1 Eligible Collateral Classes
  - #10 0.026 `03_interest_rate_and_fee_schedule` / 3.6 Rate Change Notification for Floating Rate Loans
  - #11 0.025 `01_personal_loan_eligibility` / 1.6 Guarantor Requirements for Band C Applicants

### q23 (paraphrase) — first relevant at rank 3, section recall@5 0.50

- expected `08_restructuring_and_hardship` / 8.1 Hardship Eligibility Triggers: rank 3
- expected `07_delinquency_and_collections` / 7.6 Referral of Distressed Borrowers to Hardship Assessment: rank 10
- outranked by:
  - #1 0.032 `01_personal_loan_eligibility` / 1.5 Exclusions and Ineligible Applicants
  - #2 0.032 `04_debt_burden_rules` / 4.5 Obligations Being Closed with the New Loan

### q28 (multi_section) — first relevant at rank 1, section recall@5 0.50

- expected `08_restructuring_and_hardship` / 8.4 Tenure Extension Limits: rank 1
- expected `01_personal_loan_eligibility` / 1.1 Minimum Age and Residency Requirements: rank 6

## Limitations

- Relevance is matched by section heading (exact detected heading or whole line of the chunk text); it is specific to this corpus, where every section is heading-isolated and headings are unique.
- Chunker version 2 (see app/config.py: CHUNKER_VERSION for the history). Title-only chunks (a document's level-1 title alone) never match a section label and count as irrelevant hits; version 2 merges them into the following nested section.
- Chunk-level Precision@K has a low ceiling because each section is one chunk: a query with two labelled sections cannot exceed 0.4 at K=5.
- Fused RRF scores are sums of 1/(k + rank) terms: not similarities, not comparable with cosine or BM25 values, no threshold analysis.
- The fused list holds at most (semantic candidates + keyword candidates) distinct chunks; with a small candidate depth, metrics at large K see a shorter list rather than a deeper fetch (by design).
- RRF ignores score magnitudes: a strongly matched single-strategy chunk can rank below two weakly matched chunks the strategies agree on.
- Latency is the slower of the two concurrent strategies plus one hydration (measured on this machine; comparable only with runs on the same host).
