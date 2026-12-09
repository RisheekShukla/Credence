# Retrieval evaluation baseline — title-merge-2026-12-09

Generated 2026-12-09T11:36:57+00:00 against `http://127.0.0.1:8016`.

## Provenance

- Code: commit `6ef9a1ad977668184e83a7ed475376a743812297` **with uncommitted changes**: benchmarks/retrieval/title-merge-2026-12-09/
- Model: `BAAI/bge-small-en-v1.5` revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` fingerprint `e854dc442960493dfb8bcbd8f812bf69fe261037663437002b9c82668f63cce4` (384-d)
- Stored chunking config (from the ingested documents): `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}`
- Evaluation queries: `data\synthetic\eval\queries.json` sha256 `087ec53f953ed5100fcac0b4114c1d50a50b6c84bdff03ed455b1d24a2098dd0` (36 queries)
- Corpus identity (combined sha256 of the 8 PDFs): `9a983f9f599753472aff994472c563a4b2547c17ddace65e0b1e334ae4f0e4d8`
- Isolation: every search filtered to the 8 corpus document ids; compatible_documents asserted = 8, incompatible = 0.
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
| direct | 18 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_section | 4 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.938 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Section-level Recall@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 0.917 | 0.917 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_section | 4 | 0.250 | 0.625 | 0.750 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.875 | 0.938 | 0.969 | 1.000 | 1.000 | 1.000 |

### Chunk-level Precision@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 | 0.352 | 0.211 | 0.106 | 0.053 | 0.021 |
| paraphrase | 6 | 1.000 | 0.333 | 0.233 | 0.117 | 0.058 | 0.023 |
| multi_section | 4 | 0.500 | 0.417 | 0.300 | 0.200 | 0.100 | 0.040 |
| hard_negative | 4 | 1.000 | 0.333 | 0.200 | 0.100 | 0.050 | 0.020 |
| all_in_corpus | 32 | 0.938 | 0.354 | 0.225 | 0.119 | 0.059 | 0.024 |

### MRR@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_section | 4 | 0.500 | 0.667 | 0.667 | 0.667 | 0.667 | 0.667 |
| hard_negative | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.938 | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 |

## Out-of-corpus queries (no relevant section exists)

| query | top-1 score | top-5 min | top-5 max |
|---|---|---|---|
| q33 | 0.572 | 0.508 | 0.572 |
| q34 | 0.524 | 0.476 | 0.524 |
| q35 | 0.509 | 0.472 | 0.509 |
| q36 | 0.399 | 0.383 | 0.399 |

## Threshold analysis (diagnostic, not a production rule)

Diagnostic only: uses ground-truth labels the production system does not have. In-corpus queries: 32 (without any relevant hit in the top 50: 0); out-of-corpus: 4. A hit is accepted when score ≥ t.

| t | in-corpus top-1 accepted | OOC top-1 accepted (false acceptance) | relevant evidence retained | relevant evidence lost | section recall@5 after filter | irrelevant in-corpus top-5 accepted | OOC top-5 accepted |
|---|---|---|---|---|---|---|---|
| 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.97 | 1.00 | 1.00 |
| 0.05 | 1.00 | 1.00 | 1.00 | 0.00 | 0.97 | 1.00 | 1.00 |
| 0.10 | 1.00 | 1.00 | 1.00 | 0.00 | 0.97 | 1.00 | 1.00 |
| 0.15 | 1.00 | 1.00 | 1.00 | 0.00 | 0.97 | 1.00 | 1.00 |
| 0.20 | 1.00 | 1.00 | 1.00 | 0.00 | 0.97 | 1.00 | 1.00 |
| 0.25 | 1.00 | 1.00 | 1.00 | 0.00 | 0.97 | 1.00 | 1.00 |
| 0.30 | 1.00 | 1.00 | 1.00 | 0.00 | 0.97 | 1.00 | 1.00 |
| 0.35 | 1.00 | 1.00 | 1.00 | 0.00 | 0.97 | 1.00 | 1.00 |
| 0.40 | 1.00 | 0.75 | 1.00 | 0.00 | 0.97 | 1.00 | 0.75 |
| 0.45 | 1.00 | 0.75 | 1.00 | 0.00 | 0.97 | 1.00 | 0.75 |
| 0.50 | 1.00 | 0.75 | 1.00 | 0.00 | 0.97 | 1.00 | 0.40 |
| 0.55 | 1.00 | 0.25 | 1.00 | 0.00 | 0.97 | 0.98 | 0.05 |
| 0.60 | 1.00 | 0.00 | 1.00 | 0.00 | 0.97 | 0.90 | 0.00 |
| 0.65 | 1.00 | 0.00 | 1.00 | 0.00 | 0.95 | 0.56 | 0.00 |
| 0.70 | 0.84 | 0.00 | 0.81 | 0.19 | 0.78 | 0.22 | 0.00 |
| 0.75 | 0.72 | 0.00 | 0.72 | 0.28 | 0.69 | 0.03 | 0.00 |
| 0.80 | 0.44 | 0.00 | 0.44 | 0.56 | 0.39 | 0.00 | 0.00 |
| 0.85 | 0.09 | 0.00 | 0.09 | 0.91 | 0.08 | 0.00 | 0.00 |
| 0.90 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| 0.95 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |

The full 0.01-step grid is in `results.json`.

## Latency (end-to-end HTTP, client wall clock)

- **Top-50 request** (the one the metrics come from): median 30.8 ms, p95 69.2 ms, min 25.8 ms, max 148.3 ms over 36 requests.
- **Separate top-5 pass** (reference only, not used for metrics): median 25.5 ms, p95 60.7 ms over 36 requests.
- Metrics at K < 50 are slices of the top-50 response and have no latency of their own.

## Per-query failures (hit_rate@1 = 0 or section_recall@5 < 1)

### q25 (multi_section) — first relevant at rank 3, section recall@5 1.00

- expected `03_interest_rate_and_fee_schedule` / 3.1 Base Rate and Risk Premium Tiers: rank 5
- expected `03_interest_rate_and_fee_schedule` / 3.2 Processing Fee: rank 3
- outranked by:
  - #1 0.719 `01_personal_loan_eligibility` / 1.3 Credit Score Bands
  - #2 0.719 `01_personal_loan_eligibility` / 1.6 Guarantor Requirements for Band C Applicants

### q27 (multi_section) — first relevant at rank 3, section recall@5 0.50

- expected `07_delinquency_and_collections` / 7.4 Non-Performing Classification and Provisioning: rank 6
- expected `07_delinquency_and_collections` / 7.5 Write-Off Criteria and Approval: rank 3
- outranked by:
  - #1 0.744 `04_debt_burden_rules` / 4.5 Obligations Being Closed with the New Loan
  - #2 0.705 `07_delinquency_and_collections` / 7.1 Days Past Due Buckets

### q28 (multi_section) — first relevant at rank 1, section recall@5 0.50

- expected `08_restructuring_and_hardship` / 8.4 Tenure Extension Limits: rank 1
- expected `01_personal_loan_eligibility` / 1.1 Minimum Age and Residency Requirements: rank 7

## Limitations

- Relevance is matched by section heading (exact detected heading or whole line of the chunk text); it is specific to this corpus, where every section is heading-isolated and headings are unique.
- Chunker version 2 (see app/config.py: CHUNKER_VERSION for the history). Title-only chunks (a document's level-1 title alone) never match a section label and count as irrelevant hits; version 2 merges them into the following nested section.
- Only four out-of-corpus queries: the false-acceptance side of the threshold analysis is statistically weak.
- Chunk-level Precision@K has a low ceiling because each section is one chunk: a query with two labelled sections cannot exceed 0.4 at K=5.
- Latency is measured on this machine (CPU inference, local Docker PostgreSQL) and is comparable only with runs on the same host.
- The threshold analysis uses ground-truth labels the production system does not have; it describes the score distribution, it is not a decision rule.
