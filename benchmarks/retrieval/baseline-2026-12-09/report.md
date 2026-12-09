# Retrieval evaluation baseline — baseline-2026-12-09

Generated 2026-12-09T07:25:14+00:00 against `http://127.0.0.1:8014`.

## Provenance

- Code: commit `29134f9063ac55e0ce522c58ed39798501429418` (clean working tree)
- Model: `BAAI/bge-small-en-v1.5` revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` fingerprint `e854dc442960493dfb8bcbd8f812bf69fe261037663437002b9c82668f63cce4` (384-d)
- Stored chunking config (from the ingested documents): `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50}`
- Evaluation queries: `data\synthetic\eval\queries.json` sha256 `087ec53f953ed5100fcac0b4114c1d50a50b6c84bdff03ed455b1d24a2098dd0` (36 queries)
- Corpus identity (combined sha256 of the 8 PDFs): `9a983f9f599753472aff994472c563a4b2547c17ddace65e0b1e334ae4f0e4d8`
- Isolation: every search filtered to the 8 corpus document ids; compatible_documents asserted = 8, incompatible = 0.
- K values [1, 3, 5, 10, 20, 50] sliced from one top-50 request per query; thresholds 0.0–1.0 step 0.01.

| Corpus file | sha256 | document_id | chunks |
|---|---|---|---|
| 01_personal_loan_eligibility.pdf | `1bc6042736b3b2bd…` | `65a62fdd-ee9d-4aae-bf0e-3cb195468ae2` | 7 |
| 02_income_verification_standards.pdf | `d1c913114a8c6ec3…` | `4e728ddd-d023-4418-b602-64e6476d0115` | 8 |
| 03_interest_rate_and_fee_schedule.pdf | `8b117e3ae0963e51…` | `0fcadf33-189e-4981-be3c-90c49c64be49` | 7 |
| 04_debt_burden_rules.pdf | `e4f0820c182bf25f…` | `43c3e1a6-48fc-4791-bc05-0c6179f3a69a` | 7 |
| 05_collateral_and_ltv_policy.pdf | `1ce54848e8acb712…` | `ad10ee4d-a97c-44ce-8607-410abe26a348` | 7 |
| 06_kyc_and_document_checklist.pdf | `6b559955a00f8a88…` | `788538f3-545d-4d44-9e81-d8ede4c929bd` | 7 |
| 07_delinquency_and_collections.pdf | `be53876ea01f33c1…` | `aba5c19c-c95d-41ed-8d8c-4faf7939d578` | 7 |
| 08_restructuring_and_hardship.pdf | `525129c32b97da67…` | `bdd116a7-f07a-4fdc-a7ce-2c096c0a7b90` | 7 |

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
| q33 | 0.572 | 0.512 | 0.572 |
| q34 | 0.532 | 0.476 | 0.532 |
| q35 | 0.519 | 0.472 | 0.519 |
| q36 | 0.413 | 0.391 | 0.413 |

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
| 0.40 | 1.00 | 1.00 | 1.00 | 0.00 | 0.97 | 1.00 | 0.90 |
| 0.45 | 1.00 | 0.75 | 1.00 | 0.00 | 0.97 | 1.00 | 0.75 |
| 0.50 | 1.00 | 0.75 | 1.00 | 0.00 | 0.97 | 1.00 | 0.45 |
| 0.55 | 1.00 | 0.25 | 1.00 | 0.00 | 0.97 | 0.98 | 0.05 |
| 0.60 | 1.00 | 0.00 | 1.00 | 0.00 | 0.97 | 0.90 | 0.00 |
| 0.65 | 1.00 | 0.00 | 1.00 | 0.00 | 0.95 | 0.60 | 0.00 |
| 0.70 | 0.84 | 0.00 | 0.81 | 0.19 | 0.78 | 0.24 | 0.00 |
| 0.75 | 0.72 | 0.00 | 0.72 | 0.28 | 0.69 | 0.03 | 0.00 |
| 0.80 | 0.47 | 0.00 | 0.47 | 0.53 | 0.42 | 0.00 | 0.00 |
| 0.85 | 0.09 | 0.00 | 0.09 | 0.91 | 0.08 | 0.00 | 0.00 |
| 0.90 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| 0.95 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |

The full 0.01-step grid is in `results.json`.

## Latency (end-to-end HTTP, client wall clock)

- **Top-50 request** (the one the metrics come from): median 30.4 ms, p95 56.5 ms, min 24.1 ms, max 71.3 ms over 36 requests.
- **Separate top-5 pass** (reference only, not used for metrics): median 25.2 ms, p95 31.5 ms over 36 requests.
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
  - #2 0.706 `07_delinquency_and_collections` / 7.1 Days Past Due Buckets

### q28 (multi_section) — first relevant at rank 1, section recall@5 0.50

- expected `08_restructuring_and_hardship` / 8.4 Tenure Extension Limits: rank 1
- expected `01_personal_loan_eligibility` / 1.1 Minimum Age and Residency Requirements: rank 8

## Limitations

- Relevance is matched by section heading (exact detected heading or whole line of the chunk text); it is specific to this corpus, where every section is heading-isolated and headings are unique.
- Title-only chunks (a document's level-1 title alone) never match a section label and therefore count as irrelevant hits. They are a known chunking artefact, deliberately not fixed before this baseline.
- Only four out-of-corpus queries: the false-acceptance side of the threshold analysis is statistically weak.
- Chunk-level Precision@K has a low ceiling because each section is one chunk: a query with two labelled sections cannot exceed 0.4 at K=5.
- Latency is measured on this machine (CPU inference, local Docker PostgreSQL) and is comparable only with runs on the same host.
- The threshold analysis uses ground-truth labels the production system does not have; it describes the score distribution, it is not a decision rule.
