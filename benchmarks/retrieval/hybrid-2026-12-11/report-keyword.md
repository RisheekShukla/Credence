# Retrieval evaluation — hybrid-2026-12-11 — keyword strategy

Generated 2026-12-11T12:07:55+00:00 against `http://127.0.0.1:8016`.

## Provenance

- Code: commit `87ec75aa9acea7f02748c5933c26e96c5cc6a2f6` (clean working tree)
- Model: `BAAI/bge-small-en-v1.5` revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` fingerprint `e854dc442960493dfb8bcbd8f812bf69fe261037663437002b9c82668f63cce4` (384-d)
- Stored chunking config (from the ingested documents): `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}`
- Evaluation queries: `data\synthetic\eval\queries.json` sha256 `087ec53f953ed5100fcac0b4114c1d50a50b6c84bdff03ed455b1d24a2098dd0` (36 queries)
- Corpus identity (combined sha256 of the 8 PDFs): `9a983f9f599753472aff994472c563a4b2547c17ddace65e0b1e334ae4f0e4d8`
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
| direct | 18 | 0.944 | 0.944 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 0.500 | 0.500 | 0.500 | 0.667 | 0.833 | 1.000 |
| multi_section | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.812 | 0.875 | 0.906 | 0.938 | 0.969 | 1.000 |

### Section-level Recall@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.917 | 0.944 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 0.500 | 0.500 | 0.500 | 0.667 | 0.750 | 0.917 |
| multi_section | 4 | 0.500 | 0.625 | 0.875 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.734 | 0.828 | 0.891 | 0.938 | 0.953 | 0.984 |

### Chunk-level Precision@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.944 | 0.333 | 0.211 | 0.106 | 0.053 | 0.021 |
| paraphrase | 6 | 0.500 | 0.167 | 0.100 | 0.067 | 0.042 | 0.020 |
| multi_section | 4 | 1.000 | 0.417 | 0.350 | 0.200 | 0.100 | 0.040 |
| hard_negative | 4 | 0.500 | 0.333 | 0.200 | 0.100 | 0.050 | 0.020 |
| all_in_corpus | 32 | 0.812 | 0.312 | 0.206 | 0.109 | 0.056 | 0.023 |

### MRR@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.944 | 0.944 | 0.956 | 0.956 | 0.956 | 0.956 |
| paraphrase | 6 | 0.500 | 0.500 | 0.500 | 0.528 | 0.537 | 0.542 |
| multi_section | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 0.500 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 |
| all_in_corpus | 32 | 0.812 | 0.844 | 0.850 | 0.855 | 0.857 | 0.858 |

## Out-of-corpus queries (no relevant section exists)

| query | top-1 score | top-5 min | top-5 max |
|---|---|---|---|
| q33 | 6.677 | 3.821 | 6.677 |
| q34 | 4.705 | 2.526 | 4.705 |
| q35 | — | — | — |
| q36 | — | — | — |

## Threshold analysis (diagnostic, not a production rule)

Not computed for this strategy: BM25 scores are unbounded and depend on the corpus statistics, so a fixed 0–1 grid has no meaning. The out-of-corpus score table above is the only score-distribution view.

## Latency (end-to-end HTTP, client wall clock)

- **Top-50 request** (the one the metrics come from): median 41.9 ms, p95 97.3 ms, min 27.1 ms, max 151.6 ms over 36 requests.
- **Separate top-5 pass** (reference only, not used for metrics): median 30.9 ms, p95 81.1 ms over 36 requests.
- Metrics at K < 50 are slices of the top-50 response and have no latency of their own.

## Per-query failures (hit_rate@1 = 0 or section_recall@5 < 1)

### q09 (direct) — first relevant at rank 5, section recall@5 1.00

- expected `04_debt_burden_rules` / 4.1 Definition of the Fixed Obligation to Income Ratio: rank 5
- outranked by:
  - #1 8.090 `02_income_verification_standards` / 2.1 Purpose and Scope of Income Verification
  - #2 5.356 `04_debt_burden_rules` / 4.3 Maximum FOIR by Income Band
  - #3 5.206 `04_debt_burden_rules` / 4.2 Which Obligations Count Toward FOIR
  - #4 5.063 `04_debt_burden_rules` / 4.6 Interaction Between FOIR and Credit Score Band

### q19 (paraphrase) — first relevant at rank 6, section recall@5 0.00

- expected `02_income_verification_standards` / 2.3 Self-Employed Income Documentation: rank 6
- outranked by:
  - #1 6.650 `05_collateral_and_ltv_policy` / 5.4 Margin Calls on Share-Backed Loans
  - #2 6.308 `02_income_verification_standards` / 2.1 Purpose and Scope of Income Verification
  - #3 5.704 `01_personal_loan_eligibility` / 1.4 Minimum Net Monthly Income Thresholds
  - #4 5.704 `03_interest_rate_and_fee_schedule` / 3.5 Equated Monthly Instalment Calculation Method
  - #5 4.655 `02_income_verification_standards` / 2.7 Red Flags and Referral Triggers in Income Assessment

### q20 (paraphrase) — first relevant at rank 31, section recall@5 0.00

- expected `03_interest_rate_and_fee_schedule` / 3.4 Prepayment and Foreclosure Rules: rank 31
- outranked by:
  - #1 7.083 `07_delinquency_and_collections` / 7.5 Write-Off Criteria and Approval
  - #2 5.691 `01_personal_loan_eligibility` / 1.5 Exclusions and Ineligible Applicants
  - #3 3.309 `05_collateral_and_ltv_policy` / 5.3 Maximum Loan-to-Value by Asset Class
  - #4 3.309 `05_collateral_and_ltv_policy` / 5.4 Margin Calls on Share-Backed Loans
  - #5 3.224 `04_debt_burden_rules` / 4.6 Interaction Between FOIR and Credit Score Band
  - #6 2.796 `01_personal_loan_eligibility` / 1.2 Employment Tenure Rules
  - #7 2.782 `01_personal_loan_eligibility` / 1.1 Minimum Age and Residency Requirements
  - #8 2.624 `03_interest_rate_and_fee_schedule` / 3.1 Base Rate and Risk Premium Tiers
  - #9 2.588 `05_collateral_and_ltv_policy` / 5.5 Insurance of Collateral
  - #10 2.531 `04_debt_burden_rules` / 4.1 Definition of the Fixed Obligation to Income Ratio
  - #11 2.514 `01_personal_loan_eligibility` / 1.3 Credit Score Bands
  - #12 2.514 `05_collateral_and_ltv_policy` / 5.1 Eligible Collateral Classes
  - #13 2.514 `05_collateral_and_ltv_policy` / 5.6 Release of Collateral on Closure
  - #14 2.443 `04_debt_burden_rules` / 4.5 Obligations Being Closed with the New Loan
  - #15 2.443 `05_collateral_and_ltv_policy` / 5.2 Valuation Standards and Valuation Age
  - #16 2.376 `01_personal_loan_eligibility` / 1.4 Minimum Net Monthly Income Thresholds
  - #17 2.376 `01_personal_loan_eligibility` / 1.6 Guarantor Requirements for Band C Applicants
  - #18 2.313 `03_interest_rate_and_fee_schedule` / 3.6 Rate Change Notification for Floating Rate Loans
  - #19 2.052 `02_income_verification_standards` / 2.1 Purpose and Scope of Income Verification
  - #20 1.988 `07_delinquency_and_collections` / 7.1 Days Past Due Buckets
  - #21 1.419 `03_interest_rate_and_fee_schedule` / 3.5 Equated Monthly Instalment Calculation Method
  - #22 1.367 `08_restructuring_and_hardship` / 8.4 Tenure Extension Limits
  - #23 1.273 `08_restructuring_and_hardship` / 8.6 Reporting of Restructured Accounts
  - #24 1.260 `08_restructuring_and_hardship` / 8.2 Evidence Required for a Hardship Application
  - #25 1.192 `06_kyc_and_document_checklist` / 6.1 Acceptable Proof of Identity
  - #26 1.192 `07_delinquency_and_collections` / 7.6 Referral of Distressed Borrowers to Hardship Assessment
  - #27 1.135 `03_interest_rate_and_fee_schedule` / 3.2 Processing Fee
  - #28 1.124 `02_income_verification_standards` / 2.5 Pension and Annuity Income
  - #29 1.124 `06_kyc_and_document_checklist` / 6.5 Verification Method and Officer Certification
  - #30 1.093 `08_restructuring_and_hardship` / 8.1 Hardship Eligibility Triggers

### q23 (paraphrase) — first relevant at rank 19, section recall@5 0.00

- expected `08_restructuring_and_hardship` / 8.1 Hardship Eligibility Triggers: rank 19
- expected `07_delinquency_and_collections` / 7.6 Referral of Distressed Borrowers to Hardship Assessment: not in top 50
- outranked by:
  - #1 4.117 `01_personal_loan_eligibility` / 1.5 Exclusions and Ineligible Applicants
  - #2 4.044 `02_income_verification_standards` / 2.7 Red Flags and Referral Triggers in Income Assessment
  - #3 3.386 `06_kyc_and_document_checklist` / 6.5 Verification Method and Officer Certification
  - #4 3.287 `04_debt_burden_rules` / 4.5 Obligations Being Closed with the New Loan
  - #5 2.995 `05_collateral_and_ltv_policy` / 5.4 Margin Calls on Share-Backed Loans
  - #6 2.892 `02_income_verification_standards` / 2.1 Purpose and Scope of Income Verification
  - #7 1.590 `01_personal_loan_eligibility` / 1.2 Employment Tenure Rules
  - #8 1.522 `02_income_verification_standards` / 2.2 Salaried Income Documentation
  - #9 1.498 `08_restructuring_and_hardship` / 8.3 Moratorium Terms
  - #10 1.443 `08_restructuring_and_hardship` / 8.4 Tenure Extension Limits
  - #11 1.426 `06_kyc_and_document_checklist` / 6.4 Document Validity Periods for KYC
  - #12 1.224 `06_kyc_and_document_checklist` / 6.3 Photograph and Signature Requirements
  - #13 1.187 `02_income_verification_standards` / 2.5 Pension and Annuity Income
  - #14 1.152 `06_kyc_and_document_checklist` / 6.6 Re-KYC Triggers
  - #15 1.141 `08_restructuring_and_hardship` / 8.6 Reporting of Restructured Accounts
  - #16 1.141 `02_income_verification_standards` / 2.4 Rental Income Treatment
  - #17 1.130 `08_restructuring_and_hardship` / 8.2 Evidence Required for a Hardship Application
  - #18 1.049 `02_income_verification_standards` / 2.6 Document Validity and Look-Back Periods

### q28 (multi_section) — first relevant at rank 1, section recall@5 0.50

- expected `08_restructuring_and_hardship` / 8.4 Tenure Extension Limits: rank 1
- expected `01_personal_loan_eligibility` / 1.1 Minimum Age and Residency Requirements: rank 8

### q29 (hard_negative) — first relevant at rank 2, section recall@5 1.00

- expected `01_personal_loan_eligibility` / 1.4 Minimum Net Monthly Income Thresholds: rank 2
- outranked by:
  - #1 18.438 `02_income_verification_standards` / 2.3 Self-Employed Income Documentation

### q31 (hard_negative) — first relevant at rank 2, section recall@5 1.00

- expected `08_restructuring_and_hardship` / 8.5 Interest Rate Treatment Under Restructuring: rank 2
- outranked by:
  - #1 15.740 `03_interest_rate_and_fee_schedule` / 3.6 Rate Change Notification for Floating Rate Loans

## Limitations

- Relevance is matched by section heading (exact detected heading or whole line of the chunk text); it is specific to this corpus, where every section is heading-isolated and headings are unique.
- Chunker version 2 (see app/config.py: CHUNKER_VERSION for the history). Title-only chunks (a document's level-1 title alone) never match a section label and count as irrelevant hits; version 2 merges them into the following nested section.
- Chunk-level Precision@K has a low ceiling because each section is one chunk: a query with two labelled sections cannot exceed 0.4 at K=5.
- BM25 scores are unbounded and depend on the corpus statistics (IDF, average chunk length); no threshold analysis is computed and scores are not comparable with cosine similarities.
- The english analyzer stems and drops stop words but knows no synonyms: a paraphrase that shares no stem with the section text cannot match.
- The index was verified to hold exactly the corpus chunks; a larger index would change the statistics and therefore the scores (not necessarily the ranks).
- Latency is measured on this machine (local Docker Elasticsearch and PostgreSQL, no inference) and is comparable only with runs on the same host.
