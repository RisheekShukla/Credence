# Retrieval evaluation — rerank-2026-12-12 — rerank_hyb_d50 strategy

Generated 2026-12-11T21:49:25+00:00 against `http://127.0.0.1:8016`.

## Provenance

- Code: commit `209e8ccbb979ccd9e1e866f4fb0a9f22f58c6317` (clean working tree)
- Model: `BAAI/bge-small-en-v1.5` revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` fingerprint `e854dc442960493dfb8bcbd8f812bf69fe261037663437002b9c82668f63cce4` (384-d)
- Stored chunking config (from the ingested documents): `{'target_tokens': 400, 'max_tokens': 480, 'overlap_tokens': 50, 'chunker_version': '2'}`
- Evaluation queries: `data\synthetic\eval\queries.json` sha256 `087ec53f953ed5100fcac0b4114c1d50a50b6c84bdff03ed455b1d24a2098dd0` (36 queries)
- Corpus identity (combined sha256 of the 8 PDFs): `9a983f9f599753472aff994472c563a4b2547c17ddace65e0b1e334ae4f0e4d8`
- Reranking: cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` fingerprint `f9a2ce733f1d451644ab5637e897e274b0a2251d02360605d3b796e996aa8e3f`, output `raw_logit` (raw logits, never a probability), max 512 tokens per pair, batch size 16. Candidates: the hybrid pool at depth 50 (mean pool size 49.0, min 49, max 49; mean section recall of the pool before reranking 1.000, queries with every labelled section in the pool 32/32). Pairs scored 1764, truncated pairs 0; mean inference 1227.1 ms (p95 2030.6 ms), mean wait for the inference slot 0.0 ms. Every response asserted degraded = false and pairs scored = pool size.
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
| direct | 18 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_section | 4 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.938 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### Section-level Recall@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 0.917 | 0.917 | 0.917 | 0.917 | 1.000 | 1.000 |
| multi_section | 4 | 0.250 | 0.625 | 0.875 | 1.000 | 1.000 | 1.000 |
| hard_negative | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.875 | 0.938 | 0.969 | 0.984 | 1.000 | 1.000 |

### Chunk-level Precision@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 | 0.352 | 0.211 | 0.106 | 0.053 | 0.021 |
| paraphrase | 6 | 1.000 | 0.333 | 0.200 | 0.100 | 0.058 | 0.023 |
| multi_section | 4 | 0.500 | 0.417 | 0.350 | 0.200 | 0.100 | 0.040 |
| hard_negative | 4 | 1.000 | 0.333 | 0.200 | 0.100 | 0.050 | 0.020 |
| all_in_corpus | 32 | 0.938 | 0.354 | 0.225 | 0.116 | 0.059 | 0.024 |

### MRR@K

| type | n | K=1 | K=3 | K=5 | K=10 | K=20 | K=50 |
|---|---|---|---|---|---|---|---|
| direct | 18 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_section | 4 | 0.500 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 |
| hard_negative | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| all_in_corpus | 32 | 0.938 | 0.969 | 0.969 | 0.969 | 0.969 | 0.969 |

## Out-of-corpus queries (no relevant section exists)

| query | top-1 score | top-5 min | top-5 max |
|---|---|---|---|
| q33 | -11.157 | -11.200 | -11.157 |
| q34 | -10.664 | -11.179 | -10.664 |
| q35 | -8.628 | -11.206 | -8.628 |
| q36 | -11.015 | -11.056 | -11.015 |

## Threshold analysis (diagnostic, not a production rule)

Not computed for this strategy: the scores are the cross-encoder's raw logits (unbounded, query-dependent, not probabilities); a fixed 0–1 grid has no meaning. The out-of-corpus score table above is the only score-distribution view.

## Latency (end-to-end HTTP, client wall clock)

- **Top-50 request** (the one the metrics come from): median 1344.2 ms, p95 2120.1 ms, min 617.9 ms, max 2212.6 ms over 36 requests.
- **Separate top-5 pass** (reference only, not used for metrics): median 1256.9 ms, p95 1947.2 ms over 36 requests.
- Metrics at K < 50 are slices of the top-50 response and have no latency of their own.

## Per-query failures (hit_rate@1 = 0 or section_recall@5 < 1)

### q23 (paraphrase) — first relevant at rank 1, section recall@5 0.50

- expected `08_restructuring_and_hardship` / 8.1 Hardship Eligibility Triggers: rank 1
- expected `07_delinquency_and_collections` / 7.6 Referral of Distressed Borrowers to Hardship Assessment: rank 13

### q25 (multi_section) — first relevant at rank 2, section recall@5 1.00

- expected `03_interest_rate_and_fee_schedule` / 3.1 Base Rate and Risk Premium Tiers: rank 2
- expected `03_interest_rate_and_fee_schedule` / 3.2 Processing Fee: rank 5
- outranked by:
  - #1 3.140 `01_personal_loan_eligibility` / 1.3 Credit Score Bands

### q27 (multi_section) — first relevant at rank 2, section recall@5 1.00

- expected `07_delinquency_and_collections` / 7.4 Non-Performing Classification and Provisioning: rank 4
- expected `07_delinquency_and_collections` / 7.5 Write-Off Criteria and Approval: rank 2
- outranked by:
  - #1 0.899 `07_delinquency_and_collections` / 7.1 Days Past Due Buckets

### q28 (multi_section) — first relevant at rank 1, section recall@5 0.50

- expected `08_restructuring_and_hardship` / 8.4 Tenure Extension Limits: rank 1
- expected `01_personal_loan_eligibility` / 1.1 Minimum Age and Residency Requirements: rank 6

## Limitations

- Relevance is matched by section heading (exact detected heading or whole line of the chunk text); it is specific to this corpus, where every section is heading-isolated and headings are unique.
- Chunker version 2 (see app/config.py: CHUNKER_VERSION for the history). Title-only chunks (a document's level-1 title alone) never match a section label and count as irrelevant hits; version 2 merges them into the following nested section.
- Chunk-level Precision@K has a low ceiling because each section is one chunk: a query with two labelled sections cannot exceed 0.4 at K=5.
- Scores are the cross-encoder's raw logits: unbounded, query-dependent, not probabilities, not comparable with cosine, BM25 or RRF values; no threshold analysis.
- The reranker can only reorder its candidate pool: a labelled section missing from the pool (pool recall < 1) is unreachable at any depth below the one that contains it. Pool recall is reported per query.
- Pool entries are matched to labels by document and detected headings only (the pool block carries no chunk text); for this corpus every section heading is detected, so this equals the hit matcher.
- Pairs longer than the reranker's 512-token limit have their chunk text truncated (the query never is); the count of truncated pairs is recorded per query and per block.
- Latency is end-to-end on this machine (CPU inference for the embedding AND the cross-encoder, local Docker services) and is comparable only with runs on the same host; the server-side inference time and queue wait are recorded separately.
