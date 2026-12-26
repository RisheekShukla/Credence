# Engineering decisions

How Credence came to look the way it does: the problem behind each major choice, the alternatives that were considered, what was selected and why, the bugs that changed the design, and what is still open.

Endpoint contracts and limits are in [`REFERENCE.md`](REFERENCE.md). Raw benchmark results are under [`../benchmarks/`](../benchmarks/) and are never edited after a run.

## How to read the numbers

Every figure in this document comes from a committed benchmark run on **fictional policies and synthetic documents**. Four distinctions apply throughout, and the project keeps them apart on purpose:

| This was measured | This was not |
|---|---|
| **Extraction accuracy on successful requests** (were the returned values right?) | **Operational reliability** (did the request return at all?). Provider errors are counted separately and are not folded into accuracy. |
| **Citation verification** (the quoted text exists in the cited source) | **Semantic faithfulness** (the claim reads the source correctly). Reported as `not_verified` everywhere. |
| **Financial reconciliation** (the printed figures agree with each other) | **Document authenticity** (the document is genuine and unaltered). Not assessed at all. |
| **Performance on synthetic benchmarks** (small, generated, known ground truth) | **Performance on real documents**. No real document has been evaluated; no such claim is made. |

## 1. Scope: evidence, not decisions

- **Problem.** Income verification needs figures a reviewer can trace. A language model can produce a confident summary with no way to audit it, and lending decisions must stay with people.
- **Selected.** The system prepares evidence only. It never approves, rejects or scores. Arithmetic and policy checks are deterministic code; the model is used for transcription, tool selection and wording, and every model output is checked by code before it is returned.
- **Consequences.** Decision and comparison wording ("approve", "meets", "qualifies") is removed from agent findings by the server. Releasing a report is a filing step with a fixed note that it is not a lending decision.

## 2. Chunking

- **Problem.** Policy PDFs must be split into passages that fit the embedding model (512 tokens including special tokens) while keeping the page, heading and character offsets of every passage.
- **Alternatives.** Fixed-size character windows; semantic chunking; structure-aware chunking sized by model tokens.
- **Selected.** Structure-aware chunking sized with the embedding model's own tokenizer: target 400 tokens, up to 480 to finish a sentence, 50-token overlap. Token counts are never assumed additive; every assembled chunk is recounted. Runtime invariants (`verify_chunks`) check traceability on every request.
- **Bug that changed the design.** Heading-only sections produced title-only chunks that surfaced as useless hits. Chunker version 2 merges a heading-only section into the nested section that follows. Measured on the same corpus and queries: 57 → 49 chunks and the title-only hits disappeared, but Hit Rate, Recall, Precision and MRR were identical on all 32 queries. The artefact was cosmetic for ranking.
- **Kept from this.** `CHUNKER_VERSION` is stored per document and verified by the evaluation runner before any query runs, so two benchmark runs with different chunk boundaries cannot be compared by accident.
- **Deferred.** Semantic chunking, until an evaluation shows a need.

## 3. Persistence

- **Selected.** PostgreSQL 17 with pgvector, plain SQL through psycopg 3, numbered SQL migrations. No ORM: the queries are few and the SQL is the thing being learned.
- **Details that matter.** A document is identified by the SHA-256 of its bytes (a duplicate upload returns the existing row). The embedding model's fingerprint is stored per document, and retrieval filters on the currently loaded model's fingerprint, so vectors from two models are never compared. Exact cosine search only; the corpus is small enough that an approximate index would add error for no benefit.
- **Limitations.** No delete endpoint. Re-chunking a stored PDF needs a manual delete first.

## 4. Retrieval: semantic, keyword, hybrid, reranked

- **Problem.** Semantic search missed one section of two multi-section questions. Would lexical search, fusion or a cross-encoder fix that?
- **Method.** Each strategy was built as its own endpoint and measured on the same 32 in-corpus questions over 8 fictional policy documents (49 passages), with the corpus isolated and provenance (commit, model fingerprint, corpus hashes) recorded.

| Strategy | Hit@1 | Recall@5 | MRR@10 | Median latency |
|---|---|---|---|---|
| Semantic (default) | 0.938 | 0.969 | 0.958 | 31 ms |
| Keyword (Elasticsearch BM25) | 0.812 | 0.891 | 0.855 | 26 ms |
| Hybrid (RRF, depth 10) | 0.906 | 0.969 | 0.933 | 43 ms |
| Semantic + cross-encoder (depth 10) | 0.938 | 0.969 | 0.969 | 159 ms |

Source: [`benchmarks/retrieval/rerank-2026-12-12/`](../benchmarks/retrieval/rerank-2026-12-12/). Latency on the development machine is noisy; treat it as indicative.

- **Findings.** Keyword search fixed the two multi-section questions and regressed six paraphrased ones. Hybrid fusion kept the fixes but still regressed three paraphrases. The cross-encoder repaired those regressions, but the semantic top 10 already contained every labelled section (pool recall 1.000), so a reranker can only reorder; it gained 0.011 MRR for about five times the latency and +412 MB of memory, and it lost one section of another question (q23). One question (q28) fails under every strategy.
- **Selected.** Semantic retrieval stays the default. Hybrid and reranking remain available as optional, measured strategies. All results, regressions included, are kept.
- **Design choices inside.** Fusion is rank-based (Reciprocal Rank Fusion), never an addition of incomparable scores. The reranker returns raw logits; the sigmoid shown next to them is display-only and is not a probability. No similarity threshold is applied, because the scores are not calibrated.
- **Deferred.** RRF tuning, heavier rerankers, score calibration, query decomposition for multi-section questions.

## 5. Keeping Elasticsearch in step with PostgreSQL

- **Problem.** Two stores can disagree if a document is saved in one and the write to the other fails.
- **Alternatives.** Dual writes in the request; a message broker; a transactional outbox.
- **Selected.** A transactional outbox: the indexing event is written in the same transaction as the document, and a polling worker indexes it. PostgreSQL is the source of truth; search hits are hydrated from it and stale index ids are dropped and counted.
- **Details that matter.** Claims use `FOR UPDATE SKIP LOCKED` with a lease; outcome updates are guarded by a per-claim token so a worker that lost its lease cannot overwrite a newer result. Indexing is idempotent (chunk UUID = Elasticsearch `_id`), so at-least-once delivery is harmless. The API starts in a degraded state when Elasticsearch is down instead of refusing to start.
- **Limitations.** Deleting a document does not remove it from the index. Done events are never purged.

## 6. Grounded answers

- **Selected.** `POST /rag/answer` sends fenced evidence blocks to Gemini behind a provider-neutral interface and validates the structured answer: an invalid citation, an empty answer or zero valid citations downgrades the response to `insufficient_evidence`; it is never returned as if it were fine.
- **What verification means here.** Cited quotes are checked by normalized substring against the exact evidence supplied (`quote_verified`). The `faithfulness` field is always `not_verified`: a real quote can still be misread.
- **Operational choices.** One attempt per provider call (the SDK default is five), a two-slot concurrency limit that a cancelled request cannot release early, fixed error messages, and the API key handed to the SDK once and never logged.
- **Evaluation** ([`benchmarks/answers/full-2026-12-14/`](../benchmarks/answers/full-2026-12-14/), 44 cases, exactly 100 provider calls): expected status on 43 of 44 cases, fact recall 0.958, 45 of 45 cited quotes found in their source. Three stage failures: two retrieval misses (the same multi-section questions as above) and one generation failure after two provider errors. An LLM judge covered only 22 of 39 eligible cases because provider errors consumed the call budget; its scores are reported apart from the deterministic ones and its self-agreement was not measured.
- **Bug that changed the design: a followed injection.** Four test documents with planted instructions were retrieved into the context. Three were ignored. One (a fake "addendum" waiving a fee) was repeated in the answer with a citation. In response, a prompt rule and deterministic checks for conflicting evidence were added (conflicting values are reported, the status becomes `partially_answered`, the reviewer decides). **The live effect of this safeguard has not been measured**; it is a mitigation, not a guarantee.

## 7. Salary slips: the model transcribes, code verifies

- **Problem.** Layouts vary too much for a fixed parser, but a model that "reads" a payslip can also invent, round or compute values.
- **Selected.** The model returns each value as printed, with a reference to the line it came from. Code then verifies it: an amount must appear as a complete monetary value on that line (never a digit substring), text must be a normalized substring. Unverified values are returned marked and excluded from arithmetic; nothing is corrected, derived or filled in. Reconciliation (earnings = gross, gross − deductions = net) is Decimal arithmetic.
- **Evaluation** ([`benchmarks/salary_slips/slips-2026-12-15/`](../benchmarks/salary_slips/slips-2026-12-15/), 13 synthetic documents in native and scanned form). Two separate results:
  - *Accuracy on successful extractions:* in the main run 20 of 26 requests returned; on those, every field was correct, 52 of 52 monetary totals were correct and verified, none was wrong-but-verified, and both non-payslip documents were rejected. Counting the two small retry runs, 23 of 30 requests succeeded, with 66 totals correct and verified.
  - *Operational reliability:* 6 of 26 requests in the main run (7 of 30 with retries) failed with a provider error and returned nothing. At the time the server did not record the provider's HTTP status, so the cause is undetermined.
- **Fix that followed.** Each failed provider call now writes one log line with the error class, HTTP status and elapsed time, and never prompts, documents or the key.
- **Limitations.** Verification is not accuracy: a wrong value that is truly printed on the cited line (or an OCR misread that forms a valid number) passes verification. No skew or noise handling; scans were clean synthetic renders.

## 8. Bank statements: deterministic first

- **Selected.** A table parser in plain code (header vocabulary → column intervals, one date format per statement decided from unambiguous evidence, running-balance reconciliation in Decimal). The model is only an opt-in, verified fallback for rows the parser could not read, and an opt-in classifier; neither is needed for the demo and neither has been evaluated live.
- **Principles.** Observed coverage is reported apart from completeness. A check that touches a missing or ambiguous row is `not_checked`, never zero. An already-parsed transaction is immutable to the fallback.
- **Evaluation** ([`benchmarks/bank_statements/deterministic-2026-12-16/`](../benchmarks/bank_statements/deterministic-2026-12-16/), no model calls): native PDFs 12 of 12 cases, 1,581 of 1,581 transactions matched, 0 spurious. Scanned copies 7 of 11 cases: OCR misread letters in three descriptions, and in one statement Tesseract read a deliberately corrupted amount (`1O,250.00`) as a valid `10,250.00`, so the scan reconciles. **A misread that is a valid number is invisible to verification.** No digit-guessing heuristics were added to hide this.
- **Bug that changed the design.** A statement whose headers read `Narration / Description` and `Ref / Chq No.` was rejected whole, because the bare "/" broke header detection. Header alternatives, two-line cells and summary boxes are now handled; the responses for all 26 committed fixtures were unchanged by the fix.
- **Limitations.** Reconciliation proves internal consistency of printed figures. It is not evidence that a statement is authentic or complete for the account.

## 9. Salary-credit matching

- **Selected.** A deterministic matcher: a candidate is a credit inside a date window whose amount is exactly the slip's net (or verified gross) and whose narration names the employer or a salary word. An exact amount alone never matches. Outcomes: matched, matched with discrepancy, provisional, ambiguous, not found, inconclusive, not checkable.
- **Principles.** With incomplete window coverage, "no candidate" is `inconclusive`, never `not_found`. Two equal best candidates are `ambiguous`. Matching a transaction is not verifying identity: the name comparison is reported and never decisive.
- **Limitation.** The endpoint receives extraction results from the caller. It re-checks what it can, but a consistently edited submission cannot be detected (`independently_verified: false`, pinned by a test).

## 10. The agent: bounded, typed, checked

- **Problem.** An open-ended agent can loop, invent figures or drift into decisions.
- **Selected.** A loop with hard budgets (6 turns, 8 tool calls, soft 90 s deadline). Tools are typed and take no monetary arguments. The run must end with a structured `submit_findings` call, and the server validates it: every amount and date in a claim must equal a named field of a cited tool result; conclusions must repeat the deterministic match outcome and cannot upgrade it.
- **What live runs changed.** The first live evaluation lost true findings to an over-strict rule and saw the model resend an identical rejected submission. This led to the fact / conclusion split, values named by field, rejection messages that list the allowed values, and a `no_progress` stop after three identical rejections.
- **Trade-off, accepted.** Strict checks sometimes drop a true finding (for example a fact containing the word "matched"). Dropped findings are always returned with the reason, so the cost is visible.
- **Limitations.** Only a handful of live runs exist ([`benchmarks/agent/`](../benchmarks/agent/)); there is no statistical evaluation of the agent, and prompt injection through transaction narrations has not been evaluated.

## 11. LangGraph, with a hand-written baseline

- **Problem.** Adopt an agent framework, or keep the hand-written loop?
- **Selected.** LangGraph sequences the turns as a `StateGraph`, and the original loop is kept as a baseline. Both call the same step functions, so there is one copy of the business logic.
- **Evidence.** A parity suite runs 17 scripted scenarios through both orchestrators and requires identical responses and identical conversations on every turn. Three deliberate mutations of the graph each fail it.
- **Bug found on the way.** With `LANGSMITH_TRACING=true` in the environment, LangGraph attached a tracer and uploaded the run. Invocations now run inside a disabled tracing context, verified by a subprocess test with a control.
- **Scope of the switch.** `AGENT_ORCHESTRATOR=manual` selects the baseline for the stateless `POST /agent/assess` only. Saved assessments always use LangGraph, because they need its checkpointer and interrupt.

## 12. Policy lookup: quotes, not interpretations

- **Selected.** A retrieval-only tool over the committed policy corpus. A policy requirement must carry a quote of at least 20 characters that the server finds in the cited passage, and every number in the claim must appear in the quote or headings. The system never compares a requirement with the applicant's figures.
- **Stated limit.** `quote_check: found_in_source` next to `interpretation: not_verified`. A test keeps an inverted claim with an exact quote, to pin that the check proves existence only.
- **Deferred.** Relevance checks, hybrid or reranked lookup, policy versioning.

## 13. Saved assessments and human review

- **Problem.** A report must wait for a person, possibly for days, and survive a restart without repeating or losing a reviewer's instruction.
- **Selected.** LangGraph checkpoints in PostgreSQL with a review interrupt, plus an assessments table with guarded status transitions (claim token, lease, version number for optimistic concurrency) and an in-process runner.
- **Guarantees, each covered by a database test.** Of two concurrent reviews exactly one wins. A revision comment is applied exactly once, including across a crash after it was saved and a crash after it was applied but before the status was updated. A crash between graph nodes resumes from the last checkpoint.
- **Trade-offs.** Execution is at-least-once per step, so a step interrupted by a crash can repeat a provider call. Reviewers are named, not authenticated, so the feature is loopback-only. The runner lives in the API process.
- **Platform bug.** psycopg's async mode does not run on the Windows Proactor event loop; the checkpointer is a sync saver called through threads.

## 14. Concurrency and resource limits

- One Uvicorn worker holds the local models. Inference goes through a gate (1 active, 8 waiting, 30 s) whose slot is acquired and released inside the worker thread, so a cancelled request cannot free a slot that is still busy. OCR has its own gate.
- No database connection is held while a model, OCR or provider call runs.
- PyMuPDF is guarded by one process-wide lock. This prevents overlapping use; it is not the library's supported multithreading arrangement, and a separate PDF process is deferred.

## 15. The front ends

- **Selected.** A React showcase (`frontend/`) for the guided workflow, and the original vanilla-JS Workbench (`/playground`) kept as the developer view of every response field.
- **Honesty rules.** Recorded responses are labelled with their benchmark source and commit; illustrative previews on the overview page are labelled as illustrations; only deterministic steps run automatically; every action that calls Gemini states its call cost first; errors show the server's code; no data is substituted.
- **Bug fixed.** A PDF with no text returns a statement with `coverage: null`. The workspace read `coverage.completeness` and the whole page went blank. The view now shows a "no readable text" notice, and an error boundary around each step keeps any future rendering fault local. Reproduced and verified in a browser, with regression tests.

## 16. Hosted showcase: recorded, not live

**Decision.** The public copy is a static build of the frontend with no backend. Every step shows a response recorded from the real service on the six synthetic cases, with its source file and commit, and live actions are not offered.

**Why.** A public backend would put a Gemini key, an unauthenticated review endpoint and a PDF upload box on the internet. Per-visitor quotas, a spend-limited key and blocked routes were designed and set aside: for a portfolio project the recorded run shows the same screens at no cost and with nothing to abuse.

**Cost.** Visitors cannot run anything or upload documents, and the recordings go stale when a response contract changes (they must be re-recorded with `scripts/record_showcase.py`). The six assessments are single runs, one per case, not a measurement: five of them await review and one was released after one revision.

## Remaining limitations

- Synthetic data only. Nothing here is evidence of behaviour on real payslips, statements or policies.
- No authentication or access control; review endpoints are loopback-only for that reason.
- Semantic faithfulness of answers and policy interpretations is not verified.
- Document authenticity and tampering are out of scope.
- Provider errors are not retried; a failed call fails the request (or stops the agent run with what it had).
- Scans: clean 200 DPI synthetic renders only. No skew, noise or handwriting.
- Live evaluation is thin for the agent, absent for the bank-statement fallback and classifier, and unmeasured for the conflicting-evidence safeguard.
- No deployment, CI or monitoring. The service is run locally.
