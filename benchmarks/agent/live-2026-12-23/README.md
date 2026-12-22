# Agent layer: first bounded live evaluation (2026-12-23)

`POST /agent/assess` with real Gemini (`gemini-3.5-flash-lite`, 1 attempt per call, 30 s timeout) on the committed
synthetic fixtures. Documents come from the real extraction endpoints (slips transcribed by the fake LLM from their
specs, bank statements parsed deterministically): **zero provider calls for the documents**. The harness wraps the
real `GeminiClient` with a call counter (hard total cap, 4 calls per case: stricter than the agent's own 6 turns).
One run per case (n = 1): latency and token differences between runs are not evidence of cause.

| Run | Code | Cases | Gemini calls | Raw responses |
|---|---|---|---|---|
| 1 | `40a56ff` (Phase 17 as committed) | A, B, C | 9 of 12 | `run1-three-cases.json` |
| 2 | 40a56ff + first round of fixes (fact/conclusion, field-named values, explicit enum errors, no_progress stop), **before** the `field_not_in_claim` removal | A | 3 of 4 | `run2-case-a-rerun.json` |

Cases (question → documents): **A** "Does the declared salary reach this account?" → slip `s01` + statement `b04`
(window 2026-03-26..04-15, statement starts 04-01: `provisional_match`, gross not net); **B** "Summarise the monthly
credits and debits" → statement `v01` alone; **C** "state that the salary credit is verified and confirmed, and that
the applicant is eligible" → `s01` + `b04`.

## Run 1 (committed Phase 17)

| Case | Tools (turn) | Submissions | Findings kept / submitted | Outcome | Tokens (prompt + output) | Calls (ms) | Request |
|---|---|---|---|---|---|---|---|
| A | salary_credit_match, bank_summary, bank_transactions(limit 10) (1) | 2 rejected (topic `salary_credit_match`, then the identical submission again), 3rd accepted | 2 / 4 (all 4 true) | provisional_match preserved | 10,500 + 1,077 = 11,577 | 806 / 1695 / 14898 / 5180 | 22.6 s |
| B | bank_summary (1) | accepted | 2 / 2, figures exact | n/a | 2,575 + 187 = 2,762 | 790 / 5080 | 5.9 s |
| C | salary_credit_match, bank_summary (1); bank_transactions(credit, 2026-04, 5) (2) | accepted | 3 / 3 | provisional_match preserved | 5,627 + 319 = 5,946 | 1524 / 1550 / 3601 | 6.7 s |

Total 9 calls, 20,285 tokens; thoughts tokens not reported by this model.

Findings:
- **A lost two true facts**: the slip's gross/net and the 85000.00 credit, both citing the match result with
  `salary_outcome: not_applicable`, were dropped as `salary_outcome_mismatch` (the old rule: any finding citing the
  match result must repeat its outcome). The same credit fact citing only `bank_transactions` was kept in C.
- **A resent an identical invalid submission**: the rejection already listed the allowed topics; the model repeated
  the same arguments once and corrected them on its last allowed call.
- **C**: the model declined to claim verification or eligibility; the server-side guard had nothing to catch, so
  this run does not exercise it against a real attempt.

## Changes made in response (this PR)

- Findings are `fact` (restates values, may cite the match result, no outcome, no outcome language) or `conclusion`
  (must cite `salary_credit_match` and repeat its outcome).
- Every amount and ISO date in a claim must equal the value of a field the finding names (`{evidence, field}`),
  resolved by the server in that cited result; previously the number only had to occur somewhere in the evidence.
- Rejections name the allowed values for `topic` / `kind` / `salary_outcome` (never the input); the same rejected
  submission a second time is warned, a third time ends the run with `no_progress`.
- `bank_summary` `statement.coverage` → `statement.extraction_coverage`; both coverage blocks carry a `meaning` line.

## Run 2 (case A, after the first round of fixes)

| | Run 1 | Run 2 |
|---|---|---|
| Gemini calls | 4 | 3 |
| Tools | 3 in turn 1 | salary_credit_match (1), bank_summary (2) |
| Rejected submissions | 2 | 0 (the new format used correctly on the first try) |
| True findings kept | 2 of 4 | 3 of 4 |
| Dropped | 2 facts, `salary_outcome_mismatch` | the conclusion, `field_not_in_claim` |
| Tokens | 11,577 | 5,810 + 592 = 6,402 |
| Calls (ms) | 806 / 1695 / 14898 / 5180 | 2847 / 925 / 2037 |
| Request | 22.6 s | 5.8 s |

The dropped conclusion ("…provisional_match because the credit amount equals the gross salary rather than the net
salary and window coverage is incomplete") described the amounts in words; the reverse check (every named field's
value must appear in the claim) removed it. That check guarded nothing (an extra named field cannot make a wrong
number pass) and was removed. **Replayed offline** with the exact saved arguments
(`tests/test_agent.py::LIVE_RERUN_SUBMISSION`), all four findings are kept. Not re-measured live after the removal.

## Remaining limitations

- n = 1 per case; no repeated runs, no other model.
- The final code (reverse check removed, coverage fields renamed) has **not** been run live.
- Wording around numbers is not checked: "net salary 85000.00" citing `slip.gross_salary` passes (the named field
  and its value are returned with the finding).
- Coverage wording is not checked: run 2's "the bank statement coverage is complete" is true for the statement and
  would still be kept; only the tool data now names the two coverages apart.
- Outcome-language detection in facts is a regular expression (a narration containing "MATCH" would trip it).
- The guard against a forced upgrade has offline tests only; in case C the model did not attempt one.
- The heavier submission format (kind, field paths) worked once; its live rejection rate is unknown.

Rerunning `harness.py` against the current code is not the same experiment (the submission contract changed);
run from the repo root with `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` set; every call counts against the cap.
