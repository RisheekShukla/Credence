# Agent layer: live runs of the LangGraph orchestrator (2026-12-24)

`POST /agent/assess` with `AGENT_ORCHESTRATOR=langgraph` (asserted by the harness) and real Gemini
(`gemini-3.5-flash-lite`, 1 attempt per call, 30 s timeout, no retries). Code: `09e032a` plus the uncommitted
Phase 18 orchestration (run 1), plus server-side provider-error logging (run 2). Case A of
`../live-2026-12-23` (slip `s01` + statement `b04`, "Does the declared salary reach this account?"). The documents
come from the real extraction endpoints with the fake LLM: **zero provider calls for the documents**. One run each
(n = 1): latency and token differences are not evidence of cause.

`harness.py OUT.json CAP` wraps the real `GeminiClient` with a call counter (hard cap) and captures the
`credence.llm` WARNING lines into `server_log`. Run 1 used an earlier copy of the same harness with cap 4 and no log
capture. The records hold no system prompt, no messages sent, no API key and no provider error text; model text is
cut to 300 characters (both files were checked for the key and the system prompt before saving).

| Run | Cap | Calls | Turns | Outcome | Findings kept / submitted | Tokens (prompt + output) | Calls (ms) | Request |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 3 | 3 | `incomplete`, `provider_error` (`llm_provider_error`) at turn 3 | 0 / 0 (never submitted) | 3,558 + 22 | 2986 / 514 / 29920 (failed) | 33.5 s |
| 2 | 6 (= agent budget) | 4 | 4 | `completed` | 2 / 4 | 9,084 + 1,049 = 10,133 | 1718 / 968 / 2176 / 1908 | 6.9 s |

Both runs: turn 1 `salary_credit_match` → evidence `T1` (`provisional_match`: window starts 2026-03-26 before the
statement's 2026-04-01, credit 85000.00 equals the gross not the net 72500.00), turn 2 `bank_summary` → `T2`; both
tools ran without errors (2 of 8 data calls). The deterministic match block in the response equals `T1` in both runs,
including the failed one. Evidence ids, trace and limit counters agree with each other.

## Run 1: provider failure, cause not recorded

The third call failed after 29.9 s (timeout 30 s) and was reported as `llm_provider_error`, not `llm_timeout`. At
the time, neither the API (fixed sentence) nor the server logs recorded the HTTP status or exception class, so the
cause is undetermined: a Gemini 5xx near the deadline, or a client-side timeout raised under an exception class the
adapter does not recognise as a timeout. The agent stopped correctly (`incomplete`, no findings invented, HTTP 200).
**Follow-up implemented**: every failed provider call now logs one structured WARNING line (see run 2 and
`tests/test_llm_gemini_logging.py`). The error mapping and the no-retry policy are unchanged.

## Run 2: completed within the six-turn budget

- Turn 3: `submit_findings` rejected as malformed: the model's argument key was `"open_questions` (a stray leading
  quote inside the key), so the strict schema refused it (`Extra inputs are not permitted`). Turn 4 resubmitted the
  four findings correctly **without the two open questions**, which were lost.
- Kept: F1 conclusion (`provisional_match`, cites T1, outcome repeated) and F2 fact (gross 85000.00 / net 72500.00
  resolved from `slip.gross_salary` / `slip.net_salary`).
- Dropped as `outcome_in_fact`:
  - "The **matched** transaction on 2026-04-01 has a credit amount of 85000.00 …": a true fact. Its values pass
    the field check (`match.credit`, `match.date`); the word "matched" (the tool's own field name) tripped the
    outcome-language expression. **False positive.**
  - "The **matching** window starts on 2026-03-26 and ends on 2026-04-15 … 2026-03-26 to 2026-03-31 are not covered":
    also tripped by "matching", but it would have been dropped anyway as `unsupported_value` (2026-03-31 is not the
    value of a named field; it appears only inside a reason string).
- `server_log` is empty: no provider call failed in this run.

## Issues (not fixed here)

1. Outcome-language detection in facts flags descriptive uses of "match"/"matching", the tool's own vocabulary
   (already listed as a limitation on 2026-12-23; now observed live, one true fact lost).
2. A malformed submission's open questions are lost when the model resubmits without them; the rejection message
   names the offending key as the model sent it (a field name, not a value).
3. One provider failure ends the assessment (no retries, by design for now). Run 1's cause remains unknown.
4. n = 1 per configuration; the manual orchestrator was not run live on the same day.
