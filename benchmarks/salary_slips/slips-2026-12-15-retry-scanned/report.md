# Salary slip extraction: slips-2026-12-15-retry-scanned

commit `e6bd289cec` · dirty `True` · specs `12c31b218b03` · model `gemini/gemini-3.5-flash-lite` · ocr `eng@300dpi`

## Deterministic metrics

| metric | all | scanned |
|---|---|---|
| cases (slips + others) | 1 (1 + 0) | 1 (1 + 0) |
| requests failed | 0 | 0 |
| status accuracy | 100.0% | 100.0% |
| complete (all fields, items, reconciliation) | 100.0% | 100.0% |
| field accuracy: employer_name | 100.0% | 100.0% |
| field accuracy: employee_name | 100.0% | 100.0% |
| field accuracy: employee_id | 100.0% | 100.0% |
| field accuracy: pay_period | 100.0% | 100.0% |
| field accuracy: currency | 100.0% | 100.0% |
| field accuracy: gross_salary | 100.0% | 100.0% |
| field accuracy: total_deductions | 100.0% | 100.0% |
| field accuracy: net_salary | 100.0% | 100.0% |
| amounts correct verified | 3 | 3 |
| amounts correct unverified | 0 | 0 |
| amounts wrong verified | 0 | 0 |
| amounts wrong unverified | 0 | 0 |
| amounts missing | 0 | 0 |
| amounts expected missing ok | 0 | 0 |
| amounts expected missing filled | 0 | 0 |
| line items precision / recall (mean) | 1.000 / 1.000 | 1.000 / 1.000 |
| line items all matched (slips) | 1 / 1 | 1 / 1 |
| line items unverified | 0 | 0 |
| reconciliation agrees with truth (slips) | 1 / 1 | 1 / 1 |
| other documents rejected | 0 / 0 | 0 / 0 |
| generation ms median / max | 9126 / 9126 | 9126 / 9126 |
| prompt tokens (mean) | 816 | 816 |
| OCR ms per document (median) | 694 | 694 |

Amount outcomes count the three totals of every slip: *verified* = on the cited line (text verification), *correct* = equals the spec (accuracy). `wrong verified` is the case the API cannot detect by itself.

## Per case

| case | variant | status | fields wrong | amounts | items P / R | reconciliation | issues |
|---|---|---|---|---|---|---|---|
| s01 | scanned | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |

## Limitations

- Synthetic slips rendered by one script with two layouts and clean 200 DPI scans; real slips have more layouts, noise and skew.
- `verified` is text verification (the value is on the cited line); `correct` is agreement with the spec. A wrong & verified amount is an OCR misread or a copy from the wrong real line, and the API cannot see it.
- Line items are matched on normalized label and amount; a correct amount under a shortened label counts as missed.
- The truth for an inconsistent slip is what it PRINTS; the reconciliation check, not the extraction, is expected to flag it.
- One run on one machine with one provider model version; latencies include the provider's network time.
