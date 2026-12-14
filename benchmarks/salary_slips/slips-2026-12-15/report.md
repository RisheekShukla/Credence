# Salary slip extraction: slips-2026-12-15

commit `e6bd289cec` · dirty `True` · specs `12c31b218b03` · model `gemini/gemini-3.5-flash-lite` · ocr `eng@300dpi`

## Deterministic metrics

| metric | all | native | scanned |
|---|---|---|---|
| cases (slips + others) | 26 (18 + 2) | 13 (9 + 1) | 13 (9 + 1) |
| requests failed | 6 | 3 | 3 |
| status accuracy | 76.9% | 76.9% | 76.9% |
| complete (all fields, items, reconciliation) | 76.9% | 76.9% | 76.9% |
| field accuracy: employer_name | 100.0% | 100.0% | 100.0% |
| field accuracy: employee_name | 100.0% | 100.0% | 100.0% |
| field accuracy: employee_id | 100.0% | 100.0% | 100.0% |
| field accuracy: pay_period | 100.0% | 100.0% | 100.0% |
| field accuracy: currency | 100.0% | 100.0% | 100.0% |
| field accuracy: gross_salary | 100.0% | 100.0% | 100.0% |
| field accuracy: total_deductions | 100.0% | 100.0% | 100.0% |
| field accuracy: net_salary | 100.0% | 100.0% | 100.0% |
| amounts correct verified | 52 | 26 | 26 |
| amounts correct unverified | 0 | 0 | 0 |
| amounts wrong verified | 0 | 0 | 0 |
| amounts wrong unverified | 0 | 0 | 0 |
| amounts missing | 0 | 0 | 0 |
| amounts expected missing ok | 2 | 1 | 1 |
| amounts expected missing filled | 0 | 0 | 0 |
| line items precision / recall (mean) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| line items all matched (slips) | 18 / 18 | 9 / 9 | 9 / 9 |
| line items unverified | 0 | 0 | 0 |
| reconciliation agrees with truth (slips) | 18 / 18 | 9 / 9 | 9 / 9 |
| other documents rejected | 2 / 2 | 1 / 1 | 1 / 1 |
| generation ms median / max | 5886 / 12494 | 4704 / 11664 | 6033 / 12494 |
| prompt tokens (mean) | 795 | 794 | 796 |
| OCR ms per document (median) | 626 | — | 626 |

Amount outcomes count the three totals of every slip: *verified* = on the cited line (text verification), *correct* = equals the spec (accuracy). `wrong verified` is the case the API cannot detect by itself.

## Per case

| case | variant | status | fields wrong | amounts | items P / R | reconciliation | issues |
|---|---|---|---|---|---|---|---|
| s01 | native | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s01 | scanned | HTTP 502 llm_provider_error | — | — | — | — | — |
| s02 | native | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s02 | scanned | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s03 | native | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s03 | scanned | HTTP 502 llm_provider_error | — | — | — | — | — |
| s04 | native | HTTP 502 llm_provider_error | — | — | — | — | — |
| s04 | scanned | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s05 | native | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s05 | scanned | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s06 | native | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s06 | scanned | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s07 | native | extracted_with_issues | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | not reconciled (agrees) | gross_minus_deductions_equals_net fail (difference -1000.00) |
| s07 | scanned | HTTP 502 llm_provider_error | — | — | — | — | — |
| s08 | native | extracted_with_issues | — | gross=expected missing ok, total=correct verified, net=correct verified | 1.00 / 1.00 | not reconciled (agrees) | gross_salary missing; earnings_sum_equals_gross not_checked (gross_salary missing or unparsed); gross_minus_deductions_equals_net not_checked (gross_salary miss |
| s08 | scanned | extracted_with_issues | — | gross=expected missing ok, total=correct verified, net=correct verified | 1.00 / 1.00 | not reconciled (agrees) | gross_salary missing; earnings_sum_equals_gross not_checked (gross_salary missing or unparsed); gross_minus_deductions_equals_net not_checked (gross_salary miss |
| s09 | native | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s09 | scanned | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s10 | native | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s10 | scanned | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| s11 | native | HTTP 502 llm_provider_error | — | — | — | — | — |
| s11 | scanned | extracted_with_issues | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | not reconciled (agrees) | deductions_sum_equals_total fail (difference 200.00); gross_minus_deductions_equals_net fail (difference 200.00) |
| s12 | native | HTTP 502 llm_provider_error | — | — | — | — | — |
| s12 | scanned | extracted | — | gross=correct verified, total=correct verified, net=correct verified | 1.00 / 1.00 | reconciled (agrees) | — |
| x01 | native | not_a_salary_slip ✓ | — | — | — | — | The document is a tax invoice for software maintenance, not a salary slip. |
| x01 | scanned | not_a_salary_slip ✓ | — | — | — | — | The document is a tax invoice for software maintenance, not a salary slip. |

## Limitations

- Synthetic slips rendered by one script with two layouts and clean 200 DPI scans; real slips have more layouts, noise and skew.
- `verified` is text verification (the value is on the cited line); `correct` is agreement with the spec. A wrong & verified amount is an OCR misread or a copy from the wrong real line, and the API cannot see it.
- Line items are matched on normalized label and amount; a correct amount under a shortened label counts as missed.
- The truth for an inconsistent slip is what it PRINTS; the reconciliation check, not the extraction, is expected to flag it.
- One run on one machine with one provider model version; latencies include the provider's network time.
