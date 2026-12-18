# Bank statement extraction: deterministic-2026-12-16

commit `c23b18dfda` · dirty `True` · specs `26b49a7a5ffa` · model `none (deterministic run)` · ocr `eng@300dpi` · limits `{"max_pages":80,"max_ocr_pages":40,"read_batch_pages":10,"max_transactions":5000,"deadline_seconds":120.0,"deadline_soft":true,"max_fallback_pages":5,"classify_batch":40,"max_provider_calls":15,"max_output_tokens":4096}`

## Deterministic metrics

| metric | all | native | scanned |
|---|---|---|---|
| cases (statements + others) | 23 (21 + 2) | 12 (11 + 1) | 11 (10 + 1) |
| requests failed | 0 | 0 | 0 |
| cases passed (every expectation met: transactions, coverage, reconciliation, no unfinished stage) | 82.6% (19 / 23) | 100.0% (12 / 12) | 63.6% (7 / 11) |
| transactions expected / extracted ok / matched / spurious | 1662 / 1663 / 1662 / 1 | 1581 / 1581 / 1581 / 0 | 81 / 82 / 81 / 1 |
| transaction precision / recall (mean over statements) | 0.992 / 1.000 | 1.000 / 1.000 | 0.983 / 1.000 |
| description accuracy (matched, mean) | 98.5% | 100.0% | 96.9% |
| date accuracy (matched, mean) | 100.0% | 100.0% | 100.0% |
| fallback: new transactions accepted / parsed transactions extended | 0 / 0 | 0 / 0 | 0 / 0 |
| coverage agrees with the planted outcome | 20 / 21 | 11 / 11 | 9 / 10 |
| reconciliation agrees with the planted outcome | 20 / 21 | 11 / 11 | 9 / 10 |
| other documents rejected | 2 / 2 | 1 / 1 | 1 / 1 |
| classification accuracy over classified (graded) | not requested | not requested | not requested |
| provider calls | 0 | 0 | 0 |
| total ms median / max | 565 / 2972 | 12 / 649 | 897 / 2972 |
| OCR ms per document (median) | 902 | — | 902 |

Terminology. *Case passed* is about the evaluation: the response met every expectation of its spec. *Coverage completeness* is the API's own statement about the rows inside the detected tables (`complete`/`partial`) and is compared with the completeness the spec expects (a planted fault is EXPECTED to make it partial). *Matched* transactions equal a printed row on (date, debit, credit, printed balance); *spurious* = extracted ok but not printed as such (precision); *missed* = printed but not extracted (recall). A planted fault that OCR happens to repair (an unreadable glyph read as a digit) shows up as a spurious transaction plus a coverage/reconciliation disagreement on the scanned variant: the pipeline is right about the scan it was given, the scan no longer carries the fault.

## Per case

| case | variant | API status | passed | txns matched / expected (spurious) | P / R | desc | coverage (API vs expected) | reconciliation | unfinished |
|---|---|---|---|---|---|---|---|---|---|
| b01 | native | extracted | ✓ | 15 / 15 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b01 | scanned | extracted | ✗ | 15 / 15 (0) | 1.00 / 1.00 | 93.3% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b02 | native | extracted | ✓ | 6 / 6 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b02 | scanned | extracted | ✓ | 6 / 6 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b03 | native | extracted | ✓ | 22 / 22 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b03 | scanned | extracted | ✗ | 22 / 22 (0) | 1.00 / 1.00 | 95.5% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b04 | native | extracted_with_issues | ✓ | 8 / 8 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 2 nc 0, global pass vs pass ✓ | — |
| b04 | scanned | extracted_with_issues | ✓ | 8 / 8 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 2 nc 0, global pass vs pass ✓ | — |
| b05 | native | extracted_with_issues | ✓ | 5 / 5 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 1, global not_checked vs not_checked ✓ | — |
| b05 | scanned | extracted_with_issues | ✓ | 5 / 5 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 1, global not_checked vs not_checked ✓ | — |
| b06 | native | extracted_with_issues | ✓ | 5 / 5 (0) | 1.00 / 1.00 | 100.0% | partial vs partial; unparsed 0, ambiguous 1 ✓ | running fail 0 nc 2, global not_checked vs not_checked ✓ | — |
| b06 | scanned | extracted | ✗ | 5 / 5 (1) | 0.83 / 1.00 | 100.0% | complete vs partial; unparsed 0, ambiguous 0 ✗ | running fail 0 nc 0, global pass vs not_checked ✗ | — |
| | | | | spurious: 2026-02-08 10250.00  bal 96750.00 | | | | | |
| b07 | native | extracted | ✓ | 5 / 5 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b07 | scanned | extracted | ✗ | 5 / 5 (0) | 1.00 / 1.00 | 80.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b08 | native | extracted | ✓ | 6 / 6 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b08 | scanned | extracted | ✓ | 6 / 6 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b09 | native | extracted | ✓ | 1500 / 1500 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |
| b10 | native | extracted_with_issues | ✓ | 5 / 5 (0) | 1.00 / 1.00 | 100.0% | partial vs partial; unparsed 1, ambiguous 0 ✓ | running fail 0 nc 1, global not_checked vs not_checked ✓ | — |
| b10 | scanned | extracted_with_issues | ✓ | 5 / 5 (0) | 1.00 / 1.00 | 100.0% | partial vs partial; unparsed 1, ambiguous 0 ✓ | running fail 0 nc 1, global not_checked vs not_checked ✓ | — |
| b11 | native | extracted_with_issues | ✓ | 4 / 4 (0) | 1.00 / 1.00 | 100.0% | partial vs partial; unparsed 1, ambiguous 0 ✓ | running fail 0 nc 1, global not_checked vs not_checked ✓ | — |
| b11 | scanned | extracted_with_issues | ✓ | 4 / 4 (0) | 1.00 / 1.00 | 100.0% | partial vs partial; unparsed 1, ambiguous 0 ✓ | running fail 0 nc 1, global not_checked vs not_checked ✓ | — |
| o01 | native | not_a_bank_statement | ✓ | — | — | — | — | — | — |
| o01 | scanned | not_a_bank_statement | ✓ | — | — | — | — | — | — |

## Limitations

- Synthetic statements rendered by one script (one bank layout family, two column layouts, clean 200 DPI scans); real statements vary far more in layout, fonts, noise and skew.
- Transactions are matched on (date, debit, credit, printed balance); a correct row with a wrongly read description still counts as matched and is reported through description accuracy.
- The truth for a planted fault is the outcome the spec expects (an unparsed row, an ambiguous transaction, a running failure); agreement means the pipeline reported the fault, not that it recovered the value.
- Coverage `complete` is agreement about the rows inside the detected tables; nothing here can prove that a statement lists every transaction of the account.
- Classification accuracy is measured over classified transactions only, against categories assigned by the fixture author; uncertain and unclassified are counted apart.
- One run on one machine; latencies include OCR and, with fallback or classification, the provider's network time.
