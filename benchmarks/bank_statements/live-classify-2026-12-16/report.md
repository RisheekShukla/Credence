# Bank statement extraction: live-classify-2026-12-16

commit `73181e8d91` · dirty `True` · specs `26b49a7a5ffa` · model `gemini/gemini-3.5-flash-lite` · ocr `eng@300dpi` · limits `{"max_pages":80,"max_ocr_pages":40,"read_batch_pages":10,"max_transactions":5000,"deadline_seconds":120.0,"deadline_soft":true,"max_fallback_pages":5,"classify_batch":40,"max_provider_calls":15,"max_output_tokens":4096}`

## Deterministic metrics

| metric | all | native |
|---|---|---|
| cases (statements + others) | 1 (1 + 0) | 1 (1 + 0) |
| requests failed | 0 | 0 |
| cases passed (every expectation met: transactions, coverage, reconciliation, no unfinished stage) | 100.0% (1 / 1) | 100.0% (1 / 1) |
| transactions expected / extracted ok / matched / spurious | 15 / 15 / 15 / 0 | 15 / 15 / 15 / 0 |
| transaction precision / recall (mean over statements) | 1.000 / 1.000 | 1.000 / 1.000 |
| description accuracy (matched, mean) | 100.0% | 100.0% |
| date accuracy (matched, mean) | 100.0% | 100.0% |
| fallback: new transactions accepted / parsed transactions extended | 0 / 0 | 0 / 0 |
| coverage agrees with the planted outcome | 1 / 1 | 1 / 1 |
| reconciliation agrees with the planted outcome | 1 / 1 | 1 / 1 |
| other documents rejected | 0 / 0 | 0 / 0 |
| classification accuracy over classified (graded) | 93.3% (15) | 93.3% (15) |
| provider calls | 1 | 1 |
| total ms median / max | 4644 / 4644 | 4644 / 4644 |
| OCR ms per document (median) | — | — |

Terminology. *Case passed* is about the evaluation: the response met every expectation of its spec. *Coverage completeness* is the API's own statement about the rows inside the detected tables (`complete`/`partial`) and is compared with the completeness the spec expects (a planted fault is EXPECTED to make it partial). *Matched* transactions equal a printed row on (date, debit, credit, printed balance); *spurious* = extracted ok but not printed as such (precision); *missed* = printed but not extracted (recall). A planted fault that OCR happens to repair (an unreadable glyph read as a digit) shows up as a spurious transaction plus a coverage/reconciliation disagreement on the scanned variant: the pipeline is right about the scan it was given, the scan no longer carries the fault.

## Per case

| case | variant | API status | passed | txns matched / expected (spurious) | P / R | desc | coverage (API vs expected) | reconciliation | unfinished |
|---|---|---|---|---|---|---|---|---|---|
| b01 | native | extracted | ✓ | 15 / 15 (0) | 1.00 / 1.00 | 100.0% | complete vs complete; unparsed 0, ambiguous 0 ✓ | running fail 0 nc 0, global pass vs pass ✓ | — |

## Limitations

- Synthetic statements rendered by one script (one bank layout family, two column layouts, clean 200 DPI scans); real statements vary far more in layout, fonts, noise and skew.
- Transactions are matched on (date, debit, credit, printed balance); a correct row with a wrongly read description still counts as matched and is reported through description accuracy.
- The truth for a planted fault is the outcome the spec expects (an unparsed row, an ambiguous transaction, a running failure); agreement means the pipeline reported the fault, not that it recovered the value.
- Coverage `complete` is agreement about the rows inside the detected tables; nothing here can prove that a statement lists every transaction of the account.
- Classification accuracy is measured over classified transactions only, against categories assigned by the fixture author; uncertain and unclassified are counted apart.
- One run on one machine; latencies include OCR and, with fallback or classification, the provider's network time.
