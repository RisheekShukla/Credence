"""Financial document intelligence (Phase 14): a pipeline separate from the
policy RAG pipeline. Salary slips only in this milestone.

Modules: ocr (page words, native or OCR, under the global PyMuPDF lock),
layout (pure row reconstruction), normalize (amounts, currencies, periods),
salary_slip (schema, prompt, model-output parsing and source verification),
reconcile (Decimal checks that report and never correct), schemas and api
(the stateless endpoint), eval (accuracy against synthetic ground truth)."""
