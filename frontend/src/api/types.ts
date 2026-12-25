// Shapes of the existing FastAPI responses, limited to the fields this frontend reads.
// The server's own Pydantic models are the source of truth; responses are passed back to the
// server unchanged (salary-credit match, agent), so they are typed as these interfaces plus the rest.

export type Decimal = string; // amounts arrive as decimal strings ("85000.00") and are never computed here

export interface ServiceStatus {
  llm_configured: boolean;
  llm_provider: string | null;
  llm_model: string | null;
  ocr: { available: boolean; language?: string; dpi?: number };
}

export interface SourceLine { page: number; line: number; ref: string; text: string }

export interface SlipField {
  value: string | null;
  normalized: string | null;
  source: SourceLine | null;
  verified: boolean | null;
  issue: string | null;
  missing: boolean;
}

export interface LineItem {
  kind: string; label: string; amount: string; normalized: Decimal | null;
  source: SourceLine | null; label_verified: boolean; amount_verified: boolean; issue: string | null;
}

export interface Check { name: string; result: string; computed?: Decimal | null; reported?: Decimal | null; difference?: Decimal | null; reason?: string | null }

export interface DocumentInfo { pages: number; pages_native: number; pages_ocr: number; ocr_ms_total?: number }

export interface Generation {
  provider?: string; model?: string; finish_reason?: string; latency_ms?: number;
  usage?: { prompt_tokens?: number; output_tokens?: number; total_tokens?: number };
}

export interface SalarySlip {
  filename: string;
  status: string; // extracted | extracted_with_issues | not_a_salary_slip | no_text
  document_type: string | null;
  document_type_reason: string | null;
  document: DocumentInfo;
  fields: Record<string, SlipField>;
  earnings: LineItem[];
  deductions: LineItem[];
  reconciliation: { reconciled: boolean; checks: Check[]; note?: string } | null;
  missing_fields: string[];
  issues: unknown[];
  generation: Generation | null;
  timings_ms: Record<string, number> | null;
  [key: string]: unknown;
}

export interface Transaction {
  index: number; page: number; lines: string[]; date: string | null; date_raw: string | null;
  description: string; debit: Decimal | null; credit: Decimal | null; balance: Decimal | null;
  direction: string | null; status: string; issue: string | null;
}

export interface MonthTotals { transactions: number; credits: number; debits: number; total_credits: Decimal; total_debits: Decimal; net: Decimal }

export interface BankStatement {
  filename: string;
  status: string; // extracted | extracted_with_issues | partial | not_a_bank_statement | no_text
  unfinished: { stage: string; detail: string }[];
  document: DocumentInfo;
  layout: string | null;
  date_format: string | null;
  period: { start: string | null; end: string | null } | null;
  currency: string | null;
  fields: Record<string, { value: string | null; ref: string | null } | null>;
  transactions: Transaction[];
  /** null when the document was not read as a statement (status not_a_bank_statement or no_text). */
  coverage: {
    pages_read: number; transactions_ok: number; transactions_ambiguous: number;
    unparsed_rows: unknown[]; suspected_skipped_rows: number; completeness: string; reasons: string[]; note: string;
  } | null;
  reconciliation: {
    consistent: boolean; note: string;
    global_check: { result: string; opening: Decimal | null; total_credits: Decimal | null; total_debits: Decimal | null; computed_closing: Decimal | null; reported_closing: Decimal | null; difference: Decimal | null; reason: string | null };
    running: { checked: number; passed: number; failed: unknown[]; not_checked: unknown[] } | null;
    page_transitions: { checked: number; passed: number; failed: unknown[]; not_checked: unknown[] } | null;
  } | null;
  aggregates: {
    basis: MonthTotals;
    by_month: Record<string, MonthTotals>;
    largest_credit: { index: number; amount: Decimal; description: string } | null;
    largest_debit: { index: number; amount: Decimal; description: string } | null;
    note: string;
  } | null;
  timings_ms: Record<string, number> | null;
  [key: string]: unknown;
}

export interface SalaryMatch {
  outcome: string; // matched | matched_with_discrepancy | provisional_match | ambiguous | not_found | inconclusive | not_checkable
  reasons: string[];
  window: { start: string | null; end: string | null; anchor: string | null; days_before: number; days_after: number } | null;
  window_coverage: { status: string; statement_start: string | null; statement_end: string | null; period_source: string | null; reasons: string[] } | null;
  salary_slip: { employer_name: string | null; pay_period: string | null; net_salary: Decimal | null; gross_salary: Decimal | null; currency: string | null } | null;
  match: {
    transaction: number; date: string | null; description: string; credit: Decimal; amount_kind: string;
    employer_evidence: string; salary_keyword: boolean; period_label: string | null;
    balance_continuity: string; balance_continuity_detail: string | null; lines: string[]; discrepancies: string[];
  } | null;
  candidates: { transaction: number; date: string | null; credit: Decimal; description: string }[];
  amount_only_credits: { transaction: number; date: string | null; credit: Decimal; description: string }[];
  submission_checks: { name: string; result: string; detail: string | null }[];
  identity: { verified: boolean; name_comparison: string; employee_name: string | null; account_holder: string | null; note: string } | null;
  reviewer_flags: string[];
  provenance: { independently_verified: boolean; note: string } | null;
  note: string | null;
  [key: string]: unknown;
}

export interface FindingValue { evidence: string; field: string; value: unknown }

export interface Finding {
  id: string;
  kind: "fact" | "conclusion" | "requirement";
  topic: string;
  claim: string;
  evidence: string[];
  values?: FindingValue[];
  salary_outcome?: string | null;
  quote?: string | null;
  quote_check?: string | null;
  interpretation?: string | null;
  source?: { evidence: string; document?: { filename?: string } | null; section?: string | null; pages?: { start: number; end: number } | null } | null;
}

export interface Evidence { id: string; tool: string; args: Record<string, unknown>; result: Record<string, unknown> }

export interface TraceStep { turn: number; kind: "model" | "tool" | "submit" | "notice" | string; detail: Record<string, unknown> }

export interface AgentReport {
  status: string;
  stopped_reason: string;
  error_code: string | null;
  findings: Finding[];
  dropped_findings: { reason: string; claim: string; evidence: string[] }[];
  open_questions: string[];
  salary_credit_match: SalaryMatch | null;
  evidence: Evidence[];
  trace: TraceStep[];
  verification: { findings_submitted?: number; policy_available?: boolean; submit_rejections?: string[]; requirements_kept?: number };
  limits: { turns_used?: number; max_turns?: number; tool_calls_used?: number; max_tool_calls?: number; tool_calls_refused?: number; policy_lookups_used?: number; max_policy_lookups?: number };
  usage: { prompt_tokens?: number; output_tokens?: number };
  model: string | null;
  elapsed_ms: number | null;
  provenance: { note?: string } | null;
  note: string | null;
  [key: string]: unknown;
}

export type AssessmentStatus = "queued" | "running" | "awaiting_review" | "resuming" | "released" | "failed";

export interface AssessmentReview {
  report_version: number; decision: "release" | "revise"; comment: string | null; reviewer: string; created_at: string; applied_at: string | null;
}

export interface AssessmentSummary {
  assessment_id: string; status: AssessmentStatus; version: number; report_version: number | null; revisions: number;
  attempts: number; error_code: string | null; created_at: string; updated_at: string; released_at: string | null; expires_at: string;
}

export interface Assessment extends AssessmentSummary {
  max_revisions: number;
  report: AgentReport | null;
  reviews: AssessmentReview[];
  note: string | null;
}

export interface AssessmentInput {
  question: string;
  salary_slip?: SalarySlip;
  bank_statement?: BankStatement;
  days_before: number;
  days_after: number;
}
