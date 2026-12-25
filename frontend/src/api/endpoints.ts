// One function per existing endpoint. Paths are written literally so tests/test_frontend_contract.py
// can check every (method, path) against the service's OpenAPI schema.
import { call } from "./client";
import type { Assessment, AssessmentInput, AssessmentSummary, AgentReport, BankStatement, SalaryMatch, SalarySlip, ServiceStatus } from "./types";

const pdf = (file: Blob, name: string) => {
  const form = new FormData();
  form.append("file", file, name);
  return form;
};

export const getStatus = () => call<ServiceStatus>("GET", "/financial/status");

/** One Gemini call (plus OCR for scanned pages). */
export const extractSalarySlip = (file: Blob, name: string) => call<SalarySlip>("POST", "/financial/salary-slip/extract", pdf(file, name));

/** Deterministic: no model call. */
export const extractBankStatement = (file: Blob, name: string) => call<BankStatement>("POST", "/financial/bank-statement/extract", pdf(file, name));

/** Deterministic: no model call. Both extraction responses are sent back exactly as received. */
export const matchSalaryCredit = (salary_slip: SalarySlip, bank_statement: BankStatement, days_before: number, days_after: number) =>
  call<SalaryMatch>("POST", "/financial/salary-credit-match", { salary_slip, bank_statement, days_before, days_after });

/** Up to 6 Gemini calls; result shown once, not saved. */
export const runAgentOnce = (input: AssessmentInput) => call<AgentReport>("POST", "/agent/assess", input);

/** Saved assessment: runs in the background (up to 6 Gemini calls), then waits for a reviewer. */
export const createAssessment = (input: AssessmentInput) =>
  call<AssessmentSummary>("POST", "/agent/assessments", { ...input, synthetic_data: true });

export const listAssessments = () => call<{ assessments: AssessmentSummary[] }>("GET", "/agent/assessments");

export const getAssessment = (assessment_id: string) => call<Assessment>("GET", "/agent/assessments/{assessment_id}", undefined, { assessment_id });

/** release: no model call. revise: the agent writes a revised report (up to 3 more turns). Neither decides the loan. */
export const reviewAssessment = (assessment_id: string, body: { decision: "release" | "revise"; comment?: string; reviewer: string; expected_version: number }) =>
  call<Assessment>("POST", "/agent/assessments/{assessment_id}/review", body, { assessment_id });
