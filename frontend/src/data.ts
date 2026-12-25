// Typed access to the files scripts/prepare.mjs generates from committed artefacts.
import casesFile from "./generated/cases.json";
import benchmarksFile from "./generated/benchmarks.json";
import type { SalarySlip } from "./api/types";

export interface RecordedMeta { variant: string; source: string; label: string; commit: string; recorded_at: string; model: string | null; url: string }

export interface DemoCase {
  id: string;
  title: string;
  slip: { id: string; files: { native: string; scanned?: string }; recorded: RecordedMeta | null };
  statement: { id: string; files: { native: string; scanned?: string } };
  days_before: number | null;
  days_after: number | null;
  /** The fixture's own expectation from cases.json (ground truth of the synthetic data), shown for comparison only. */
  expected_outcome: string | null;
}

export const CASES_SOURCE: string = casesFile.source;
export const CASES: DemoCase[] = casesFile.cases as DemoCase[];
export const BENCHMARKS = benchmarksFile;

/** A real extraction response recorded by the committed salary-slip benchmark run (HTTP 200). */
export async function loadRecordedSlip(meta: RecordedMeta): Promise<SalarySlip> {
  const r = await fetch(meta.url);
  if (!r.ok) throw new Error(`Recorded response ${meta.url} is missing (run npm run prepare-data).`);
  const data = (await r.json()) as { body: SalarySlip };
  return data.body;
}

export async function loadCasePdf(url: string): Promise<Blob> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Case file ${url} is missing (run npm run prepare-data).`);
  return r.blob();
}
