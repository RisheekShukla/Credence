// Display formatting only. Amounts are decimal strings from the API and are never used for arithmetic here.

const GROUPING: Record<string, string> = { INR: "en-IN" };

/** "85000.00" -> "85,000.00" (Indian grouping for INR). Non-numeric input is returned unchanged. */
export function amount(value: string | null | undefined, currency?: string | null): string {
  if (value === null || value === undefined || value === "") return "—";
  const m = /^(-?)(\d+)(?:\.(\d+))?$/.exec(value.trim());
  if (!m) return value;
  const [, sign, whole, frac] = m;
  const locale = (currency && GROUPING[currency]) || "en-US";
  const grouped = new Intl.NumberFormat(locale, { maximumFractionDigits: 0, useGrouping: true }).format(BigInt(whole));
  return `${sign}${grouped}${frac !== undefined ? "." + frac : ""}`;
}

export function money(value: string | null | undefined, currency?: string | null): string {
  const a = amount(value, currency);
  if (a === "—" || !currency) return a;
  const symbol = currency === "INR" ? "₹" : currency === "USD" ? "$" : currency === "EUR" ? "€" : `${currency} `;
  return a.startsWith("-") ? `-${symbol}${a.slice(1)}` : `${symbol}${a}`;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "2026-03-02" -> "2 Mar 2026"; "2026-03" -> "Mar 2026". */
export function date(iso: string | null | undefined): string {
  if (!iso) return "—";
  const m = /^(\d{4})-(\d{2})(?:-(\d{2}))?/.exec(iso);
  if (!m) return iso;
  const month = MONTHS[Number(m[2]) - 1] || m[2];
  return m[3] ? `${Number(m[3])} ${month} ${m[1]}` : `${month} ${m[1]}`;
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function ms(v: number | null | undefined): string {
  if (typeof v !== "number") return "—";
  return v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`;
}

export const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;

/** snake_case / codes -> "Sentence case". */
export function humanize(code: string | null | undefined): string {
  if (!code) return "—";
  const s = code.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export type Tone = "good" | "warn" | "bad" | "info" | "neutral" | "violet";

const GOOD = new Set(["released", "extracted", "pass", "matched", "completed", "complete", "ok", "accepted", "same", "verified", "found_in_source"]);
const WARN = new Set(["awaiting_review", "extracted_with_issues", "provisional_match", "matched_with_discrepancy", "partial", "ambiguous", "incomplete",
  "not_checked", "inconclusive", "not_checkable", "turn_limit", "deadline", "no_progress", "resuming", "different", "unverified", "not_verified"]);
const BAD = new Set(["fail", "failed", "not_found", "provider_error", "error", "rejected", "refused", "not_a_salary_slip", "missing"]);
const INFO = new Set(["queued", "running"]);

export function toneOf(value: string | null | undefined): Tone {
  const v = String(value);
  if (GOOD.has(v)) return "good";
  if (WARN.has(v)) return "warn";
  if (BAD.has(v)) return "bad";
  if (INFO.has(v)) return "info";
  return "neutral";
}
