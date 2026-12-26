// Per-case demo state. Everything shown comes from API responses (or, when the user picks it, a
// labelled recorded response); nothing is synthesised client-side.
import { useCallback, useEffect, useRef, useState } from "react";
import { extractBankStatement, extractSalarySlip, getAssessment, matchSalaryCredit } from "../api/endpoints";
import type { Assessment, AgentReport, BankStatement, SalaryMatch, SalarySlip } from "../api/types";
import { loadCasePdf, loadRecorded, loadRecordedSlip, recordedAssessment, type DemoCase, type RecordedMeta } from "../data";
import { SHOWCASE } from "../mode";

export type Origin =
  | { kind: "recorded"; meta: RecordedMeta }
  | { kind: "live"; variant: string; file: string }
  | { kind: "upload"; file: string; /** object URL of the uploaded PDF, for the preview only */ preview?: string };

export type Async<T> =
  | { state: "idle" }
  | { state: "loading"; origin?: Origin; startedAt: number }
  | { state: "ready"; data: T; origin?: Origin; tookMs: number; at: number }
  | { state: "error"; error: unknown; origin?: Origin };

export interface Session {
  slip: Async<SalarySlip>;
  statement: Async<BankStatement>;
  match: Async<SalaryMatch> & { key?: string };
  quick: Async<AgentReport>;
  assessmentId: string | null;
  question: string;
  stage: Stage;
}

export type Stage = "documents" | "analysis" | "assessment" | "review";

export const DEFAULT_QUESTION = "Does the declared salary reach this account, and what does the lending policy require for salaried income?";

export const emptySession = (): Session => ({
  slip: { state: "idle" }, statement: { state: "idle" }, match: { state: "idle" }, quick: { state: "idle" },
  assessmentId: null, question: DEFAULT_QUESTION, stage: "documents",
});

export const ready = <T,>(a: Async<T>): T | null => (a.state === "ready" ? a.data : null);

/** Window for the salary-credit match: the case's own window, else the server defaults (5 / 15). */
export function windowOf(c: DemoCase | null) {
  return { days_before: c?.days_before ?? 5, days_after: c?.days_after ?? 15 };
}

const now = () => performance.now();

export function useSessions() {
  const [sessions, setSessions] = useState<Record<string, Session>>({});
  const sessionsRef = useRef(sessions);
  sessionsRef.current = sessions;
  // Automatic (deterministic) requests already sent, so a re-run effect never sends one twice.
  const inflight = useRef(new Set<string>());

  const get = useCallback((id: string) => sessionsRef.current[id] ?? emptySession(), []);
  const patch = useCallback((id: string, p: Partial<Session> | ((s: Session) => Partial<Session>)) => {
    setSessions((all) => {
      const cur = all[id] ?? emptySession();
      const next = typeof p === "function" ? p(cur) : p;
      return { ...all, [id]: { ...cur, ...next } };
    });
  }, []);

  /** Salary slip: a recorded benchmark response (no call) or a live extraction (one Gemini call). */
  const loadSlip = useCallback(async (id: string, how: Origin, blob?: Blob) => {
    const started = now();
    patch(id, { slip: { state: "loading", origin: how, startedAt: started }, match: { state: "idle" } });
    try {
      let data: SalarySlip;
      if (how.kind === "recorded") data = await loadRecordedSlip(how.meta);
      else data = await extractSalarySlip(blob ?? (await loadCasePdf(how.file)), how.file.split("/").pop() || "salary-slip.pdf");
      patch(id, { slip: { state: "ready", data, origin: how, tookMs: now() - started, at: Date.now() } });
    } catch (error) {
      patch(id, { slip: { state: "error", error, origin: how } });
    }
  }, [patch]);

  /** Bank statement: deterministic (no model call); live from the service, or its recorded response in the showcase build. */
  const loadStatement = useCallback(async (id: string, how: Origin, blob?: Blob) => {
    const started = now();
    patch(id, { statement: { state: "loading", origin: how, startedAt: started }, match: { state: "idle" } });
    try {
      const file = how.kind === "recorded" ? "" : how.file;
      const data = how.kind === "recorded"
        ? await loadRecorded<BankStatement>(how.meta)
        : await extractBankStatement(blob ?? (await loadCasePdf(file)), file.split("/").pop() || "bank-statement.pdf");
      patch(id, { statement: { state: "ready", data, origin: how, tookMs: now() - started, at: Date.now() } });
    } catch (error) {
      patch(id, { statement: { state: "error", error, origin: how } });
    }
  }, [patch]);

  const runMatch = useCallback(async (id: string, c: DemoCase | null) => {
    const s = get(id);
    const slip = ready(s.slip), statement = ready(s.statement);
    if (!slip || !statement) return;
    const key = matchKey(s);
    if (inflight.current.has(`match:${id}:${key}`)) return;
    inflight.current.add(`match:${id}:${key}`);
    const started = now();
    patch(id, { match: { state: "loading", startedAt: started, key } });
    try {
      if (SHOWCASE) {
        // No service: only the match recorded for this case's own recorded documents can be shown.
        const meta = c?.match_recorded;
        const recordedPair = s.slip.state === "ready" && s.slip.origin?.kind === "recorded" && s.statement.state === "ready" && s.statement.origin?.kind === "recorded";
        if (!meta || !recordedPair) throw new Error("No recorded match exists for this pair of documents.");
        const data = await loadRecorded<SalaryMatch>(meta);
        patch(id, { match: { state: "ready", data, origin: { kind: "recorded", meta }, tookMs: now() - started, at: Date.now(), key } });
        return;
      }
      const w = windowOf(c);
      const data = await matchSalaryCredit(slip, statement, w.days_before, w.days_after);
      patch(id, { match: { state: "ready", data, tookMs: now() - started, at: Date.now(), key } });
    } catch (error) {
      patch(id, { match: { state: "error", error, key } });
    }
  }, [get, patch]);

  /** Runs `fn` once per key for the lifetime of the page (used for automatic statement extraction). */
  const once = useCallback((key: string, fn: () => void) => {
    if (inflight.current.has(key)) return;
    inflight.current.add(key);
    fn();
  }, []);

  return { sessions, get, patch, loadSlip, loadStatement, runMatch, once };
}

/** Identifies the pair of documents a match result belongs to. */
export function matchKey(s: Session): string {
  return `${s.slip.state === "ready" ? s.slip.at : 0}:${s.statement.state === "ready" ? s.statement.at : 0}`;
}

export const OPEN_STATES = new Set(["queued", "running", "resuming"]);

/** Polls a saved assessment every 2 s while the background run is in progress.
 *  Showcase build: loads the recorded assessment with that id once (nothing to poll). */
export function useAssessment(id: string | null) {
  const [data, setData] = useState<Assessment | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [tick, setTick] = useState(0);
  const refresh = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    setData(null);
    setError(null);
  }, [id]);

  useEffect(() => {
    if (!id) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = async () => {
      try {
        let a: Assessment;
        if (SHOWCASE) {
          const meta = recordedAssessment(id);
          if (!meta) throw new Error("No recorded assessment has this id.");
          a = await loadRecorded<Assessment>(meta);
        } else a = await getAssessment(id);
        if (!live) return;
        setData(a);
        setError(null);
        if (!SHOWCASE && OPEN_STATES.has(a.status)) timer = setTimeout(load, 2000);
      } catch (e) {
        if (live) setError(e);
      }
    };
    load();
    return () => { live = false; if (timer) clearTimeout(timer); };
  }, [id, tick]);

  return { data, error, refresh, setData };
}
