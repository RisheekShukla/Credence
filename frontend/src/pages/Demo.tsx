import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import type { AssessmentInput, ServiceStatus } from "../api/types";
import { CASES, CASES_SOURCE, type DemoCase } from "../data";
import { SlipCard, StatementCard } from "../demo/Documents";
import { MatchPanel, StatementOverview } from "../demo/Analysis";
import { AssessmentStage, ReviewStage } from "../demo/Assessment";
import { matchKey, ready, useAssessment, useSessions, windowOf, type Async, type Session, type Stage } from "../demo/session";
import { Badge, Icon } from "../ui/components";
import { humanize } from "../ui/format";

const CUSTOM = "custom";

const STAGES: { key: Stage; title: string; sub: string }[] = [
  { key: "documents", title: "Documents", sub: "Extract and verify" },
  { key: "analysis", title: "Analysis", sub: "Reconcile and match" },
  { key: "assessment", title: "Assessment", sub: "Agent with policy" },
  { key: "review", title: "Review", sub: "Release or revise" },
];

const originOf = (a: Async<unknown>) => (a.state === "idle" ? undefined : a.origin);

function sentence(s: string) { return s.charAt(0).toUpperCase() + s.slice(1); }

function caseProgress(s: Session | undefined) {
  if (!s) return [false, false, false, false];
  return [s.slip.state === "ready", s.statement.state === "ready", s.match.state === "ready", Boolean(s.assessmentId)];
}

export default function Demo({ service, offline }: { service: ServiceStatus | null; offline: boolean }) {
  const [params, setParams] = useSearchParams();
  const activeId = params.get("case") || CASES[0]?.id || CUSTOM;
  const c: DemoCase | null = CASES.find((x) => x.id === activeId) ?? null;
  const { sessions, get, patch, loadSlip, loadStatement, runMatch, once } = useSessions();
  const s = sessions[activeId] ?? get(activeId);
  const [viewId, setViewId] = useState<string | null>(null);
  useEffect(() => setViewId(null), [activeId, s.assessmentId]);
  const focusId = viewId ?? s.assessmentId;
  const { data: assessment, error: assessmentError, refresh, setData } = useAssessment(focusId);

  // Deterministic steps run on their own (no model call): statement extraction when a case opens ...
  useEffect(() => {
    if (!c || offline) return;
    const id = c.id, file = c.statement.files.native;
    if (get(id).statement.state === "idle") once(`statement:${id}`, () => loadStatement(id, { kind: "live", variant: "native", file }));
  }, [c, offline, get, loadStatement, once]);
  // ... and the salary-credit match whenever both documents are ready.
  useEffect(() => {
    if (s.slip.state !== "ready" || s.statement.state !== "ready") return;
    if (s.match.state === "loading" || s.match.key === matchKey(s)) return;
    runMatch(activeId, c);
  }, [s, activeId, c, runMatch]);

  const slip = ready(s.slip), statement = ready(s.statement);
  const input: AssessmentInput | null = useMemo(() => (slip || statement ? {
    question: s.question, ...(slip ? { salary_slip: slip } : {}), ...(statement ? { bank_statement: statement } : {}), ...windowOf(c),
  } : null), [slip, statement, s.question, c]);

  const done: Record<Stage, boolean> = {
    documents: Boolean(slip || statement),
    analysis: s.match.state === "ready",
    assessment: Boolean(s.assessmentId && assessment?.report),
    review: assessment?.status === "released",
  };
  const setStage = (stage: Stage) => { patch(activeId, { stage }); window.scrollTo({ top: 0, behavior: "smooth" }); };
  const pick = (id: string) => setParams({ case: id }, { replace: false });
  const upload = (kind: "slip" | "statement") => (f: File) => {
    const how = { kind: "upload" as const, file: f.name };
    if (kind === "slip") loadSlip(activeId, how, f); else loadStatement(activeId, how, f);
  };

  const waiting = !slip && !statement ? "Extract the documents first." : !slip ? "Add the salary slip to match its salary against the statement." : !statement ? "Add the bank statement to match the salary credit." : null;

  return (
    <div className="container">
      <div className="workspace">
        <aside className="rail">
          <h2>Synthetic cases</h2>
          {CASES.map((x) => {
            const prog = caseProgress(sessions[x.id]);
            return (
              <button key={x.id} className={`case${x.id === activeId ? " active" : ""}`} onClick={() => pick(x.id)}>
                <div className="top"><span className="id">Case {x.id.toUpperCase()}</span>{x.expected_outcome && <Badge tone="outline">{humanize(x.expected_outcome)}</Badge>}</div>
                <p>{sentence(x.title)}</p>
                <div className="progress">{prog.map((on, i) => <i key={i} className={on ? "on" : ""} />)}</div>
              </button>
            );
          })}
          <button className={`case${activeId === CUSTOM ? " active" : ""}`} onClick={() => pick(CUSTOM)}>
            <div className="top"><span className="id">Your documents</span><Badge tone="outline">Upload</Badge></div>
            <p>Upload your own synthetic salary slip and bank statement PDFs.</p>
          </button>
          <p className="xsmall faint" style={{ margin: "14px 4px 0" }}>Cases from <span className="mono">{CASES_SOURCE}</span>. The badge is the fixture's expected match outcome.</p>
        </aside>

        <section>
          <div className="workspace-head">
            <div className="eyebrow">{c ? `Case ${c.id.toUpperCase()}` : "Your documents"}</div>
            <h1 style={{ marginTop: 6 }}>{c ? `Salary verification · ${humanize(c.expected_outcome)} scenario` : "Assess your own synthetic documents"}</h1>
            <p>{c ? sentence(c.title) + "." : "Use synthetic PDFs only. Nothing is sent anywhere except the local Credence service."}</p>
          </div>
          {offline && (
            <div className="callout bad" style={{ marginTop: 20 }}><Icon name="alert" /><div><strong>The Credence service is not reachable</strong>
              <div>Start it with <span className="mono">uvicorn app.main:app --port 8016</span>. The demo shows only real API responses, so nothing can run until it answers.</div></div></div>
          )}

          <nav className="stages" aria-label="Stages">
            {STAGES.map((st, i) => (
              <button key={st.key} className={`stage-tab${s.stage === st.key ? " active" : ""}${done[st.key] ? " done" : ""}`} onClick={() => setStage(st.key)} aria-current={s.stage === st.key ? "step" : undefined}>
                <span className="n">{done[st.key] ? <Icon name="check" size={12} stroke={2.6} /> : i + 1}</span>
                <span><b>{st.title}</b><small>{st.sub}</small></span>
              </button>
            ))}
          </nav>

          <div key={`${activeId}-${s.stage}`} className="fade-in">
            {s.stage === "documents" && (
              <div className="stack" style={{ ["--gap" as string]: "20px" }}>
                <div className="grid g2" style={{ alignItems: "start" }}>
                  <SlipCard c={c} slip={s.slip} service={service} onLoad={(how) => loadSlip(activeId, how)} onUpload={upload("slip")} />
                  <StatementCard c={c} statement={s.statement} onLoad={(how) => loadStatement(activeId, how)} onUpload={upload("statement")} />
                </div>
                <div className="spread">
                  <span className="small muted">Statement parsing and matching are deterministic and run automatically. Anything that calls Gemini waits for your click and shows its cost.</span>
                  <button className="btn primary" disabled={!done.documents} onClick={() => setStage("analysis")}>Continue to analysis <Icon name="arrow" size={16} /></button>
                </div>
              </div>
            )}
            {s.stage === "analysis" && (
              <div className="stack" style={{ ["--gap" as string]: "20px" }}>
                <MatchPanel match={s.match} expected={c?.expected_outcome ?? null} waiting={waiting} />
                {statement && <StatementOverview d={statement} />}
                <div className="spread">
                  <button className="btn ghost" onClick={() => setStage("documents")}>← Documents</button>
                  <button className="btn primary" disabled={!done.documents} onClick={() => setStage("assessment")}>Continue to assessment <Icon name="arrow" size={16} /></button>
                </div>
              </div>
            )}
            {s.stage === "assessment" && (
              <AssessmentStage session={s} input={input} fixture={Boolean(c) && originOf(s.slip)?.kind !== "upload" && originOf(s.statement)?.kind !== "upload"} service={service}
                assessment={s.assessmentId && focusId === s.assessmentId ? assessment : null} assessmentError={focusId === s.assessmentId ? assessmentError : null}
                onStarted={(id) => patch(activeId, { assessmentId: id })} onQuestion={(question) => patch(activeId, { question })}
                quick={s.quick} onQuick={(quick) => patch(activeId, { quick })} onReview={() => setStage("review")} />
            )}
            {s.stage === "review" && (
              <ReviewStage currentId={focusId} assessment={assessment} error={assessmentError} refresh={refresh} onOpen={(id) => setViewId(id)} setData={setData} />
            )}
          </div>
          <p className="xsmall faint" style={{ marginTop: 28 }}>Prefer raw requests? The <Link to="/architecture">architecture page</Link> explains each step, and the developer workbench shows every response field.</p>
        </section>
      </div>
    </div>
  );
}
