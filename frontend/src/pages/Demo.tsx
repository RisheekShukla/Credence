import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import type { AssessmentInput, ServiceStatus } from "../api/types";
import { CASES, CASES_SOURCE, type DemoCase } from "../data";
import { DocumentsStage, RecordedNote } from "../demo/Documents";
import { REPO_URL, SHOWCASE } from "../mode";
import { MatchPanel, OUTCOME_TONE, StatementOverview } from "../demo/Analysis";
import { AssessmentStage, ReviewStage } from "../demo/Assessment";
import { matchKey, ready, useAssessment, useSessions, windowOf, type Async, type Stage } from "../demo/session";
import { ErrorBoundary, Icon, Spinner, Status } from "../ui/components";
import { date, humanize, money } from "../ui/format";

const CUSTOM = "custom";

const STAGES: { key: Stage; title: string; sub: string }[] = [
  { key: "documents", title: "Documents", sub: "" },
  { key: "analysis", title: "Analysis", sub: "" },
  { key: "assessment", title: "Assessment", sub: "" },
  { key: "review", title: "Review", sub: "" },
];

const originOf = (a: Async<unknown>) => (a.state === "idle" ? undefined : a.origin);

function sentence(s: string) { return s.charAt(0).toUpperCase() + s.slice(1); }

export default function Demo({ service, offline }: { service: ServiceStatus | null; offline: boolean }) {
  const [params, setParams] = useSearchParams();
  const asked = params.get("case") || CASES[0]?.id || CUSTOM;
  // The showcase build has no service to send uploads to: only the recorded cases exist there.
  const activeId = SHOWCASE && !CASES.some((x) => x.id === asked) ? CASES[0].id : asked;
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
    if (SHOWCASE) {
      // Recorded responses cost nothing, so the showcase opens both documents on its own.
      const slipMeta = c.slip.recorded, statementMeta = c.statement.recorded;
      if (slipMeta && get(id).slip.state === "idle") once(`slip:${id}`, () => loadSlip(id, { kind: "recorded", meta: slipMeta }));
      if (statementMeta && get(id).statement.state === "idle") once(`statement:${id}`, () => loadStatement(id, { kind: "recorded", meta: statementMeta }));
      const recordedId = c.assessment_recorded?.summary.assessment_id;
      if (recordedId && !get(id).assessmentId) once(`assessment:${id}`, () => patch(id, { assessmentId: recordedId }));
      return;
    }
    if (get(id).statement.state === "idle") once(`statement:${id}`, () => loadStatement(id, { kind: "live", variant: "native", file }));
  }, [c, offline, get, patch, loadSlip, loadStatement, once]);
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
  const upload = (kind: "slip" | "statement", f: File) => {
    const how = { kind: "upload" as const, file: f.name, preview: URL.createObjectURL(f) };
    if (kind === "slip") loadSlip(activeId, how, f); else loadStatement(activeId, how, f);
  };

  const waiting = !slip && !statement ? "Extract the documents first." : !slip ? "Add the salary slip to match its salary against the statement." : !statement ? "Add the bank statement to match the salary credit." : null;

  const matchData = ready(s.match);
  const slipCur = slip?.fields?.currency?.normalized ?? slip?.fields?.currency?.value ?? null;
  const net = slip?.fields?.net_salary;
  const rec = statement?.reconciliation;

  return (
    <div className="container">
      <div className="workspace">
        <aside className="rail">
          <h2>Cases</h2>
          <div className="rail-list">
            {CASES.map((x) => (
              <button key={x.id} className={`case${x.id === activeId ? " active" : ""}`} onClick={() => pick(x.id)} title={sentence(x.title)}>
                <i className={`mark ${OUTCOME_TONE[x.expected_outcome || ""] || ""}`} />
                <span className="name">{humanize(x.expected_outcome)}<small>{x.id.toUpperCase()}</small></span>
                <span className="desc">{sentence(x.title)}</span>
              </button>
            ))}
            {!SHOWCASE && (
              <button className={`case${activeId === CUSTOM ? " active" : ""}`} onClick={() => pick(CUSTOM)}>
                <i className="mark upload" />
                <span className="name">Your documents</span>
                <span className="desc">Upload synthetic PDFs</span>
              </button>
            )}
          </div>
          <p className="rail-note">Six synthetic cases from <span className="mono">{CASES_SOURCE.split("/").slice(-2).join("/")}</span>. Each is named after the match outcome its fixture expects.</p>
        </aside>

        <section style={{ minWidth: 0 }}>
          <div className="workspace-head">
            <div className="eyebrow">{c ? `Case ${c.id.toUpperCase()} · synthetic` : "Your documents"}</div>
            <h1 style={{ marginTop: 6 }}>{c ? "Salary verification" : "Assess your own synthetic documents"}</h1>
            <p>{c ? sentence(c.title) + "." : "Use synthetic PDFs only. Files go to the Credence service running on this machine and nowhere else."}</p>
          </div>
          {SHOWCASE && (
            <div className="callout info" style={{ marginTop: 18 }}><Icon name="clock" /><div><strong>Recorded showcase</strong>
              <div>This hosted copy has no backend. Every step shows a response recorded from the real service on synthetic documents; nothing is computed or called now. To run it live, <a href={REPO_URL} target="_blank" rel="noreferrer">clone the repository</a> and follow the quick start.</div></div></div>
          )}
          {offline && (
            <div className="callout bad" style={{ marginTop: 18 }}><Icon name="alert" /><div><strong>The Credence service is not reachable</strong>
              <div>Start it with <span className="mono">uvicorn app.main:app --port 8016</span>. This workspace shows only real API responses, so nothing can run until it answers.</div></div></div>
          )}

          <div className="summary-strip" aria-label="Case summary">
            <div>
              <div className="label">Net salary on slip</div>
              {net && !net.missing ? <div className="value">{money(net.normalized ?? net.value, slipCur)}{net.verified === false && <Status value="unverified" />}</div>
                : <div className="value pending">{s.slip.state === "loading" ? <Spinner /> : slip ? "Not printed" : "Slip not read yet"}</div>}
              <div className="sub">{slip?.fields?.employer_name?.value || "\u00a0"}</div>
            </div>
            <div>
              <div className="label">Salary credit found</div>
              {matchData?.match ? <div className="value">{money(matchData.match.credit, matchData.salary_slip?.currency)}</div>
                : <div className="value pending">{matchData ? "None selected" : s.match.state === "loading" ? <Spinner /> : "—"}</div>}
              <div className="sub">{matchData?.match ? date(matchData.match.date) : matchData && matchData.candidates.length > 1 ? `${matchData.candidates.length} equal candidates` : "\u00a0"}</div>
            </div>
            <div>
              <div className="label">Match outcome</div>
              {matchData ? <div className="value"><Status value={matchData.outcome} dot /></div> : <div className="value pending">{slip && statement ? <Spinner /> : "Needs both documents"}</div>}
              <div className="sub">{matchData && c?.expected_outcome ? (c.expected_outcome === matchData.outcome ? "As the fixture expects" : `Fixture expects ${humanize(c.expected_outcome).toLowerCase()}`) : "\u00a0"}</div>
            </div>
            <div>
              <div className="label">Statement balances</div>
              {statement ? <div className="value">{rec ? <Status value={rec.consistent ? "pass" : rec.global_check?.result === "fail" ? "fail" : "not_checked"} label={rec.consistent ? "Reconcile" : rec.global_check?.result === "fail" ? "Do not reconcile" : "Not fully checked"} dot /> : <Status value="not_checked" label="Not read" />}</div>
                : <div className="value pending">{s.statement.state === "loading" ? <Spinner /> : s.statement.state === "error" ? "Could not be read" : "Statement not read yet"}</div>}
              <div className="sub">{statement ? `${statement.transactions.length} transactions` : "\u00a0"}</div>
            </div>
          </div>

          <nav className="stages" aria-label="Steps">
            {STAGES.map((st, i) => (
              <button key={st.key} className={`stage-tab${s.stage === st.key ? " active" : ""}${done[st.key] ? " done" : ""}`} onClick={() => setStage(st.key)} aria-current={s.stage === st.key ? "step" : undefined}>
                <span className="n">{done[st.key] ? <Icon name="check" size={11} stroke={2.8} /> : i + 1}</span>{st.title}
              </button>
            ))}
          </nav>

          <ErrorBoundary key={`${activeId}-${s.stage}`} inline label="This step">
            <div className="fade-in">
              {s.stage === "documents" && (
                <>
                  <DocumentsStage c={c} slip={s.slip} statement={s.statement} service={service}
                    onLoadSlip={(how) => loadSlip(activeId, how)} onLoadStatement={(how) => loadStatement(activeId, how)} onUpload={upload} />
                  <div className="stage-nav">
                    <span className="small muted">{SHOWCASE ? "Recorded responses open on their own. Nothing here calls the service or a model." : "Statement parsing and matching run automatically (no model call). Anything that calls Gemini waits for your click and shows its cost."}</span>
                    <button className="btn primary" disabled={!done.documents} onClick={() => setStage("analysis")}>Continue to analysis <Icon name="arrow" size={16} /></button>
                  </div>
                </>
              )}
              {s.stage === "analysis" && (
                <div className="stack" style={{ ["--gap" as string]: "16px" }}>
                  {s.match.state === "ready" && s.match.origin?.kind === "recorded" && <RecordedNote meta={s.match.origin.meta} what="Salary-credit match recorded" />}
                  <MatchPanel match={s.match} expected={c?.expected_outcome ?? null} waiting={waiting} />
                  {statement && <StatementOverview d={statement} match={matchData} />}
                  <div className="stage-nav">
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
          </ErrorBoundary>
          <p className="xsmall faint" style={{ marginTop: 28 }}>Every figure on this page comes from {SHOWCASE ? "a recorded API response" : "an API response"}. The <Link to="/architecture">architecture page</Link> explains each step{SHOWCASE ? "." : "; the developer workbench shows every response field."}</p>
        </section>
      </div>
    </div>
  );
}
