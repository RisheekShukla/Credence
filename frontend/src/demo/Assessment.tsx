import { useEffect, useState } from "react";
import { ApiError } from "../api/client";
import { createAssessment, listAssessments, reviewAssessment, runAgentOnce } from "../api/endpoints";
import type { Assessment, AssessmentInput, AssessmentSummary, ServiceStatus } from "../api/types";
import { Badge, Disclosure, ErrorBoundary, ErrorNotice, Icon, Spinner, Status } from "../ui/components";
import { dateTime, humanize } from "../ui/format";
import { RECORDED_ASSESSMENTS, recordedAssessment } from "../data";
import { REPO_URL, SHOWCASE } from "../mode";
import { OriginBadge, RecordedNote } from "./Documents";
import { ReportView } from "./Report";
import { OPEN_STATES, type Async, type Session } from "./session";
import type { AgentReport } from "../api/types";

const PHASES = [
  { key: "queued", label: "Queued" },
  { key: "running", label: "Agent working" },
  { key: "awaiting_review", label: "With reviewer" },
  { key: "released", label: "Released" },
];

function phaseIndex(status: string) {
  if (status === "resuming") return 1;
  if (status === "failed") return -1;
  return PHASES.findIndex((p) => p.key === status);
}

export function Progress({ status }: { status: string }) {
  const at = phaseIndex(status);
  if (at < 0) return <Status value={status} />;
  return (
    <div className="progress-steps" aria-label={`Status: ${humanize(status)}`}>
      {PHASES.map((p, i) => (
        <span key={p.key} style={{ display: "contents" }}>
          {i > 0 && <span className={`bar${i <= at ? " done" : ""}`} />}
          <span className={`step${i < at || (i === at && status === "released") ? " done" : i === at ? " current" : ""}`}>
            <i>{i < at || status === "released" ? <Icon name="check" size={12} stroke={2.6} /> : i + 1}</i>
            {i === 1 && status === "resuming" ? "Agent revising" : p.label}
          </span>
        </span>
      ))}
    </div>
  );
}

export function AssessmentStage({ session, input, fixture, service, assessment, assessmentError, onStarted, onQuestion, quick, onQuick, onReview }: {
  session: Session; input: AssessmentInput | null; fixture: boolean; service: ServiceStatus | null;
  assessment: Assessment | null; assessmentError: unknown;
  onStarted: (id: string) => void; onQuestion: (q: string) => void;
  quick: Async<AgentReport>; onQuick: (r: Async<AgentReport>) => void; onReview: () => void;
}) {
  const [attest, setAttest] = useState(fixture);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => setAttest(fixture), [fixture]);
  const llm = service?.llm_configured ?? false;
  const canRun = Boolean(input) && llm && session.question.trim().length > 0;
  const open = Boolean(session.assessmentId && assessment && OPEN_STATES.has(assessment.status));

  const start = async () => {
    if (!input) return;
    setStarting(true);
    setError(null);
    try {
      const s = await createAssessment(input);
      onStarted(s.assessment_id);
    } catch (e) { setError(e); } finally { setStarting(false); }
  };
  const quickRun = async () => {
    if (!input) return;
    const startedAt = performance.now();
    onQuick({ state: "loading", startedAt });
    try { onQuick({ state: "ready", data: await runAgentOnce(input), tookMs: performance.now() - startedAt, at: Date.now() }); }
    catch (e) { onQuick({ state: "error", error: e }); }
  };

  const recorded = SHOWCASE ? recordedAssessment(session.assessmentId) : null;
  if (SHOWCASE) {
    return (
      <div className="stack" style={{ ["--gap" as string]: "16px" }}>
        <article className="card">
          <header className="card-head">
            <div><h3>Evidence report</h3><p>An agent reads the extracted documents through fixed tools and looks up the lending policy. The server keeps only findings whose figures and quotes match their evidence.</p></div>
          </header>
          <div className="card-body stack" style={{ ["--gap" as string]: "14px" }}>
            <div><div className="small muted" style={{ marginBottom: 6 }}>Question asked</div><div>{session.question}</div></div>
            <div className="callout info"><Icon name="clock" /><div><strong>Shown from a recorded run</strong>
              <div>Running the agent needs the service and costs up to 6 Gemini calls per report, so this hosted copy does not offer it. <a href={REPO_URL} target="_blank" rel="noreferrer">Clone the repository</a> to ask your own question.</div></div></div>
          </div>
        </article>
        {!recorded && <div className="card empty"><h4>No recorded assessment for this case</h4>Nothing is shown in its place.</div>}
        {recorded && (
          <article className="card fade-in">
            <header className="card-head">
              <div><h3>Assessment <span className="mono muted" style={{ fontWeight: 500 }}>{recorded.summary.assessment_id.slice(0, 8)}</span> <OriginBadge origin={{ kind: "recorded", meta: recorded }} /></h3>
                <p>{recorded.turns} model {recorded.turns === 1 ? "call" : "calls"} when it was recorded.</p></div>
              <button className="btn primary" onClick={onReview}>Open the review step <Icon name="arrow" size={16} /></button>
            </header>
            <div className="card-body stack" style={{ ["--gap" as string]: "18px" }}>
              <RecordedNote meta={recorded} what="Assessment recorded" />
              {assessment ? <Progress status={assessment.status} /> : assessmentError === null && <div className="row small muted"><Spinner /> Loading the recorded assessment…</div>}
              {assessmentError !== null && <ErrorNotice error={assessmentError} />}
              {assessment?.report && <ErrorBoundary inline label="The report"><ReportView report={assessment.report} /></ErrorBoundary>}
            </div>
          </article>
        )}
      </div>
    );
  }

  return (
    <div className="stack" style={{ ["--gap" as string]: "16px" }}>
      <article className="card">
        <header className="card-head">
          <div><h3>Request an evidence report</h3><p>An agent reads the extracted documents through fixed tools and looks up the lending policy. The server keeps only findings whose figures and quotes match their evidence.</p></div>
        </header>
        <div className="card-body stack" style={{ ["--gap" as string]: "14px" }}>
          <div>
            <label className="small muted" htmlFor="question" style={{ display: "block", marginBottom: 6 }}>Question</label>
            <textarea id="question" className="textarea" maxLength={500} value={session.question} onChange={(e) => onQuestion(e.target.value)} />
          </div>
          {!fixture && <label className="check"><input type="checkbox" checked={attest} onChange={(e) => setAttest(e.target.checked)} /> These documents are synthetic. A saved assessment stores them on this machine for up to 30 days.</label>}
          {!input && <div className="callout warn"><Icon name="alert" /><div>Read at least one document in the Documents step first.</div></div>}
          {!llm && <div className="callout warn"><Icon name="alert" /><div>The service has no LLM configured, so the agent cannot run.</div></div>}
          <div className="spread">
            <button className="btn accent lg" disabled={!canRun || !attest || starting || open} onClick={start}>
              {starting ? <Spinner /> : <Icon name="spark" size={16} />} Run assessment <span className="cost">up to 6 Gemini calls</span>
            </button>
            <span className="xsmall muted">Saved for review{fixture ? " · synthetic fixture documents, stored locally for up to 30 days" : ""}</span>
          </div>
          {error !== null && <ErrorNotice error={error} />}
          <Disclosure title="More options" hint="Run without saving">
            <div className="spread">
              <span className="small muted">A quick run returns the same kind of report once. It is not saved and cannot be reviewed.</span>
              <button className="btn sm" disabled={!canRun || quick.state === "loading"} onClick={quickRun}>
                {quick.state === "loading" ? <Spinner /> : null} Quick run <span className="cost">up to 6 Gemini calls</span>
              </button>
            </div>
          </Disclosure>
        </div>
      </article>

      {session.assessmentId && (
        <article className="card fade-in">
          <header className="card-head">
            <div><h3>Assessment <span className="mono muted" style={{ fontWeight: 500 }}>{session.assessmentId.slice(0, 8)}</span> <Badge tone="good"><i className="dot" /> Live</Badge></h3>
              <p>Runs on the server and survives a restart. You can leave this page.</p></div>
            {assessment?.status === "awaiting_review" && <button className="btn primary" onClick={onReview}>Review this report <Icon name="arrow" size={16} /></button>}
          </header>
          <div className="card-body stack" style={{ ["--gap" as string]: "18px" }}>
            {assessment ? <Progress status={assessment.status} /> : assessmentError === null && <div className="row small muted"><Spinner /> Loading…</div>}
            {assessmentError !== null && <ErrorNotice error={assessmentError} />}
            {assessment && OPEN_STATES.has(assessment.status) && (
              <div className="row small muted"><Spinner /> {assessment.status === "resuming" ? "Applying the reviewer's comment and revising the report…" : "The agent is reading the documents and the policy. The report appears here when it is ready."}</div>
            )}
            {assessment?.status === "failed" && <div className="callout bad"><Icon name="alert" /><div><strong>The background run failed</strong><div className="mono xsmall">{assessment.error_code}</div></div></div>}
            {assessment?.report && <ErrorBoundary inline label="The report"><ReportView report={assessment.report} /></ErrorBoundary>}
          </div>
        </article>
      )}

      {quick.state !== "idle" && (
        <article className="card fade-in">
          <header className="card-head"><div><h3>Quick run <Badge tone="good"><i className="dot" /> Live</Badge></h3><p>Shown once. Not saved, no review.</p></div></header>
          <div className="card-body">
            {quick.state === "loading" && <div className="row small muted"><Spinner /> The agent is working (up to 6 model turns)…</div>}
            {quick.state === "error" && <ErrorNotice error={quick.error} />}
            {quick.state === "ready" && <ErrorBoundary inline label="The report"><ReportView report={quick.data} /></ErrorBoundary>}
          </div>
        </article>
      )}
    </div>
  );
}

export function ReviewStage({ currentId, assessment, error, refresh, onOpen, setData }: {
  currentId: string | null; assessment: Assessment | null; error: unknown; refresh: () => void; onOpen: (id: string) => void; setData: (a: Assessment) => void;
}) {
  const [list, setList] = useState<AssessmentSummary[] | null>(null);
  const [listError, setListError] = useState<unknown>(null);
  const [reviewer, setReviewer] = useState("");
  const [comment, setComment] = useState("");
  const [sending, setSending] = useState<"release" | "revise" | null>(null);
  const [sendError, setSendError] = useState<unknown>(null);
  const [conflict, setConflict] = useState(false);

  const loadList = () => {
    if (SHOWCASE) { setList(RECORDED_ASSESSMENTS.map((r) => r.summary)); return; }
    listAssessments().then((r) => { setList(r.assessments); setListError(null); }, setListError);
  };
  useEffect(() => { loadList(); }, [currentId, assessment?.status]);

  const send = async (decision: "release" | "revise") => {
    if (!assessment) return;
    setSending(decision); setSendError(null); setConflict(false);
    try {
      const a = await reviewAssessment(assessment.assessment_id, { decision, reviewer: reviewer.trim(), expected_version: assessment.version, ...(comment.trim() ? { comment: comment.trim() } : {}) });
      setData(a);
      setComment("");
      refresh();
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) setConflict(true);
      setSendError(e);
      refresh();
    } finally { setSending(null); }
  };

  const a = assessment;
  const canReview = !SHOWCASE && a?.status === "awaiting_review";
  const recorded = SHOWCASE ? recordedAssessment(a?.assessment_id ?? null) : null;
  const atLimit = a ? a.revisions >= a.max_revisions : false;
  return (
    <div className="stack" style={{ ["--gap" as string]: "16px" }}>
      {!currentId && <div className="card empty"><h4>No assessment open</h4>{SHOWCASE ? "Open a recorded one below." : "Run one in the Assessment step, or open a saved one below."}</div>}
      {recorded && <RecordedNote meta={recorded} what="Assessment recorded" />}
      {error !== null && <ErrorNotice error={error} onRetry={refresh} />}
      {currentId && !a && error === null && <div className="card card-pad row small muted"><Spinner /> Loading the assessment…</div>}
      {a && (
        <>
          <div className="card card-pad fade-in">
            <div className="spread" style={{ marginBottom: 14 }}>
              <div><h3 style={{ fontSize: 16 }}>Assessment <span className="mono muted" style={{ fontWeight: 500 }}>{a.assessment_id.slice(0, 8)}</span></h3>
                <p className="small muted">Report {a.report_version ? `v${a.report_version}` : "not ready"} · {a.revisions} of {a.max_revisions} revisions used · kept until {dateTime(a.expires_at)}</p></div>
              <Status value={a.status} dot />
            </div>
            <Progress status={a.status} />
            {OPEN_STATES.has(a.status) && <div className="row small muted" style={{ marginTop: 14 }}><Spinner /> {a.status === "resuming" ? "The agent is revising the report with the reviewer's comment…" : "The agent is still working…"}</div>}
            {a.status === "failed" && <div className="callout bad" style={{ marginTop: 14 }}><Icon name="alert" /><div><strong>The background run failed</strong><div className="mono xsmall">{a.error_code}</div></div></div>}
          </div>
          <div className="review-layout">
            <div>
              {a.report
                ? <ErrorBoundary inline label="The report"><ReportView report={a.report} /></ErrorBoundary>
                : <div className="card empty">The report is not ready yet.</div>}
            </div>
            <aside className="reviewer">
              <header><h3>Reviewer actions</h3><p>Releasing files the evidence report. It does not approve or reject the loan.</p></header>
              <div className="body stack" style={{ ["--gap" as string]: "14px" }}>
                {a.status === "released" && <div className="callout info"><Icon name="check" /><div><strong>Released{a.released_at ? ` · ${dateTime(a.released_at)}` : ""}</strong><div>The report is filed. The lending decision stays with people.</div></div></div>}
                {canReview && (
                  <div>
                    <label htmlFor="reviewer">Your name <span className="faint">(recorded, not authenticated)</span></label>
                    <input id="reviewer" className="input" maxLength={80} value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Name or initials" />
                    <label htmlFor="comment" style={{ marginTop: 12 }}>Comment <span className="faint">(required to request a revision)</span></label>
                    <textarea id="comment" className="textarea" maxLength={1000} value={comment} onChange={(e) => setComment(e.target.value)} placeholder="What should the revised report address?" />
                    <div className="actions">
                      <button className="btn primary" disabled={!reviewer.trim() || sending !== null} onClick={() => send("release")}>
                        <span className="row" style={{ gap: 8 }}>{sending === "release" ? <Spinner /> : <Icon name="check" size={16} />} Release report v{a.report_version}</span><span className="cost">no model call</span>
                      </button>
                      <button className="btn" disabled={!reviewer.trim() || !comment.trim() || sending !== null || atLimit} onClick={() => send("revise")}>
                        <span className="row" style={{ gap: 8 }}>{sending === "revise" ? <Spinner /> : <Icon name="refresh" size={15} />} Request revision</span><span className="cost">up to 3 Gemini calls</span>
                      </button>
                    </div>
                    {atLimit && <p className="xsmall muted" style={{ marginTop: 8 }}>The revision limit is reached. The report can only be released.</p>}
                    {conflict && <div className="callout warn" style={{ marginTop: 12 }}><Icon name="alert" /><div>Someone else acted on this version first. The assessment has been reloaded.</div></div>}
                    {sendError !== null && !conflict && <div style={{ marginTop: 12 }}><ErrorNotice error={sendError} /></div>}
                  </div>
                )}
                {SHOWCASE && a.status === "awaiting_review" && <div className="callout info"><Icon name="clock" /><div><strong>Waiting for a reviewer</strong><div>This recorded report has not been reviewed. Releasing it (no model call) or requesting a revision (up to 3 Gemini calls) is available when you run the project locally.</div></div></div>}
                {!SHOWCASE && !canReview && a.status !== "released" && <p className="small muted">Actions become available when the report is ready for review.</p>}
                {a.reviews.length > 0 && (
                  <div>
                    <div className="section-title">History</div>
                    <ul className="history">{a.reviews.map((r, i) => (
                      <li key={i}>
                        <div className="row" style={{ gap: 6 }}><Badge tone={r.decision === "release" ? "good" : "violet"}>{r.decision === "release" ? "Released" : "Revision requested"}</Badge><span className="xsmall muted">report v{r.report_version}</span>
                          {r.decision === "revise" && (r.applied_at ? <span className="xsmall muted">· applied</span> : <Badge tone="warn">pending</Badge>)}</div>
                        <div style={{ marginTop: 4 }}><b>{r.reviewer}</b> <span className="xsmall muted">· {dateTime(r.created_at)}</span></div>
                        {r.comment && <div className="muted" style={{ marginTop: 2 }}>“{r.comment}”</div>}
                      </li>
                    ))}</ul>
                  </div>
                )}
              </div>
            </aside>
          </div>
        </>
      )}
      <Disclosure title={SHOWCASE ? "Recorded assessments" : "Saved assessments"} hint={list ? `${list.length} ${SHOWCASE ? "recorded, one per case" : "on this server"}` : ""} defaultOpen={!currentId}>
        {listError !== null && <ErrorNotice error={listError} onRetry={loadList} />}
        {list && list.length === 0 && <p className="muted small">None yet.</p>}
        {list && list.length > 0 && (
          <div className="table-wrap"><table>
            <thead><tr><th>Assessment</th><th>Status</th><th className="num">Report</th><th className="num">Revisions</th><th>Created</th><th /></tr></thead>
            <tbody>{list.map((s) => (
              <tr key={s.assessment_id} className={s.assessment_id === currentId ? "hit" : ""}>
                <td className="mono">{s.assessment_id.slice(0, 8)}</td><td><Status value={s.status} /></td>
                <td className="num">{s.report_version ? `v${s.report_version}` : "—"}</td><td className="num">{s.revisions}</td><td style={{ whiteSpace: "nowrap" }}>{dateTime(s.created_at)}</td>
                <td className="num"><button className="btn sm ghost" onClick={() => onOpen(s.assessment_id)}>Open</button></td>
              </tr>
            ))}</tbody>
          </table></div>
        )}
      </Disclosure>
    </div>
  );
}
