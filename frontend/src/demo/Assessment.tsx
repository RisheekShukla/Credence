import { useEffect, useState } from "react";
import { ApiError } from "../api/client";
import { createAssessment, listAssessments, reviewAssessment, runAgentOnce } from "../api/endpoints";
import type { Assessment, AssessmentInput, AssessmentSummary, ServiceStatus } from "../api/types";
import { Badge, ErrorNotice, Icon, Spinner, Status } from "../ui/components";
import { dateTime, humanize } from "../ui/format";
import { ReportView } from "./Report";
import { OPEN_STATES, type Async, type Session } from "./session";
import type { AgentReport } from "../api/types";

const PHASES = [
  { key: "queued", label: "Queued" },
  { key: "running", label: "Agent working" },
  { key: "awaiting_review", label: "Ready for review" },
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

  return (
    <div className="stack" style={{ ["--gap" as string]: "20px" }}>
      <article className="card">
        <header className="card-head">
          <div><h3>Agent assessment</h3><p>The agent calls deterministic tools over the extracted documents and searches the fictional lending policy. The server checks every finding against the tool results before keeping it.</p></div>
        </header>
        <div className="card-body stack" style={{ ["--gap" as string]: "16px" }}>
          <div>
            <label className="small muted" htmlFor="question" style={{ display: "block", marginBottom: 6 }}>Question for the agent</label>
            <textarea id="question" className="textarea" maxLength={500} value={session.question} onChange={(e) => onQuestion(e.target.value)} />
          </div>
          {fixture
            ? <div className="callout neutral"><Icon name="shield" /><div>These are the project's synthetic fixture documents. Saved assessments store them for up to 30 days, on this machine only.</div></div>
            : <label className="check"><input type="checkbox" checked={attest} onChange={(e) => setAttest(e.target.checked)} /> I confirm these documents are synthetic (saved assessments store them for up to 30 days).</label>}
          {!input && <div className="callout warn"><Icon name="alert" /><div>Extract at least one document first.</div></div>}
          {!llm && <div className="callout warn"><Icon name="alert" /><div>The service has no LLM configured, so the agent cannot run.</div></div>}
          <div className="row">
            <button className="btn accent lg" disabled={!canRun || !attest || starting || Boolean(session.assessmentId && assessment && OPEN_STATES.has(assessment.status))} onClick={start}>
              {starting ? <Spinner /> : <Icon name="spark" size={16} />} Start assessment for review <span className="cost">up to 6 Gemini calls</span>
            </button>
            <button className="btn lg" disabled={!canRun || quick.state === "loading"} onClick={quickRun}>
              {quick.state === "loading" ? <Spinner /> : null} Quick run (not saved) <span className="cost">up to 6 Gemini calls</span>
            </button>
          </div>
          {error !== null && <ErrorNotice error={error} />}
        </div>
      </article>

      {session.assessmentId && (
        <article className="card fade-in">
          <header className="card-head">
            <div><h3>Saved assessment <span className="mono muted" style={{ fontWeight: 500 }}>{session.assessmentId.slice(0, 8)}</span></h3>
              <p>Runs in the background on the server and survives a restart. You can leave this page.</p></div>
            {assessment?.status === "awaiting_review" && <button className="btn primary" onClick={onReview}>Go to review <Icon name="arrow" size={16} /></button>}
          </header>
          <div className="card-body stack" style={{ ["--gap" as string]: "18px" }}>
            {assessment ? <Progress status={assessment.status} /> : <div className="row small muted"><Spinner /> Loading…</div>}
            {assessmentError !== null && <ErrorNotice error={assessmentError} />}
            {assessment && OPEN_STATES.has(assessment.status) && (
              <div className="row small muted"><Spinner /> {assessment.status === "resuming" ? "Applying the reviewer's comment and revising the report…" : "The agent is reading the documents and the policy. The steps appear when the report is ready."}</div>
            )}
            {assessment?.status === "failed" && <div className="callout bad"><Icon name="alert" /><div><strong>The background run failed</strong><div className="mono xsmall">{assessment.error_code}</div></div></div>}
            {assessment?.report && <ReportView report={assessment.report} />}
          </div>
        </article>
      )}

      {quick.state !== "idle" && (
        <article className="card fade-in">
          <header className="card-head"><div><h3>Quick run</h3><p>Shown once, not saved, no review.</p></div></header>
          <div className="card-body">
            {quick.state === "loading" && <div className="row small muted"><Spinner /> The agent is working (up to 6 model turns)…</div>}
            {quick.state === "error" && <ErrorNotice error={quick.error} />}
            {quick.state === "ready" && <ReportView report={quick.data} />}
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

  const loadList = () => listAssessments().then((r) => { setList(r.assessments); setListError(null); }, setListError);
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
  const canReview = a?.status === "awaiting_review";
  return (
    <div className="stack" style={{ ["--gap" as string]: "20px" }}>
      {!currentId && <div className="card empty"><h4>No assessment selected</h4>Start one in the Assessment step, or open a saved one below.</div>}
      {error !== null && <ErrorNotice error={error} onRetry={refresh} />}
      {a && (
        <>
          <article className="card fade-in">
            <header className="card-head">
              <div><h3>Assessment <span className="mono muted" style={{ fontWeight: 500 }}>{a.assessment_id.slice(0, 8)}</span></h3>
                <p>Report {a.report_version ? `v${a.report_version}` : "—"} · revisions {a.revisions} of {a.max_revisions} · stored until {dateTime(a.expires_at)}</p></div>
              <Status value={a.status} dot />
            </header>
            <div className="card-body stack" style={{ ["--gap" as string]: "18px" }}>
              <Progress status={a.status} />
              {OPEN_STATES.has(a.status) && <div className="row small muted"><Spinner /> {a.status === "resuming" ? "The agent is revising the report with your comment…" : "The agent is still working…"}</div>}
              {a.status === "released" && <div className="callout info"><Icon name="check" /><div><strong>Report released{a.released_at ? ` · ${dateTime(a.released_at)}` : ""}</strong><div>The evidence report is filed for the case. Credence does not decide the loan; that decision stays with people.</div></div></div>}
              {canReview && (
                <div className="review-box">
                  <div className="spread" style={{ marginBottom: 14 }}>
                    <h4 style={{ fontSize: 15 }}>Your review of report v{a.report_version}</h4>
                    <span className="xsmall muted">Neither choice approves or rejects the loan.</span>
                  </div>
                  <div className="grid g2" style={{ gap: 14 }}>
                    <div><label htmlFor="reviewer">Reviewer</label><input id="reviewer" className="input" maxLength={80} value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Name or initials (not authenticated)" /></div>
                    <div />
                  </div>
                  <div style={{ marginTop: 14 }}>
                    <label htmlFor="comment">Comment for the agent <span className="faint">(needed for a revision)</span></label>
                    <textarea id="comment" className="textarea" maxLength={1000} value={comment} onChange={(e) => setComment(e.target.value)} placeholder="What should the revised report address?" />
                  </div>
                  <div className="row" style={{ marginTop: 16 }}>
                    <button className="btn primary" disabled={!reviewer.trim() || sending !== null} onClick={() => send("release")}>{sending === "release" ? <Spinner /> : <Icon name="check" size={16} />} Release report <span className="cost">No model call</span></button>
                    <button className="btn" disabled={!reviewer.trim() || !comment.trim() || sending !== null || a.revisions >= a.max_revisions} onClick={() => send("revise")}
                      title={a.revisions >= a.max_revisions ? "The revision limit is reached" : undefined}>
                      {sending === "revise" ? <Spinner /> : <Icon name="refresh" size={15} />} Request revision <span className="cost">up to 3 more turns</span>
                    </button>
                  </div>
                  {conflict && <div className="callout warn" style={{ marginTop: 12 }}><Icon name="alert" /><div>Someone else acted on this version first. The assessment has been reloaded.</div></div>}
                  {sendError !== null && !conflict && <div style={{ marginTop: 12 }}><ErrorNotice error={sendError} /></div>}
                </div>
              )}
              {a.reviews.length > 0 && (
                <div>
                  <div className="section-title">Review history</div>
                  <ul className="history">{a.reviews.map((r, i) => (
                    <li key={i}>
                      <Badge tone={r.decision === "release" ? "good" : "violet"}>{r.decision === "release" ? "Released" : "Revision"}</Badge>
                      <div style={{ flex: 1 }}>
                        <div><b>{r.reviewer}</b> on report v{r.report_version} <span className="xsmall muted">· {dateTime(r.created_at)}</span></div>
                        {r.comment && <div className="small" style={{ marginTop: 2 }}>“{r.comment}”</div>}
                      </div>
                      {r.decision === "revise" && (r.applied_at ? <span className="xsmall muted">applied {dateTime(r.applied_at)}</span> : <Badge tone="warn">pending</Badge>)}
                    </li>
                  ))}</ul>
                </div>
              )}
              {a.note && <p className="xsmall muted">{a.note}</p>}
            </div>
          </article>
          {a.report && (
            <article className="card"><header className="card-head"><div><h3>Report v{a.report_version}</h3><p>The evidence report the reviewer is releasing or revising.</p></div></header>
              <div className="card-body"><ReportView report={a.report} /></div></article>
          )}
        </>
      )}
      <article className="card">
        <header className="card-head"><div><h3>Saved assessments</h3><p>Every stored assessment on this server, newest first.</p></div><button className="btn sm" onClick={loadList}><Icon name="refresh" size={14} /> Refresh</button></header>
        <div className="card-body">
          {listError !== null && <ErrorNotice error={listError} />}
          {list && list.length === 0 && <p className="muted small">None yet.</p>}
          {list && list.length > 0 && (
            <div className="table-wrap"><table>
              <thead><tr><th>Assessment</th><th>Status</th><th className="num">Report</th><th className="num">Revisions</th><th>Created</th><th /></tr></thead>
              <tbody>{list.map((s) => (
                <tr key={s.assessment_id} className={s.assessment_id === currentId ? "flag" : ""}>
                  <td className="mono">{s.assessment_id.slice(0, 8)}</td><td><Status value={s.status} /></td>
                  <td className="num">{s.report_version ? `v${s.report_version}` : "—"}</td><td className="num">{s.revisions}</td><td>{dateTime(s.created_at)}</td>
                  <td className="num"><button className="btn sm ghost" onClick={() => onOpen(s.assessment_id)}>Open</button></td>
                </tr>
              ))}</tbody>
            </table></div>
          )}
        </div>
      </article>
    </div>
  );
}
