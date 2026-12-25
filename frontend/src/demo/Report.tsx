import { useCallback, useMemo, useState, type ReactNode } from "react";
import type { AgentReport, Evidence, Finding, TraceStep } from "../api/types";
import { Badge, Disclosure, Icon, RawJson, Status, useEscape } from "../ui/components";
import { humanize, ms } from "../ui/format";

const isPolicy = (id: string) => id.startsWith("P");

function Chips({ ids, open }: { ids: string[]; open: (id: string) => void }) {
  return <span className="row" style={{ gap: 6 }}>{ids.map((id) => <button key={id} type="button" className={`chip${isPolicy(id) ? " policy" : ""}`} onClick={() => open(id)} title="Inspect this evidence">{id}</button>)}</span>;
}

function ApplicantFinding({ f, open }: { f: Finding; open: (id: string) => void }) {
  return (
    <div className="finding fade-in">
      <div className="meta">
        <span className="fid">{f.id}</span>
        <Badge>{f.kind === "conclusion" ? "Conclusion" : "Fact"}</Badge>
        {f.salary_outcome && <Status value={f.salary_outcome} />}
      </div>
      <p className="claim">{f.claim}</p>
      {f.values && f.values.length > 0 && (
        <ul className="values">{f.values.map((v, i) => <li key={i}><button type="button" className="chip" onClick={() => open(v.evidence)}>{v.evidence}</button><code>{v.field}</code><b>{typeof v.value === "string" ? v.value : JSON.stringify(v.value)}</b></li>)}</ul>
      )}
      <div className="foot"><span>Evidence</span><Chips ids={f.evidence} open={open} />{f.values && f.values.length > 0 && <span style={{ marginLeft: "auto" }}><Icon name="check" size={12} /> figures equal the cited fields</span>}</div>
    </div>
  );
}

function RequirementFinding({ f, open }: { f: Finding; open: (id: string) => void }) {
  const src = f.source;
  const pages = src?.pages ? (src.pages.start === src.pages.end ? `p. ${src.pages.start}` : `pp. ${src.pages.start}–${src.pages.end}`) : null;
  return (
    <div className="finding requirement fade-in">
      <div className="meta">
        <span className="fid">{f.id}</span>
        <Badge tone="violet">Policy requirement</Badge>
        {f.quote_check === "found_in_source" ? <Badge tone="good"><Icon name="check" size={12} /> Quote found in source</Badge> : <Badge tone="bad">{humanize(f.quote_check)}</Badge>}
        <Badge tone="warn" title="The server checks that the quote exists, not that the claim reads it correctly">Interpretation not verified</Badge>
      </div>
      <p className="claim">{f.claim}</p>
      {f.quote && <blockquote>“{f.quote}”</blockquote>}
      <div className="foot"><span>Source</span><Chips ids={f.evidence} open={open} /><span>{[src?.document?.filename, src?.section, pages].filter(Boolean).join(" · ")}</span></div>
    </div>
  );
}

/** Highlight quotes inside a passage with <mark>, built from text (never HTML). */
function Highlighted({ text, quotes }: { text: string; quotes: string[] }) {
  const ranges: [number, number][] = [];
  for (const q of quotes) {
    const words = q.trim().split(/\s+/).filter(Boolean).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    if (!words.length) continue;
    const m = new RegExp(words.join("\\s+"), "i").exec(text);
    if (m) ranges.push([m.index, m.index + m[0].length]);
  }
  ranges.sort((a, b) => a[0] - b[0]);
  const parts: ReactNode[] = [];
  let at = 0;
  ranges.forEach(([s, e], i) => {
    if (s < at) return;
    parts.push(text.slice(at, s), <mark key={i}>{text.slice(s, e)}</mark>);
    at = e;
  });
  parts.push(text.slice(at));
  return <div className="passage">{parts}</div>;
}

const TOOL_LABEL: Record<string, string> = {
  salary_credit_match: "Salary credit match", bank_summary: "Bank statement summary", bank_transactions: "Bank transactions", policy_lookup: "Lending policy lookup",
};

function EvidenceDrawer({ report, id, onClose, onPick }: { report: AgentReport; id: string; onClose: () => void; onPick: (id: string) => void }) {
  useEscape(onClose);
  const ev = report.evidence.find((e) => e.id === id);
  const citing = report.findings.filter((f) => f.evidence.includes(id));
  const quotes = citing.filter((f) => f.kind === "requirement" && f.quote && f.source?.evidence === id).map((f) => f.quote as string);
  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label={`Evidence ${id}`}>
        <header>
          <div>
            <div className="eyebrow">{ev && isPolicy(ev.id) ? "Policy evidence" : "Applicant evidence"}</div>
            <h3 style={{ marginTop: 4 }}>{id} · {ev ? TOOL_LABEL[ev.tool] || ev.tool : "Unknown evidence"}</h3>
            <p className="xsmall muted" style={{ marginTop: 4 }}>Exactly what the agent received from the tool. Cited by {citing.length ? citing.map((f) => f.id).join(", ") : "no kept finding"}.</p>
          </div>
          <button className="btn ghost sm" onClick={onClose} aria-label="Close"><Icon name="close" size={16} /></button>
        </header>
        <div className="content stack" style={{ ["--gap" as string]: "16px" }}>
          <div className="evidence-tabs">{report.evidence.map((e) => <button key={e.id} className={`chip${isPolicy(e.id) ? " policy" : ""}`} style={e.id === id ? { borderColor: "currentColor" } : undefined} onClick={() => onPick(e.id)}>{e.id}</button>)}</div>
          {ev ? <EvidenceBody ev={ev} quotes={quotes} /> : <p className="muted">This id is not in the report's evidence.</p>}
        </div>
      </aside>
    </>
  );
}

function EvidenceBody({ ev, quotes }: { ev: Evidence; quotes: string[] }) {
  const r = ev.result as Record<string, unknown>;
  if (ev.tool === "policy_lookup") {
    const doc = r.document as { filename?: string } | undefined;
    const pages = r.pages as { start: number; end: number } | undefined;
    return (
      <>
        <dl className="kv small">
          <dt>Document</dt><dd>{doc?.filename || "—"}</dd>
          <dt>Section</dt><dd>{String(r.section ?? "—")}</dd>
          <dt>Pages</dt><dd>{pages ? (pages.start === pages.end ? pages.start : `${pages.start}–${pages.end}`) : "—"}</dd>
          <dt>Query</dt><dd>{String(ev.args?.query ?? "—")}</dd>
          <dt>Similarity</dt><dd>{String(r.score ?? "—")} <span className="xsmall muted">cosine, uncalibrated</span></dd>
        </dl>
        <div>
          <div className="section-title">{quotes.length ? "Passage · quoted words highlighted" : "Passage"}</div>
          <Highlighted text={String(r.text ?? "")} quotes={quotes} />
          {Boolean(r.text_truncated) && <p className="xsmall muted" style={{ marginTop: 6 }}>The passage was shortened for the model; quotes are checked against this text.</p>}
        </div>
        <RawJson data={ev.result} title="Raw tool result" />
      </>
    );
  }
  return (
    <>
      <dl className="kv small"><dt>Tool</dt><dd className="mono">{ev.tool}</dd><dt>Arguments</dt><dd className="mono">{Object.keys(ev.args || {}).length ? JSON.stringify(ev.args) : "none"}</dd></dl>
      <pre className="json">{JSON.stringify(ev.result, null, 2)}</pre>
    </>
  );
}

function traceItem(s: TraceStep): { kind: string; icon: Parameters<typeof Icon>[0]["name"]; title: ReactNode; sub?: string } {
  const d = s.detail as Record<string, any>;
  if (s.kind === "model") {
    if (d.error) return { kind: "error", icon: "alert", title: <>Model call failed <Status value={d.error} tone="bad" /></> };
    const calls: string[] = d.calls || [];
    const parts = [d.usage ? `${d.usage.prompt_tokens} + ${d.usage.output_tokens} tokens` : null, ms(d.latency_ms)].filter(Boolean);
    return { kind: "model", icon: "spark", title: calls.length ? <>Model requested {calls.map((c) => TOOL_LABEL[c] || humanize(c)).join(", ")}</> : <>Model replied in text</>, sub: parts.join(" · ") };
  }
  if (s.kind === "tool") {
    const policy = d.tool === "policy_lookup";
    const ids: string[] = d.evidence_ids || (d.evidence_id ? [d.evidence_id] : []);
    const passages = (d.passages || []).map((p: any) => `${p.evidence_id} ${p.section ?? ""}`.trim()).join(" · ");
    return {
      kind: d.status === "ok" ? (policy ? "policy" : "tool") : "error", icon: policy ? "search" : "cpu",
      title: <>{TOOL_LABEL[d.tool] || humanize(d.tool)} {d.status !== "ok" && <Status value={d.status} />}{ids.length > 0 && <span className="xsmall muted">→ {ids.join(", ")}</span>}</>,
      sub: [passages, d.error_code, d.args && Object.keys(d.args).length ? `args ${JSON.stringify(d.args)}` : null, ms(d.latency_ms)].filter(Boolean).join(" · "),
    };
  }
  if (s.kind === "submit") {
    return { kind: d.status === "accepted" ? "submit" : "error", icon: "shield", title: <>Findings submitted <Status value={d.status} /></>, sub: d.status === "accepted" ? `${d.findings_kept} kept · ${d.findings_dropped} dropped by the server's checks` : d.problem };
  }
  const message = String(d.message || "notice");
  return { kind: "notice", icon: "alert", title: <>{message.charAt(0).toUpperCase() + message.slice(1)}</>, sub: d.review_id ? `review ${String(d.review_id).slice(0, 8)}` : undefined };
}

export function TraceTimeline({ trace }: { trace: TraceStep[] }) {
  return (
    <ol className="timeline">
      {trace.map((s, i) => {
        const t = traceItem(s);
        return (
          <li key={i}>
            <span className={`node ${t.kind}`}><Icon name={t.icon} size={14} /></span>
            <div className="body"><div className="title">{t.title} <span className="turn">turn {s.turn}</span></div>{t.sub && <div className="sub">{t.sub}</div>}</div>
          </li>
        );
      })}
    </ol>
  );
}

export function ReportView({ report, header }: { report: AgentReport; header?: ReactNode }) {
  const [open, setOpen] = useState<string | null>(null);
  const close = useCallback(() => setOpen(null), []);
  const applicant = useMemo(() => report.findings.filter((f) => f.kind !== "requirement"), [report]);
  const policy = useMemo(() => report.findings.filter((f) => f.kind === "requirement"), [report]);
  const v = report.verification || {}, l = report.limits || {}, u = report.usage || {};
  return (
    <div className="stack" style={{ ["--gap" as string]: "20px" }}>
      {header}
      {report.status !== "completed" && (
        <div className="callout warn"><Icon name="alert" /><div><strong>The assessment stopped early: {humanize(report.stopped_reason)}</strong>{report.error_code && <div className="mono xsmall">{report.error_code}</div>}<div>The findings below are what the server accepted before it stopped.</div></div></div>
      )}
      <div className="findings-split">
        <section>
          <div className="column-head"><h3>Applicant findings</h3><p>What the documents show</p></div>
          {applicant.length ? applicant.map((f) => <ApplicantFinding key={f.id} f={f} open={setOpen} />) : <div className="card empty">No applicant findings were kept.</div>}
        </section>
        <section>
          <div className="column-head"><h3>Policy requirements</h3><p>What the lending policy says, quoted</p></div>
          {policy.length ? policy.map((f) => <RequirementFinding key={f.id} f={f} open={setOpen} />)
            : <div className="card empty">{v.policy_available === false ? "Policy lookup is not available on this server." : "No policy requirements were kept."}</div>}
          <p className="xsmall muted" style={{ marginTop: 10 }}>A found quote shows the text exists in the policy, not that the requirement reads it correctly. Comparing requirements with the applicant is the reviewer's judgement.</p>
        </section>
      </div>
      {report.open_questions.length > 0 && (
        <div className="card card-pad">
          <div className="section-title">Open questions for the reviewer</div>
          <ul className="checklist">{report.open_questions.map((q, i) => <li key={i}><span className="icon warn"><Icon name="alert" size={12} stroke={2.4} /></span><div className="grow">{q}</div></li>)}</ul>
        </div>
      )}
      <div>
        <Disclosure title="Agent steps" hint={`${report.trace.length} steps · ${l.turns_used ?? "—"} turns · ${l.tool_calls_used ?? "—"} tool calls`}>
          <TraceTimeline trace={report.trace} />
        </Disclosure>
        <Disclosure title="Evidence the agent received" hint={`${report.evidence.length} results`}>
          <div className="row">{report.evidence.map((e) => (
            <button key={e.id} className="btn sm" onClick={() => setOpen(e.id)}><span className={`chip${isPolicy(e.id) ? " policy" : ""}`} style={{ pointerEvents: "none" }}>{e.id}</span>{TOOL_LABEL[e.tool] || e.tool}</button>
          ))}</div>
        </Disclosure>
        {report.dropped_findings.length > 0 && (
          <Disclosure title="Findings dropped by the server's checks" hint={`${report.dropped_findings.length} of ${v.findings_submitted ?? "—"} submitted`}>
            {report.dropped_findings.map((f, i) => (
              <div key={i} className="finding dropped"><div className="meta"><Status value={f.reason} tone="bad" /></div><p className="claim">{f.claim}</p><div className="foot"><Chips ids={f.evidence} open={setOpen} /></div></div>
            ))}
          </Disclosure>
        )}
        <Disclosure title="Diagnostics" technical hint={[report.model, u.prompt_tokens !== undefined ? `${(u.prompt_tokens ?? 0) + (u.output_tokens ?? 0)} tokens` : null].filter(Boolean).join(" · ")}>
          <dl className="kv small">
            <dt>Stopped</dt><dd>{humanize(report.stopped_reason)}</dd>
            <dt>Turns</dt><dd>{l.turns_used} of {l.max_turns}</dd>
            <dt>Tool calls</dt><dd>{l.tool_calls_used} of {l.max_tool_calls}{l.tool_calls_refused ? ` (${l.tool_calls_refused} refused)` : ""}</dd>
            <dt>Policy lookups</dt><dd>{v.policy_available ? `${l.policy_lookups_used} of ${l.max_policy_lookups}` : "not available"}</dd>
            <dt>Tokens</dt><dd>{u.prompt_tokens ?? "—"} prompt + {u.output_tokens ?? "—"} output</dd>
            <dt>Elapsed</dt><dd>{ms(report.elapsed_ms)}</dd>
            {v.submit_rejections && v.submit_rejections.length > 0 && <><dt>Rejected submissions</dt><dd>{v.submit_rejections.join(" · ")}</dd></>}
            <dt>Provenance</dt><dd>{report.provenance?.note || "—"}</dd>
          </dl>
          <div style={{ marginTop: 12 }}><RawJson data={report} /></div>
        </Disclosure>
      </div>
      {report.note && <p className="xsmall muted">{report.note}</p>}
      {open && <EvidenceDrawer report={report} id={open} onClose={close} onPick={setOpen} />}
    </div>
  );
}
