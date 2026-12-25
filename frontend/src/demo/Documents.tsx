import { useRef, useState, type ReactNode } from "react";
import type { BankStatement, ServiceStatus, SalarySlip, SlipField } from "../api/types";
import { Badge, CheckItem, Disclosure, ErrorNotice, Field, Icon, RawJson, Spinner, Status } from "../ui/components";
import { date, dateTime, humanize, money, ms } from "../ui/format";
import type { DemoCase } from "../data";
import type { Async, Origin } from "./session";

export function OriginBadge({ origin }: { origin?: Origin }) {
  if (!origin) return null;
  if (origin.kind === "recorded") return <Badge tone="warn" title={`${origin.meta.source} · commit ${origin.meta.commit}`}><Icon name="clock" size={12} /> Recorded run</Badge>;
  if (origin.kind === "upload") return <Badge tone="info"><Icon name="doc" size={12} /> Your upload</Badge>;
  return <Badge tone="good"><i className="dot" /> Live · {origin.variant}</Badge>;
}

function Loading({ label }: { label: string }) {
  return (
    <div className="stack fade-in" style={{ ["--gap" as string]: "10px" }}>
      <div className="row small muted"><Spinner /> {label}</div>
      <div className="skeleton" style={{ width: "70%" }} /><div className="skeleton" style={{ width: "45%" }} /><div className="skeleton" style={{ width: "60%" }} />
    </div>
  );
}

function SourceOption({ selected, disabled, title, detail, onClick, cost }: { selected: boolean; disabled?: boolean; title: string; detail: ReactNode; onClick: () => void; cost: ReactNode }) {
  return (
    <button type="button" className={`source-option${selected ? " selected" : ""}`} disabled={disabled} onClick={onClick}>
      <div className="spread"><b>{title}</b>{cost}</div>
      <span>{detail}</span>
    </button>
  );
}

function UploadButton({ label, onFile, disabled }: { label: string; onFile: (f: File) => void; disabled?: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input ref={input} type="file" accept="application/pdf,.pdf" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ""; }} />
      <button type="button" className="btn ghost sm" disabled={disabled} onClick={() => input.current?.click()}><Icon name="doc" size={15} /> {label}</button>
    </>
  );
}

const FIELD_LABEL: Record<string, string> = {
  employer_name: "Employer", employee_name: "Employee", employee_id: "Employee ID", pay_period: "Pay period",
  currency: "Currency", gross_salary: "Gross salary", total_deductions: "Total deductions", net_salary: "Net salary",
};

function FieldValue({ f, currency, money: isMoney }: { f?: SlipField; currency?: string | null; money?: boolean }) {
  if (!f || f.missing) return <Badge tone="warn">Not on the slip</Badge>;
  return (
    <>
      <span>{isMoney ? money(f.normalized ?? f.value, currency) : f.value}</span>
      {f.verified === false && <Badge tone="bad" title={f.issue || "not found on the cited line"}>Unverified</Badge>}
    </>
  );
}

export function SlipCard({ c, slip, service, onLoad, onUpload }: {
  c: DemoCase | null; slip: Async<SalarySlip>; service: ServiceStatus | null;
  onLoad: (how: Origin) => void; onUpload: (f: File) => void;
}) {
  const [variant, setVariant] = useState<"native" | "scanned">("native");
  const busy = slip.state === "loading";
  const recorded = c?.slip.recorded ?? null;
  const llm = service?.llm_configured ?? false;
  const chosen = slip.state !== "idle" ? slip.origin : undefined;
  const liveFile = c ? (variant === "scanned" ? c.slip.files.scanned : c.slip.files.native) : undefined;

  return (
    <article className="card doc-card">
      <header className="card-head">
        <div className="row"><span className="capability-icon"><Icon name="doc" /></span><div><h3>Salary slip</h3><p>The model transcribes each value with the line it came from; the server verifies it.</p></div></div>
        <OriginBadge origin={chosen} />
      </header>
      <div className="card-body stack" style={{ ["--gap" as string]: "16px" }}>
        {c && (
          <div className="source-toggle">
            <SourceOption selected={chosen?.kind === "recorded"} disabled={!recorded || busy}
              title="Recorded run" cost={<Badge tone="outline">No model call</Badge>}
              detail={recorded ? `Real response saved by the benchmark ${recorded.label}, ${dateTime(recorded.recorded_at)}, commit ${recorded.commit}${recorded.variant === "scanned" ? " (scanned variant)" : ""}.` : "No successful recording for this slip."}
              onClick={() => recorded && onLoad({ kind: "recorded", meta: recorded })} />
            <SourceOption selected={chosen?.kind === "live"} disabled={!llm || busy || !liveFile}
              title="Process live" cost={<Badge tone="warn">1 Gemini call</Badge>}
              detail={llm ? <>Extract the {variant} PDF now through the API{variant === "scanned" ? " with OCR" : ""}.</> : "The service has no LLM configured."}
              onClick={() => liveFile && onLoad({ kind: "live", variant, file: liveFile })} />
          </div>
        )}
        <div className="spread">
          {c?.slip.files.scanned ? (
            <div className="row xsmall muted">Live source:
              {(["native", "scanned"] as const).map((v) => (
                <label key={v} className="check xsmall"><input type="radio" name={`variant-${c.id}`} checked={variant === v} onChange={() => setVariant(v)} /> {v === "native" ? "Native PDF" : "Scanned (OCR)"}</label>
              ))}
            </div>
          ) : <span />}
          <UploadButton label="Use your own synthetic slip" onFile={onUpload} disabled={busy || !llm} />
        </div>
        {slip.state === "idle" && <div className="empty"><h4>Choose a source</h4>Nothing is processed until you pick one.</div>}
        {slip.state === "loading" && <Loading label={slip.origin?.kind === "recorded" ? "Loading the recorded response…" : "Extracting with one Gemini call…"} />}
        {slip.state === "error" && <ErrorNotice error={slip.error} />}
        {slip.state === "ready" && <SlipResult d={slip.data} tookMs={slip.tookMs} origin={slip.origin} />}
      </div>
    </article>
  );
}

function SlipResult({ d, tookMs, origin }: { d: SalarySlip; tookMs: number; origin?: Origin }) {
  const f = d.fields || {};
  const cur = f.currency?.normalized ?? f.currency?.value ?? null;
  const rec = d.reconciliation;
  if (d.document_type !== "salary_slip") {
    return <div className="callout warn"><Icon name="alert" /><div><strong>Not a salary slip</strong><div>{d.document_type_reason || "The document was rejected as another document type."}</div></div></div>;
  }
  return (
    <div className="stack fade-in" style={{ ["--gap" as string]: "18px" }}>
      {origin?.kind === "recorded" && (
        <div className="recorded-note"><Icon name="clock" size={14} /><span>Recorded response from <span className="mono">{origin.meta.source}</span> (commit {origin.meta.commit}{origin.meta.model ? `, ${origin.meta.model}` : ""}). It was produced by the live API at that time; nothing was called now.</span></div>
      )}
      <div className="spread">
        <div className="row"><Status value={d.status} dot /><span className="xsmall muted">{d.document.pages} page{d.document.pages === 1 ? "" : "s"} · {d.document.pages_ocr ? "OCR" : "native text"}</span></div>
        {rec && <Status value={rec.reconciled ? "pass" : "fail"} label={rec.reconciled ? "Figures reconcile" : "Figures do not reconcile"} />}
      </div>
      <div className="field-grid">
        <Field label="Employee"><FieldValue f={f.employee_name} /></Field>
        <Field label="Employer"><FieldValue f={f.employer_name} /></Field>
        <Field label="Pay period"><span>{f.pay_period && !f.pay_period.missing ? date(f.pay_period.normalized) : "—"}</span>{f.pay_period?.verified === false && <Badge tone="bad">Unverified</Badge>}</Field>
        <Field label="Gross salary"><FieldValue f={f.gross_salary} currency={cur} money /></Field>
        <Field label="Deductions"><FieldValue f={f.total_deductions} currency={cur} money /></Field>
        <Field label="Net salary" large><FieldValue f={f.net_salary} currency={cur} money /></Field>
      </div>
      {(d.issues?.length > 0 || d.missing_fields?.length > 0) && (
        <div className="callout warn"><Icon name="alert" /><div>
          {d.missing_fields?.length > 0 && <div>Missing: {d.missing_fields.map(humanize).join(", ")}</div>}
          {d.issues?.map((i, n) => <div key={n}>{typeof i === "string" ? i : JSON.stringify(i)}</div>)}
        </div></div>
      )}
      <div>
        <Disclosure title="Earnings, deductions and checks" hint={`${d.earnings.length + d.deductions.length} line items`}>
          <ul className="checklist">
            {(rec?.checks || []).map((ch) => (
              <CheckItem key={ch.name} ok={ch.result === "pass" ? true : ch.result === "fail" ? false : null} title={humanize(ch.name)}
                detail={ch.result === "pass" ? `${money(ch.computed, cur)} computed = ${money(ch.reported, cur)} printed` : ch.reason || `computed ${money(ch.computed, cur)}, printed ${money(ch.reported, cur)}`} />
            ))}
          </ul>
          <div className="grid g2" style={{ marginTop: 14 }}>
            {[["Earnings", d.earnings], ["Deductions", d.deductions]].map(([title, items]) => (
              <div key={title as string}>
                <div className="section-title">{title as string}</div>
                <div className="table-wrap"><table><tbody>
                  {(items as SalarySlip["earnings"]).map((i, n) => (
                    <tr key={n} className={i.label_verified && i.amount_verified ? "" : "flag"}><td>{i.label}</td><td className="num">{money(i.normalized ?? i.amount, cur)}</td></tr>
                  ))}
                  {(items as SalarySlip["earnings"]).length === 0 && <tr><td className="muted">None printed</td></tr>}
                </tbody></table></div>
              </div>
            ))}
          </div>
        </Disclosure>
        <Disclosure title="Technical diagnostics" technical hint={d.generation?.model || ""}>
          <dl className="kv small">
            <dt>Source lines</dt><dd>{Object.entries(f).map(([k, v]) => v?.source ? `${FIELD_LABEL[k] || k} ${v.source.ref}` : null).filter(Boolean).join(" · ")}</dd>
            <dt>Model</dt><dd>{d.generation?.model || "—"} · finish {d.generation?.finish_reason || "—"}</dd>
            <dt>Tokens</dt><dd>{d.generation?.usage ? `${d.generation.usage.prompt_tokens} prompt + ${d.generation.usage.output_tokens} output` : "—"}</dd>
            <dt>Server time</dt><dd>{ms(d.timings_ms?.total)}</dd>
            <dt>{origin?.kind === "recorded" ? "Load time" : "Round trip"}</dt><dd>{ms(tookMs)}</dd>
          </dl>
          <div style={{ marginTop: 12 }}><RawJson data={d} /></div>
        </Disclosure>
      </div>
    </div>
  );
}

export function StatementCard({ c, statement, onLoad, onUpload }: {
  c: DemoCase | null; statement: Async<BankStatement>; onLoad: (how: Origin) => void; onUpload: (f: File) => void;
}) {
  const busy = statement.state === "loading";
  const chosen = statement.state !== "idle" ? statement.origin : undefined;
  return (
    <article className="card doc-card">
      <header className="card-head">
        <div className="row"><span className="capability-icon"><Icon name="bank" /></span><div><h3>Bank statement</h3><p>Parsed deterministically: column map, dates, balances. No model call.</p></div></div>
        <OriginBadge origin={chosen} />
      </header>
      <div className="card-body stack" style={{ ["--gap" as string]: "16px" }}>
        <div className="spread">
          {c ? (
            <button className="btn sm" disabled={busy} onClick={() => onLoad({ kind: "live", variant: "native", file: c.statement.files.native })}>
              <Icon name="refresh" size={14} /> Extract again <span className="cost">Deterministic</span>
            </button>
          ) : <span />}
          <UploadButton label="Use your own synthetic statement" onFile={onUpload} disabled={busy} />
        </div>
        {statement.state === "idle" && <div className="empty"><h4>No statement yet</h4>Upload a synthetic statement PDF.</div>}
        {statement.state === "loading" && <Loading label="Parsing the statement…" />}
        {statement.state === "error" && <ErrorNotice error={statement.error} />}
        {statement.state === "ready" && <StatementResult d={statement.data} tookMs={statement.tookMs} />}
      </div>
    </article>
  );
}

function StatementResult({ d, tookMs }: { d: BankStatement; tookMs: number }) {
  const cov = d.coverage, rec = d.reconciliation, f = d.fields || {};
  return (
    <div className="stack fade-in" style={{ ["--gap" as string]: "18px" }}>
      <div className="spread">
        <div className="row"><Status value={d.status} dot /><span className="xsmall muted">{d.document.pages} pages · {d.transactions.length} transactions</span></div>
        {rec && <Status value={rec.consistent ? "pass" : "fail"} label={rec.consistent ? "Balances reconcile" : "Balances do not reconcile"} />}
      </div>
      {d.unfinished?.length > 0 && <div className="callout warn"><Icon name="alert" /><div>Unfinished: {d.unfinished.map((u) => `${humanize(u.stage)} (${u.detail})`).join("; ")}</div></div>}
      <div className="field-grid">
        <Field label="Account holder">{f.account_holder?.value || "—"}</Field>
        <Field label="Account">{f.account_number?.value || "—"}</Field>
        <Field label="Statement period">{d.period ? `${date(d.period.start)} – ${date(d.period.end)}` : "—"}</Field>
        <Field label="Read completely"><Status value={cov.completeness} /></Field>
      </div>
      <Disclosure title="Technical diagnostics" technical hint={`${ms(d.timings_ms?.total)} on the server`}>
        <dl className="kv small">
          <dt>Layout</dt><dd>{d.layout || "—"} · dates {d.date_format || "—"}</dd>
          <dt>Pages</dt><dd>{d.document.pages_native} native, {d.document.pages_ocr} OCR</dd>
          <dt>Coverage</dt><dd>{cov.transactions_ok} ok · {cov.transactions_ambiguous} ambiguous · {cov.unparsed_rows.length} unparsed · {cov.suspected_skipped_rows} suspected skipped</dd>
          <dt>Coverage note</dt><dd>{cov.note}</dd>
          <dt>Round trip</dt><dd>{ms(tookMs)}</dd>
        </dl>
        <div style={{ marginTop: 12 }}><RawJson data={d} /></div>
      </Disclosure>
    </div>
  );
}
