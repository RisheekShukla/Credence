import { useRef, useState, type ReactNode } from "react";
import type { BankStatement, ServiceStatus, SalarySlip, SlipField } from "../api/types";
import { Badge, CheckItem, Disclosure, ErrorBoundary, ErrorNotice, Field, Icon, RawJson, Spinner, Status } from "../ui/components";
import { date, dateTime, humanize, money, ms } from "../ui/format";
import type { DemoCase } from "../data";
import type { RecordedMeta } from "../data";
import { SHOWCASE } from "../mode";
import type { Async, Origin } from "./session";

/** Where a result came from. Recorded and live are never styled alike. */
export function OriginBadge({ origin }: { origin?: Origin }) {
  if (!origin) return null;
  if (origin.kind === "recorded") return <Badge tone="warn" title={`${origin.meta.source} · commit ${origin.meta.commit}`}><Icon name="clock" size={12} /> Recorded run</Badge>;
  if (origin.kind === "upload") return <Badge tone="info"><Icon name="doc" size={12} /> Your upload · live</Badge>;
  return <Badge tone="good"><i className="dot" /> Live · {origin.variant}</Badge>;
}

/** Where and when a recorded response was saved. Shown with every recorded result. */
export function RecordedNote({ meta, what = "Recorded" }: { meta: RecordedMeta; what?: string }) {
  return (
    <div className="provenance"><Icon name="clock" size={14} /><span>{what} on {dateTime(meta.recorded_at)} by the live API (<span className="mono">{meta.source}</span>, commit {meta.commit}{meta.model ? `, ${meta.model}` : ""}). Nothing was called now.</span></div>
  );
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
      <button type="button" className="btn sm" disabled={disabled} onClick={() => input.current?.click()}><Icon name="doc" size={14} /> {label}</button>
    </>
  );
}

/** The PDF itself, shown by the browser's own viewer next to what was extracted from it. */
function Paper({ url, name }: { url: string | null; name: string }) {
  return (
    <div className="paper">
      <div className="paper-bar"><span>Source document</span>{url && <span className="mono">{name}</span>}</div>
      {url
        ? <iframe title={`Preview of ${name}`} src={`${url}#toolbar=0&navpanes=0&view=FitH`} />
        : <div className="empty"><h4>No document yet</h4>Upload a synthetic PDF to see it here.</div>}
    </div>
  );
}

const fileName = (url: string | null | undefined) => (url ? url.split("/").pop() || url : "");

function FieldValue({ f, currency, money: isMoney }: { f?: SlipField; currency?: string | null; money?: boolean }) {
  if (!f || f.missing) return <Badge tone="warn">Not printed</Badge>;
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
    <div className="extract">
      <div className="extract-head">
        <div><h3>Salary slip</h3><p>A model transcribes each value and cites its line. The server checks the value is printed there.</p></div>
        <OriginBadge origin={chosen} />
      </div>
      <div className="stack" style={{ ["--gap" as string]: "14px" }}>
        {c && (
          <div className="source-toggle">
            <SourceOption selected={chosen?.kind === "recorded"} disabled={!recorded || busy}
              title="Recorded run" cost={<Badge tone="outline">No model call</Badge>}
              detail={recorded ? `Saved API response from benchmark ${recorded.label}${recorded.variant === "scanned" ? " (scanned variant)" : ""}.` : "No successful recording exists for this slip."}
              onClick={() => recorded && onLoad({ kind: "recorded", meta: recorded })} />
            <SourceOption selected={chosen?.kind === "live"} disabled={SHOWCASE || !llm || busy || !liveFile}
              title="Process live" cost={<Badge tone="warn">1 Gemini call</Badge>}
              detail={SHOWCASE ? "Available when you run the project locally." : llm ? <>Extract the {variant} PDF now{variant === "scanned" ? " with OCR" : ""}.</> : "The service has no LLM configured."}
              onClick={() => liveFile && onLoad({ kind: "live", variant, file: liveFile })} />
          </div>
        )}
        {!SHOWCASE && <div className="spread">
          {c?.slip.files.scanned ? (
            <div className="row xsmall muted">Live source
              {(["native", "scanned"] as const).map((v) => (
                <label key={v} className="check xsmall"><input type="radio" name={`variant-${c.id}`} checked={variant === v} onChange={() => setVariant(v)} /> {v === "native" ? "Native PDF" : "Scanned (OCR)"}</label>
              ))}
            </div>
          ) : <span />}
          <UploadButton label="Upload a synthetic slip" onFile={onUpload} disabled={busy || !llm} />
        </div>}
        {slip.state === "idle" && <div className="empty"><h4>Choose how to read this slip</h4>{c ? "Open the recorded run, or process the PDF live." : "Uploading a slip uses one Gemini call."}</div>}
        {slip.state === "loading" && <Loading label={slip.origin?.kind === "recorded" ? "Loading the recorded response…" : "Extracting with one Gemini call…"} />}
        {slip.state === "error" && <ErrorNotice error={slip.error} />}
        {slip.state === "ready" && <ErrorBoundary inline label="The salary slip"><SlipResult d={slip.data} tookMs={slip.tookMs} origin={slip.origin} /></ErrorBoundary>}
      </div>
    </div>
  );
}

function SlipResult({ d, tookMs, origin }: { d: SalarySlip; tookMs: number; origin?: Origin }) {
  const f = d.fields || {};
  const cur = f.currency?.normalized ?? f.currency?.value ?? null;
  const rec = d.reconciliation;
  if (d.status === "no_text") {
    return <div className="callout warn"><Icon name="alert" /><div><strong>No readable text</strong><div>No text was found on any page, so nothing was sent to the model.</div></div></div>;
  }
  if (d.document_type !== "salary_slip") {
    return <div className="callout warn"><Icon name="alert" /><div><strong>Not a salary slip</strong><div>{d.document_type_reason || "The document was rejected as another document type."}</div></div></div>;
  }
  const ref = (k: string) => f[k]?.source?.ref ?? null;
  const items = d.earnings.length + d.deductions.length;
  return (
    <div className="stack fade-in" style={{ ["--gap" as string]: "16px" }}>
      {origin?.kind === "recorded" && (
        <div className="provenance"><Icon name="clock" size={14} /><span>Recorded on {dateTime(origin.meta.recorded_at)} by the live API (<span className="mono">{origin.meta.source}</span>, commit {origin.meta.commit}{origin.meta.model ? `, ${origin.meta.model}` : ""}). Nothing was called now.</span></div>
      )}
      <div className="row">
        <Status value={d.status} dot />
        {rec && <Status value={rec.reconciled ? "pass" : "fail"} label={rec.reconciled ? "Printed figures reconcile" : "Printed figures do not reconcile"} />}
        <span className="xsmall muted">{d.document.pages} page{d.document.pages === 1 ? "" : "s"} · {d.document.pages_ocr ? "read by OCR" : "native text"}</span>
      </div>
      <div className="field-grid">
        <Field label="Employee" source={ref("employee_name")}><FieldValue f={f.employee_name} /></Field>
        <Field label="Employer" source={ref("employer_name")}><FieldValue f={f.employer_name} /></Field>
        <Field label="Pay period" source={ref("pay_period")}><span>{f.pay_period && !f.pay_period.missing ? date(f.pay_period.normalized) : "—"}</span>{f.pay_period?.verified === false && <Badge tone="bad">Unverified</Badge>}</Field>
        <Field label="Gross salary" source={ref("gross_salary")}><FieldValue f={f.gross_salary} currency={cur} money /></Field>
        <Field label="Total deductions" source={ref("total_deductions")}><FieldValue f={f.total_deductions} currency={cur} money /></Field>
        <Field label="Net salary" source={ref("net_salary")} total><FieldValue f={f.net_salary} currency={cur} money /></Field>
      </div>
      {(d.issues?.length > 0 || d.missing_fields?.length > 0) && (
        <div className="callout warn"><Icon name="alert" /><div>
          {d.missing_fields?.length > 0 && <div><strong>Missing:</strong> {d.missing_fields.map(humanize).join(", ")}</div>}
          {d.issues?.map((i, n) => <div key={n}>{typeof i === "string" ? i : JSON.stringify(i)}</div>)}
        </div></div>
      )}
      {rec && rec.checks.length > 0 && (
        <div>
          <div className="section-title">Arithmetic on the printed figures</div>
          <ul className="checklist">
            {rec.checks.map((ch) => (
              <CheckItem key={ch.name} ok={ch.result === "pass" ? true : ch.result === "fail" ? false : null} title={humanize(ch.name)}
                detail={ch.result === "pass" ? `${money(ch.computed, cur)} computed = ${money(ch.reported, cur)} printed`
                  : ch.result === "fail" ? `computed ${money(ch.computed, cur)}, printed ${money(ch.reported, cur)}, difference ${money(ch.difference, cur)}`
                  : `Not checked: ${ch.reason || "an operand is missing or unverified"}`} />
            ))}
          </ul>
        </div>
      )}
      <div>
        <Disclosure title="Earnings and deductions" hint={`${items} line item${items === 1 ? "" : "s"}`}>
          <div className="grid g2">
            {[["Earnings", d.earnings], ["Deductions", d.deductions]].map(([title, list]) => (
              <div key={title as string}>
                <div className="section-title">{title as string}</div>
                <div className="table-wrap"><table><tbody>
                  {(list as SalarySlip["earnings"]).map((i, n) => (
                    <tr key={n} className={i.label_verified && i.amount_verified ? "" : "flag"}><td>{i.label}</td><td className="num">{money(i.normalized ?? i.amount, cur)}</td></tr>
                  ))}
                  {(list as SalarySlip["earnings"]).length === 0 && <tr><td className="muted">None printed</td></tr>}
                </tbody></table></div>
              </div>
            ))}
          </div>
        </Disclosure>
        <Disclosure title="Diagnostics" technical hint={d.generation?.model || ""}>
          <dl className="kv small">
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
    <div className="extract">
      <div className="extract-head">
        <div><h3>Bank statement</h3><p>Parsed by code: column map, dates, running balances. No model call.</p></div>
        <OriginBadge origin={chosen} />
      </div>
      <div className="stack" style={{ ["--gap" as string]: "14px" }}>
        {chosen?.kind === "recorded" && statement.state === "ready" && <RecordedNote meta={chosen.meta} />}
        {!SHOWCASE && <div className="row">
          {c && (
            <button className="btn sm" disabled={busy} onClick={() => onLoad({ kind: "live", variant: "native", file: c.statement.files.native })}>
              <Icon name="refresh" size={14} /> Parse again <span className="cost">no model call</span>
            </button>
          )}
          <UploadButton label="Upload a synthetic statement" onFile={onUpload} disabled={busy} />
        </div>}
        {statement.state === "idle" && <div className="empty"><h4>No statement yet</h4>Upload a synthetic statement PDF.</div>}
        {statement.state === "loading" && <Loading label={statement.origin?.kind === "recorded" ? "Loading the recorded response…" : "Parsing the statement…"} />}
        {statement.state === "error" && <ErrorNotice error={statement.error} />}
        {statement.state === "ready" && <ErrorBoundary inline label="The bank statement"><StatementResult d={statement.data} tookMs={statement.tookMs} recorded={statement.origin?.kind === "recorded"} /></ErrorBoundary>}
      </div>
    </div>
  );
}

const NOT_READ: Record<string, [string, string]> = {
  no_text: ["No readable text", "No text was found on any page, so there is nothing to parse."],
  not_a_bank_statement: ["Not a bank statement", "No transaction table with date, amount and balance columns was found in this document."],
};

function StatementResult({ d, tookMs, recorded }: { d: BankStatement; tookMs: number; recorded?: boolean }) {
  const cov = d.coverage, rec = d.reconciliation, f = d.fields || {};
  // The server returns no coverage block when the document was not read as a statement.
  if (!cov) {
    const [title, text] = NOT_READ[d.status] || [humanize(d.status), "The document could not be read as a bank statement."];
    return (
      <div className="stack fade-in" style={{ ["--gap" as string]: "12px" }}>
        <div className="callout warn"><Icon name="alert" /><div><strong>{title}</strong><div>{text}</div></div></div>
        <Disclosure title="Diagnostics" technical hint={ms(d.timings_ms?.total)}><RawJson data={d} /></Disclosure>
      </div>
    );
  }
  const g = rec?.global_check;
  const cur = d.currency;
  return (
    <div className="stack fade-in" style={{ ["--gap" as string]: "16px" }}>
      <div className="row">
        <Status value={d.status} dot />
        {rec && <Status value={rec.consistent ? "pass" : cov.completeness === "complete" ? "fail" : "not_checked"} label={rec.consistent ? "Balances reconcile" : g?.result === "fail" ? "Balances do not reconcile" : "Reconciliation incomplete"} />}
        <span className="xsmall muted">{d.document.pages} page{d.document.pages === 1 ? "" : "s"} · {d.transactions.length} transactions{d.document.pages_ocr ? " · read by OCR" : ""}</span>
      </div>
      {d.unfinished?.length > 0 && <div className="callout warn"><Icon name="alert" /><div>Unfinished: {d.unfinished.map((u) => `${humanize(u.stage)} (${u.detail})`).join("; ")}</div></div>}
      <div className="field-grid">
        <Field label="Account holder">{f.account_holder?.value || "—"}</Field>
        <Field label="Account">{f.account_number?.value || "—"}</Field>
        <Field label="Statement period">{d.period?.start ? `${date(d.period.start)} – ${date(d.period.end)}` : "—"}</Field>
        <Field label="Rows read"><Status value={cov.completeness} label={cov.completeness === "complete" ? "Every row parsed" : "Partly read"} /></Field>
        <Field label="Opening balance">{money(g?.opening, cur)}</Field>
        <Field label="Closing balance, as printed" total>{money(g?.reported_closing, cur)}</Field>
      </div>
      {cov.completeness !== "complete" && (
        <div className="callout warn"><Icon name="alert" /><div><strong>Not every row could be read</strong>
          <div>{cov.unparsed_rows.length} unparsed · {cov.transactions_ambiguous} ambiguous{cov.reasons.length ? ` · ${cov.reasons.map(humanize).join(", ")}` : ""}. Checks that touch these rows are reported as not checked.</div></div></div>
      )}
      <p className="small muted">The transactions, totals and salary match are in the Analysis step.</p>
      <Disclosure title="Diagnostics" technical hint={`${ms(d.timings_ms?.total)} on the server`}>
        <dl className="kv small">
          <dt>Layout</dt><dd>{d.layout || "—"} · dates {d.date_format || "—"}</dd>
          <dt>Pages</dt><dd>{d.document.pages_native} native, {d.document.pages_ocr} OCR</dd>
          <dt>Rows</dt><dd>{cov.transactions_ok} ok · {cov.transactions_ambiguous} ambiguous · {cov.unparsed_rows.length} unparsed · {cov.suspected_skipped_rows} suspected skipped</dd>
          <dt>Note</dt><dd>{cov.note}</dd>
          <dt>{recorded ? "Load time" : "Round trip"}</dt><dd>{ms(tookMs)}</dd>
        </dl>
        <div style={{ marginTop: 12 }}><RawJson data={d} /></div>
      </Disclosure>
    </div>
  );
}

/** Documents step: one document at a time, the PDF on the left and what was read from it on the right. */
export function DocumentsStage({ c, slip, statement, service, onLoadSlip, onLoadStatement, onUpload }: {
  c: DemoCase | null; slip: Async<SalarySlip>; statement: Async<BankStatement>; service: ServiceStatus | null;
  onLoadSlip: (how: Origin) => void; onLoadStatement: (how: Origin) => void; onUpload: (kind: "slip" | "statement", f: File) => void;
}) {
  const [doc, setDoc] = useState<"slip" | "statement">("slip");
  const urlOf = (a: Async<unknown>, fallback: string | undefined, recorded?: string) => {
    const o = a.state !== "idle" ? a.origin : undefined;
    if (o?.kind === "upload") return o.preview ?? null;
    if (o?.kind === "live") return o.file;
    if (o?.kind === "recorded") return recorded ?? fallback ?? null;
    return fallback ?? null;
  };
  const recordedVariant = slip.state !== "idle" && slip.origin?.kind === "recorded" ? slip.origin.meta.variant : null;
  const slipUrl = urlOf(slip, c?.slip.files.native, recordedVariant === "scanned" ? c?.slip.files.scanned : c?.slip.files.native);
  const stmtUrl = urlOf(statement, c?.statement.files.native);
  const upName = (a: Async<unknown>) => (a.state !== "idle" && a.origin?.kind === "upload" ? a.origin.file : null);
  const tick = (a: Async<unknown>) => (a.state === "ready" ? <Icon name="check" size={14} stroke={2.4} /> : a.state === "loading" ? <Spinner /> : a.state === "error" ? <Icon name="alert" size={14} /> : null);
  return (
    <div>
      <div className="spread">
        <div className="segmented" role="tablist" aria-label="Document">
          <button role="tab" aria-selected={doc === "slip"} className={doc === "slip" ? "on" : ""} onClick={() => setDoc("slip")}><Icon name="doc" size={15} /> Salary slip {tick(slip)}</button>
          <button role="tab" aria-selected={doc === "statement"} className={doc === "statement" ? "on" : ""} onClick={() => setDoc("statement")}><Icon name="bank" size={15} /> Bank statement {tick(statement)}</button>
        </div>
        <span className="xsmall muted">Synthetic documents only</span>
      </div>
      <div className="docview">
        {doc === "slip"
          ? <><Paper url={slipUrl} name={upName(slip) || fileName(slipUrl)} /><SlipCard c={c} slip={slip} service={service} onLoad={onLoadSlip} onUpload={(f) => onUpload("slip", f)} /></>
          : <><Paper url={stmtUrl} name={upName(statement) || fileName(stmtUrl)} /><StatementCard c={c} statement={statement} onLoad={onLoadStatement} onUpload={(f) => onUpload("statement", f)} /></>}
      </div>
    </div>
  );
}
