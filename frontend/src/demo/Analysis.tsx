import type { BankStatement, SalaryMatch } from "../api/types";
import { Badge, CheckItem, Disclosure, ErrorNotice, Icon, RawJson, Spinner, Status } from "../ui/components";
import { date, humanize, money, ms } from "../ui/format";
import type { Async } from "./session";

const OUTCOME_COPY: Record<string, string> = {
  matched: "A credit equal to the slip's net salary, naming the employer, falls inside the matching window.",
  matched_with_discrepancy: "A credit matches, with discrepancies a reviewer should look at.",
  provisional_match: "A candidate credit was found, but the evidence is incomplete. See the reasons below.",
  ambiguous: "More than one equally good credit. The match deliberately does not choose between them.",
  not_found: "The statement fully covers the window and no qualifying credit exists.",
  inconclusive: "No candidate was found, but the window is not fully readable, so absence is not proven.",
  not_checkable: "The figures needed for matching are missing or unverified.",
};
export const OUTCOME_TONE: Record<string, "good" | "warn" | "bad" | "neutral"> = {
  matched: "good", matched_with_discrepancy: "warn", provisional_match: "warn", ambiguous: "warn", not_found: "bad", inconclusive: "neutral", not_checkable: "neutral",
};

const DAY = 86_400_000;
const toDay = (iso: string | null | undefined) => (iso ? Date.UTC(+iso.slice(0, 4), +iso.slice(5, 7) - 1, +iso.slice(8, 10)) / DAY : null);

/** The matching window against the statement's coverage, with candidate credits. */
function MatchTimeline({ m }: { m: SalaryMatch }) {
  const w = m.window, wc = m.window_coverage;
  const ws = toDay(w?.start), we = toDay(w?.end), ss = toDay(wc?.statement_start), se = toDay(wc?.statement_end), anchor = toDay(w?.anchor);
  if (ws === null || we === null) return null;
  const lo = Math.min(ws, ss ?? ws) - 2, hi = Math.max(we, se ?? we) + 2;
  const W = 900, X = (d: number) => 20 + ((d - lo) / (hi - lo)) * (W - 40);
  const credits = [
    ...(m.amount_only_credits || []).map((c) => ({ ...c, kind: "amount" as const })),
    ...(m.candidates || []).map((c) => ({ ...c, kind: "candidate" as const })),
  ];
  return (
    <svg className="diagram" viewBox={`0 0 ${W} 150`} role="img" aria-label="Matching window and statement coverage">
      {ss !== null && se !== null && (
        <g>
          <rect x={X(ss)} y={34} width={Math.max(2, X(se) - X(ss))} height={12} rx={6} fill="#e6e2da" />
          <text x={X(ss)} y={24} fontSize="11" fill="#677086">Statement {date(wc?.statement_start)} – {date(wc?.statement_end)}</text>
        </g>
      )}
      <rect x={X(ws)} y={66} width={Math.max(2, X(we) - X(ws))} height={28} rx={8} fill="#e3f2ef" stroke="#b9dcd6" />
      <text x={X(ws)} y={60} fontSize="11.5" fontWeight="600" fill="#0a5750">Matching window {date(w?.start)} – {date(w?.end)}</text>
      {anchor !== null && <g><line x1={X(anchor)} x2={X(anchor)} y1={66} y2={104} stroke="#0d6e66" strokeDasharray="3 3" /><text x={X(anchor)} y={120} fontSize="10.5" fill="#0d6e66" textAnchor="middle">pay-period end</text></g>}
      {credits.map((c, i) => {
        const d = toDay(c.date);
        if (d === null) return null;
        const isMatch = m.match && c.transaction === m.match.transaction;
        return (
          <g key={`${c.kind}-${c.transaction}-${i}`}>
            <circle cx={X(d)} cy={80} r={isMatch ? 8 : 6} fill={isMatch ? "#1f7a44" : c.kind === "candidate" ? "#c98a1a" : "#9aa1b0"} stroke="#fff" strokeWidth="2.5" />
            <text x={X(d)} y={142} fontSize="10.5" fill="#3b4660" textAnchor="middle">{date(c.date)}</text>
          </g>
        );
      })}
    </svg>
  );
}

export function MatchPanel({ match, expected, waiting }: { match: Async<SalaryMatch>; expected: string | null; waiting: string | null }) {
  if (waiting) return <div className="card empty"><h4>Salary credit match</h4>{waiting}</div>;
  if (match.state === "idle" || match.state === "loading") return <div className="card card-pad row muted small"><Spinner /> Matching the salary to the statement (deterministic, no model call)…</div>;
  if (match.state === "error") return <ErrorNotice error={match.error} />;
  const m = match.data;
  const tone = OUTCOME_TONE[m.outcome] || "neutral";
  const x = m.match;
  const s = m.salary_slip;
  const cur = s?.currency;
  const others = [...(m.candidates || []).map((c) => ({ ...c, why: "Candidate" })), ...(m.amount_only_credits || []).map((c) => ({ ...c, why: "Same amount, no employer or salary evidence" }))]
    .filter((c) => !x || c.transaction !== x.transaction);
  return (
    <div className="stack" style={{ ["--gap" as string]: "14px" }}>
      <div className={`outcome ${tone} fade-in`}>
        <div className={`mark ${tone}`}><Icon name={tone === "good" ? "check" : tone === "bad" ? "x" : "alert"} size={22} stroke={2.2} /></div>
        <div>
          <div className="xsmall muted" style={{ textTransform: "uppercase", letterSpacing: ".06em", fontWeight: 600 }}>Salary credit match</div>
          <h3>{humanize(m.outcome)}</h3>
          <p>{OUTCOME_COPY[m.outcome] || ""}</p>
        </div>
        <div className="row">
          {m.reasons.map((r) => <Badge key={r} tone={tone === "good" ? "good" : "warn"}>{humanize(r)}</Badge>)}
          {expected && <Badge tone="outline" title="The synthetic fixture's own expected outcome, shown for comparison only">{expected === m.outcome ? "As the fixture expects" : `Fixture expects ${humanize(expected)}`}</Badge>}
        </div>
      </div>
      <article className="card">
        <header className="card-head"><div><h3>Matching evidence</h3><p>Deterministic: exact amount, employer or salary wording, inside the window. No model call.</p></div></header>
        <div className="card-body stack" style={{ ["--gap" as string]: "18px" }}>
          <div>
            <MatchTimeline m={m} />
            <div className="legend"><span><i style={{ background: "#1f7a44", borderRadius: "50%" }} />Matched credit</span><span><i style={{ background: "#c98a1a", borderRadius: "50%" }} />Candidate</span><span><i style={{ background: "#9aa1b0", borderRadius: "50%" }} />Same amount, no supporting evidence</span></div>
          </div>
          <div className="table-wrap"><table className="compare">
            <thead><tr><th /><th>Salary slip</th><th>Bank statement</th><th className="verdict">Check</th></tr></thead>
            <tbody>
              <tr><td>Amount</td>
                <td className="tabular"><b>{money(s?.net_salary, cur)}</b> net{s?.gross_salary ? <span className="muted"> · {money(s.gross_salary, cur)} gross</span> : null}</td>
                <td className="tabular">{x ? <b>{money(x.credit, cur)}</b> : "—"}</td>
                <td className="verdict">{x ? <Status value={x.amount_kind === "net" ? "pass" : "partial"} label={`Equals ${x.amount_kind}`} /> : <Badge>No credit selected</Badge>}</td></tr>
              <tr><td>Employer</td><td>{s?.employer_name || "—"}</td><td className="mono">{x?.description || "—"}</td>
                <td className="verdict">{x ? <Status value={x.employer_evidence === "present" ? "pass" : "partial"} label={x.employer_evidence === "present" ? "Named" : x.salary_keyword ? "Salary wording only" : humanize(x.employer_evidence)} /> : null}</td></tr>
              <tr><td>Timing</td><td>{date(s?.pay_period)} pay period</td><td>{x ? date(x.date) : "—"}</td>
                <td className="verdict">{m.window ? <Badge>{date(m.window.start)} – {date(m.window.end)}</Badge> : null}</td></tr>
              {x && <tr><td>Running balance</td><td className="muted">—</td><td className="tabular small">{x.balance_continuity_detail || humanize(x.balance_continuity)}</td>
                <td className="verdict"><Status value={x.balance_continuity === "pass" ? "pass" : x.balance_continuity === "fail" ? "fail" : "not_checked"} label={x.balance_continuity === "pass" ? "Continuous" : humanize(x.balance_continuity)} /></td></tr>}
              <tr><td>Window coverage</td><td className="muted">—</td><td>{m.window_coverage?.statement_start ? `${date(m.window_coverage.statement_start)} – ${date(m.window_coverage.statement_end)}` : "—"}</td>
                <td className="verdict"><Status value={m.window_coverage?.status === "complete" ? "pass" : "partial"} label={m.window_coverage?.status === "complete" ? "Fully covered" : "Not fully covered"} /></td></tr>
            </tbody>
          </table></div>
          {x && x.discrepancies.length > 0 && <div className="callout warn"><Icon name="alert" /><div><strong>Discrepancies</strong><div>{x.discrepancies.map(humanize).join(" · ")}</div></div></div>}
          {m.window_coverage && m.window_coverage.reasons.length > 0 && <div className="callout warn"><Icon name="alert" /><div><strong>Why the window is not fully covered</strong><div>{m.window_coverage.reasons.map(humanize).join(" · ")}</div></div></div>}
          {others.length > 0 && (
            <div>
              <div className="section-title">Other credits considered</div>
              <div className="table-wrap"><table><tbody>{others.map((c, i) => (
                <tr key={i}><td className="tabular" style={{ whiteSpace: "nowrap" }}>{date(c.date)}</td><td className="mono">{c.description}</td><td className="num">{money(c.credit, cur)}</td><td><Badge tone={c.why === "Candidate" ? "warn" : "neutral"}>{c.why}</Badge></td></tr>
              ))}</tbody></table></div>
            </div>
          )}
          {m.reviewer_flags.length > 0 && <div className="callout warn"><Icon name="eye" /><div><strong>For the reviewer</strong>{m.reviewer_flags.map((f, i) => <div key={i}>{f}</div>)}</div></div>}
          {m.identity && (
            <div className="callout neutral"><Icon name="user" /><div>
              <strong>Identity is not verified. Names on the two documents: {humanize(m.identity.name_comparison).toLowerCase()}.</strong>
              <div>{m.identity.note}</div>
            </div></div>
          )}
          <Disclosure title="Diagnostics" technical hint={ms(match.tookMs)}>
            <dl className="kv small">
              <dt>Window</dt><dd>−{m.window?.days_before} / +{m.window?.days_after} days around {date(m.window?.anchor)}</dd>
              <dt>Candidates</dt><dd>{m.candidates.length} · same-amount credits without evidence {m.amount_only_credits.length}</dd>
              <dt>Submission checks</dt><dd>{m.submission_checks.map((c) => `${humanize(c.name)}: ${c.result}`).join(" · ")}</dd>
              <dt>Provenance</dt><dd>{m.provenance?.note}</dd>
            </dl>
            <div style={{ marginTop: 12 }}><RawJson data={m} /></div>
          </Disclosure>
        </div>
      </article>
    </div>
  );
}

export function StatementOverview({ d, match }: { d: BankStatement; match: SalaryMatch | null }) {
  const rec = d.reconciliation;
  const g = rec?.global_check;
  const agg = d.aggregates;
  const cur = d.currency;
  if (!d.coverage) return null;
  const months = agg ? Object.entries(agg.by_month).sort(([a], [b]) => a.localeCompare(b)) : [];
  // Bar heights are a display scale only; every amount shown is the API's own decimal string.
  const peak = Math.max(1, ...months.flatMap(([, m]) => [Number(m.total_credits), Number(m.total_debits)]));
  const hit = match?.match?.transaction ?? null;
  const candidates = new Set((match?.candidates || []).map((c) => c.transaction));
  const flagged = d.transactions.filter((t) => t.status !== "ok").length;
  return (
    <article className="card">
      <header className="card-head">
        <div><h3>Statement summary</h3><p>{d.period?.start ? `${date(d.period.start)} – ${date(d.period.end)}` : "Statement period not printed"} · {d.transactions.length} transactions · totals computed in Decimal by the server</p></div>
        {rec && <Status value={rec.consistent ? "pass" : g?.result === "fail" ? "fail" : "not_checked"} label={rec.consistent ? "Balances reconcile" : g?.result === "fail" ? "Balances do not reconcile" : "Reconciliation incomplete"} />}
      </header>
      <div className="card-body stack" style={{ ["--gap" as string]: "22px" }}>
        <div className="kpis">
          <div className="stat"><span className="label">Opening balance</span><span className="value">{money(g?.opening, cur)}</span></div>
          <div className="stat"><span className="label">Credits</span><span className="value">{money(agg?.basis.total_credits, cur)}</span><span className="sub">{agg?.basis.credits ?? "—"} transactions</span></div>
          <div className="stat"><span className="label">Debits</span><span className="value">{money(agg?.basis.total_debits, cur)}</span><span className="sub">{agg?.basis.debits ?? "—"} transactions</span></div>
          <div className="stat"><span className="label">Closing balance</span><span className="value">{money(g?.reported_closing, cur)}</span><span className="sub">as printed</span></div>
        </div>
        <div className="two-col">
          {months.length > 0 && (
            <div>
              <div className="spread" style={{ marginBottom: 10 }}>
                <div className="section-title" style={{ margin: 0 }}>Credits and debits by month</div>
                <div className="legend"><span><i style={{ background: "#0e9384" }} />Credits</span><span><i style={{ background: "#b8622f" }} />Debits</span></div>
              </div>
              <div className="bars" role="img" aria-label={`Monthly credits and debits: ${months.map(([m, t]) => `${date(m)} credits ${t.total_credits}, debits ${t.total_debits}`).join("; ")}`}>
                {months.map(([m, t]) => (
                  <div key={m} className="month" tabIndex={0}>
                    <span className="tip">{date(m)}<br />Credits {money(t.total_credits, cur)}<br />Debits {money(t.total_debits, cur)}</span>
                    <div className="pair">
                      <div className="bar credit" style={{ height: `${Math.max(2, (Number(t.total_credits) / peak) * 132)}px` }} />
                      <div className="bar debit" style={{ height: `${Math.max(2, (Number(t.total_debits) / peak) * 132)}px` }} />
                    </div>
                  </div>
                ))}
              </div>
              <div className="bar-labels">{months.map(([m]) => <span key={m}>{date(m)}</span>)}</div>
            </div>
          )}
          {rec && (
            <div>
              <div className="section-title">Reconciliation</div>
              <ul className="checklist">
                <CheckItem ok={g?.result === "pass" ? true : g?.result === "fail" ? false : null} title="Opening + credits − debits = closing"
                  detail={g?.result === "not_checked" ? `Not checked${g.reason ? `: ${g.reason}` : ""}` : g ? `${money(g.opening, cur)} + ${money(g.total_credits, cur)} − ${money(g.total_debits, cur)} = ${money(g.computed_closing, cur)}; printed ${money(g.reported_closing, cur)}` : undefined} />
                {rec.running && <CheckItem ok={rec.running.failed.length ? false : rec.running.not_checked.length ? null : true}
                  title="Running balance after every transaction" detail={`${rec.running.passed} of ${rec.running.checked} passed${rec.running.failed.length ? ` · ${rec.running.failed.length} failed` : ""}${rec.running.not_checked.length ? ` · ${rec.running.not_checked.length} not checked` : ""}`} />}
                {rec.page_transitions && rec.page_transitions.checked + rec.page_transitions.not_checked.length > 0 && <CheckItem ok={rec.page_transitions.failed.length ? false : rec.page_transitions.not_checked.length ? null : true}
                  title="Balance carried across pages" detail={`${rec.page_transitions.passed} of ${rec.page_transitions.checked} passed`} />}
              </ul>
              <p className="xsmall muted" style={{ marginTop: 8 }}>Reconciliation shows the printed figures agree with each other. It does not show the document is authentic or complete.</p>
            </div>
          )}
        </div>
        <div>
          <div className="spread" style={{ marginBottom: 10 }}>
            <div className="section-title" style={{ margin: 0 }}>Transactions</div>
            <span className="xsmall muted">{hit !== null ? "Matched salary credit highlighted" : candidates.size ? "Candidate credits highlighted" : ""}{flagged ? ` · ${flagged} row${flagged === 1 ? "" : "s"} need attention` : ""}</span>
          </div>
          <div className="table-wrap scroll"><table>
            <thead><tr><th>Date</th><th>Description</th><th className="num">Debit</th><th className="num">Credit</th><th className="num">Balance</th><th /></tr></thead>
            <tbody>{d.transactions.map((t) => (
              <tr key={t.index} className={t.index === hit ? "hit" : candidates.has(t.index) ? "candidate" : t.status !== "ok" ? "flag" : ""}>
                <td className="tabular" style={{ whiteSpace: "nowrap" }}>{t.date ? date(t.date) : t.date_raw || "—"}</td><td>{t.description}</td>
                <td className="num">{t.debit ? money(t.debit) : ""}</td><td className="num">{t.credit ? money(t.credit) : ""}</td><td className="num">{money(t.balance)}</td>
                <td>{t.index === hit ? <Badge tone="good">Salary credit</Badge> : candidates.has(t.index) ? <Badge tone="warn">Candidate</Badge> : t.status !== "ok" ? <span title={t.issue || undefined}><Status value={t.status} /></span> : null}</td>
              </tr>
            ))}</tbody>
          </table></div>
        </div>
      </div>
    </article>
  );
}
