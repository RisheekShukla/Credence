import type { BankStatement, SalaryMatch } from "../api/types";
import { Badge, CheckItem, Disclosure, ErrorNotice, Icon, RawJson, Spinner, Status } from "../ui/components";
import { date, humanize, money, ms } from "../ui/format";
import type { Async } from "./session";

export function StatementOverview({ d }: { d: BankStatement }) {
  const g = d.reconciliation?.global_check;
  const agg = d.aggregates;
  const cur = d.currency;
  const months = agg ? Object.entries(agg.by_month).sort(([a], [b]) => a.localeCompare(b)) : [];
  // Bar heights are a display scale only; the amounts shown are the API's own decimal strings.
  const peak = Math.max(1, ...months.flatMap(([, m]) => [Number(m.total_credits), Number(m.total_debits)]));
  return (
    <article className="card">
      <header className="card-head">
        <div><h3>Financial summary</h3><p>{d.period ? `${date(d.period.start)} – ${date(d.period.end)}` : "Statement period not printed"} · {d.transactions.length} transactions</p></div>
        {d.reconciliation && <Status value={d.reconciliation.consistent ? "pass" : "fail"} label={d.reconciliation.consistent ? "Balances reconcile" : "Balances do not reconcile"} />}
      </header>
      <div className="card-body stack" style={{ ["--gap" as string]: "22px" }}>
        <div className="grid g4">
          <div className="stat"><span className="label">Opening balance</span><span className="value">{money(g?.opening, cur)}</span></div>
          <div className="stat"><span className="label">Credits</span><span className="value">{money(agg?.basis.total_credits, cur)}</span><span className="sub">{agg?.basis.credits ?? "—"} transactions</span></div>
          <div className="stat"><span className="label">Debits</span><span className="value">{money(agg?.basis.total_debits, cur)}</span><span className="sub">{agg?.basis.debits ?? "—"} transactions</span></div>
          <div className="stat"><span className="label">Closing balance</span><span className="value">{money(g?.reported_closing, cur)}</span><span className="sub">as printed</span></div>
        </div>
        {months.length > 0 && (
          <div>
            <div className="spread" style={{ marginBottom: 12 }}>
              <div className="section-title" style={{ margin: 0 }}>By month</div>
              <div className="legend"><span><i style={{ background: "var(--accent)" }} />Credits</span><span><i style={{ background: "#cbd5e1" }} />Debits</span></div>
            </div>
            <div className="bars" role="img" aria-label="Monthly credits and debits">
              {months.map(([m, t]) => (
                <div key={m} className="month" title={`${date(m)}: credits ${money(t.total_credits, cur)}, debits ${money(t.total_debits, cur)}`}>
                  <div className="pair">
                    <div className="bar credit" style={{ height: `${Math.max(2, (Number(t.total_credits) / peak) * 120)}px` }} />
                    <div className="bar debit" style={{ height: `${Math.max(2, (Number(t.total_debits) / peak) * 120)}px` }} />
                  </div>
                  <span className="xsmall muted">{date(m)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
        <div className="grid g2">
          {agg?.largest_credit && <div className="stat"><span className="label">Largest credit</span><span className="value" style={{ fontSize: 17 }}>{money(agg.largest_credit.amount, cur)}</span><span className="sub">{agg.largest_credit.description}</span></div>}
          {agg?.largest_debit && <div className="stat"><span className="label">Largest debit</span><span className="value" style={{ fontSize: 17 }}>{money(agg.largest_debit.amount, cur)}</span><span className="sub">{agg.largest_debit.description}</span></div>}
        </div>
        {d.reconciliation && (
          <div>
            <div className="section-title">Reconciliation</div>
            <ul className="checklist">
              <CheckItem ok={g?.result === "pass" ? true : g?.result === "fail" ? false : null} title="Opening + credits − debits = closing"
                detail={g ? `${money(g.opening, cur)} + ${money(g.total_credits, cur)} − ${money(g.total_debits, cur)} = ${money(g.computed_closing, cur)}; printed ${money(g.reported_closing, cur)}${g.reason ? ` · ${g.reason}` : ""}` : undefined} />
              {d.reconciliation.running && <CheckItem ok={d.reconciliation.running.failed.length === 0 && d.reconciliation.running.not_checked.length === 0 ? true : d.reconciliation.running.failed.length ? false : null}
                title="Running balance after every transaction" detail={`${d.reconciliation.running.passed} of ${d.reconciliation.running.checked} passed · ${d.reconciliation.running.not_checked.length} not checked`} />}
              {d.reconciliation.page_transitions && <CheckItem ok={d.reconciliation.page_transitions.failed.length === 0 ? (d.reconciliation.page_transitions.not_checked.length ? null : true) : false}
                title="Balance carried across pages" detail={`${d.reconciliation.page_transitions.passed} of ${d.reconciliation.page_transitions.checked} passed`} />}
            </ul>
            <p className="xsmall muted" style={{ marginTop: 8 }}>{d.reconciliation.note}</p>
          </div>
        )}
        <Disclosure title="All transactions" hint={`${d.transactions.length} rows`}>
          <div className="table-wrap scroll"><table>
            <thead><tr><th>Date</th><th>Description</th><th className="num">Debit</th><th className="num">Credit</th><th className="num">Balance</th><th>Status</th></tr></thead>
            <tbody>{d.transactions.map((t) => (
              <tr key={t.index} className={t.status !== "ok" ? "flag" : ""}>
                <td className="tabular" style={{ whiteSpace: "nowrap" }}>{t.date ? date(t.date) : t.date_raw || "—"}</td><td>{t.description}</td>
                <td className="num">{t.debit ? money(t.debit) : ""}</td><td className="num">{t.credit ? money(t.credit) : ""}</td><td className="num">{money(t.balance)}</td>
                <td>{t.status === "ok" ? <span className="xsmall muted">ok</span> : <Status value={t.status} />}</td>
              </tr>
            ))}</tbody>
          </table></div>
        </Disclosure>
      </div>
    </article>
  );
}

const OUTCOME_COPY: Record<string, string> = {
  matched: "A credit equal to the slip's net salary, naming the employer, falls inside the matching window.",
  matched_with_discrepancy: "A credit matches, with discrepancies a reviewer should look at.",
  provisional_match: "A candidate credit was found, but the evidence is incomplete: see the reasons below.",
  ambiguous: "More than one equally good credit; the match deliberately does not choose between them.",
  not_found: "The window is fully covered by the statement and no qualifying credit exists.",
  inconclusive: "No candidate was found, but the window is not fully readable, so absence is not proven.",
  not_checkable: "The figures needed for matching are missing or unverified.",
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
          <rect x={X(ss)} y={34} width={Math.max(2, X(se) - X(ss))} height={12} rx={6} fill="#e2e8f0" />
          <text x={X(ss)} y={24} fontSize="11" fill="#64748b">Statement {date(wc?.statement_start)} – {date(wc?.statement_end)}</text>
        </g>
      )}
      <rect x={X(ws)} y={66} width={Math.max(2, X(we) - X(ws))} height={28} rx={8} fill="#edf1ff" stroke="#c9d3f7" />
      <text x={X(ws)} y={60} fontSize="11.5" fontWeight="600" fill="#2f49b4">Matching window {date(w?.start)} – {date(w?.end)}</text>
      {anchor !== null && <g><line x1={X(anchor)} x2={X(anchor)} y1={66} y2={104} stroke="#3b5bdb" strokeDasharray="3 3" /><text x={X(anchor)} y={120} fontSize="10.5" fill="#3b5bdb" textAnchor="middle">pay-period end</text></g>}
      {credits.map((c, i) => {
        const d = toDay(c.date);
        if (d === null) return null;
        const isMatch = m.match && c.transaction === m.match.transaction;
        return (
          <g key={`${c.kind}-${c.transaction}-${i}`}>
            <circle cx={X(d)} cy={80} r={isMatch ? 8 : 6} fill={isMatch ? "#047857" : c.kind === "candidate" ? "#a15c07" : "#94a3b8"} stroke="#fff" strokeWidth="2.5" />
            <text x={X(d)} y={142} fontSize="10.5" fill="#334155" textAnchor="middle">{date(c.date)}</text>
          </g>
        );
      })}
    </svg>
  );
}

export function MatchPanel({ match, expected, waiting }: { match: Async<SalaryMatch>; expected: string | null; waiting: string | null }) {
  if (waiting) return <div className="card card-pad empty"><h4>Salary credit match</h4>{waiting}</div>;
  if (match.state === "idle" || match.state === "loading") return <div className="card card-pad row muted small"><Spinner /> Matching the salary to the statement (deterministic, no model call)…</div>;
  if (match.state === "error") return <ErrorNotice error={match.error} />;
  const m = match.data;
  const tone = { matched: "good", matched_with_discrepancy: "warn", provisional_match: "warn", ambiguous: "warn", not_found: "bad", inconclusive: "neutral", not_checkable: "neutral" }[m.outcome] || "neutral";
  const x = m.match;
  const cur = m.salary_slip?.currency;
  return (
    <div className="stack" style={{ ["--gap" as string]: "16px" }}>
      <div className="outcome-hero fade-in">
        <div className={`mark ${tone}`}><Icon name={tone === "good" ? "check" : tone === "bad" ? "x" : "alert"} size={24} stroke={2.4} /></div>
        <div style={{ flex: 1 }}>
          <div className="row"><h3>{humanize(m.outcome)}</h3>
            {expected && <Badge tone={expected === m.outcome ? "good" : "bad"} title="The synthetic fixture's own expected outcome">{expected === m.outcome ? "As the fixture expects" : `Fixture expects ${humanize(expected)}`}</Badge>}
          </div>
          <p>{OUTCOME_COPY[m.outcome] || ""}</p>
        </div>
        <span className="xsmall muted">Salary credit match</span>
      </div>
      <article className="card">
        <div className="card-body stack" style={{ ["--gap" as string]: "18px" }}>
          <MatchTimeline m={m} />
          <div className="legend"><span><i style={{ background: "#047857", borderRadius: "50%" }} />Matched credit</span><span><i style={{ background: "#a15c07", borderRadius: "50%" }} />Candidate</span><span><i style={{ background: "#94a3b8", borderRadius: "50%" }} />Same amount, no employer or salary evidence</span></div>
          <div className="grid g2">
            <div>
              <div className="section-title">Slip figures used</div>
              <dl className="kv small">
                <dt>Employer</dt><dd>{m.salary_slip?.employer_name || "—"}</dd>
                <dt>Pay period</dt><dd>{date(m.salary_slip?.pay_period)}</dd>
                <dt>Net salary</dt><dd>{money(m.salary_slip?.net_salary, cur)}</dd>
                <dt>Gross salary</dt><dd>{money(m.salary_slip?.gross_salary, cur)}</dd>
              </dl>
            </div>
            <div>
              <div className="section-title">Matched credit</div>
              {x ? (
                <dl className="kv small">
                  <dt>Credit</dt><dd><b>{money(x.credit, cur)}</b> <Badge>{humanize(x.amount_kind)}</Badge></dd>
                  <dt>Date</dt><dd>{date(x.date)}</dd>
                  <dt>Narration</dt><dd>{x.description}</dd>
                </dl>
              ) : <p className="small muted">No credit selected{m.candidates.length > 1 ? ` (${m.candidates.length} equal candidates)` : ""}.</p>}
            </div>
          </div>
          {x && (
            <ul className="checklist">
              <CheckItem ok={x.employer_evidence === "present"} warn={x.employer_evidence === "partial"} title="Employer named in the narration" detail={humanize(x.employer_evidence)} />
              <CheckItem ok={x.salary_keyword} warn={!x.salary_keyword} title="Salary keyword in the narration" />
              <CheckItem ok={x.balance_continuity === "pass" ? true : x.balance_continuity === "fail" ? false : null} title="Balance continuity" detail={x.balance_continuity_detail || humanize(x.balance_continuity)} />
              {x.discrepancies.length > 0 && <CheckItem ok={null} title="Discrepancies" detail={x.discrepancies.map(humanize).join(", ")} />}
            </ul>
          )}
          {m.reasons.length > 0 && <div className="row">{m.reasons.map((r) => <Badge key={r} tone="info">{humanize(r)}</Badge>)}</div>}
          {m.identity && (
            <div className="callout neutral"><Icon name="user" /><div>
              <strong>Names on the slip and statement: {humanize(m.identity.name_comparison)}</strong>
              <div>{m.identity.note}</div>
            </div></div>
          )}
          {m.reviewer_flags.length > 0 && <div className="callout warn"><Icon name="eye" /><div><strong>For the reviewer</strong>{m.reviewer_flags.map((f, i) => <div key={i}>{f}</div>)}</div></div>}
          <Disclosure title="Technical diagnostics" technical hint={ms(match.tookMs)}>
            <dl className="kv small">
              <dt>Window</dt><dd>−{m.window?.days_before} / +{m.window?.days_after} days around {date(m.window?.anchor)}</dd>
              <dt>Window coverage</dt><dd><Status value={m.window_coverage?.status} /> {m.window_coverage?.reasons.join(", ")}</dd>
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
