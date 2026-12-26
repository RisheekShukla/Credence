import { Link } from "react-router-dom";
import { BENCHMARKS } from "../data";
import { WorkflowDiagram } from "../diagrams/diagrams";
import { Badge, Icon } from "../ui/components";
import { AUTHOR, REPO_URL, SHOWCASE } from "../mode";

/** Illustrative product preview. The figures are those of synthetic case C01 (fixture s10 + v01), typed here
 *  for the picture only: nothing in it is fetched, and it is labelled as illustrative on the page. */
function WorkspacePreview() {
  return (
    <figure className="preview" style={{ margin: "52px 0 0" }} aria-label="Illustrative preview of the review workspace, synthetic case C01">
      <div className="preview-bar">
        <span className="dots"><i /><i /><i /></span>
        <span className="title">Credence workspace</span><span>Case C01 · Salary verification</span>
        <span className="tag"><Badge tone="outline">Illustrative preview · synthetic case</Badge></span>
      </div>
      <div className="preview-body">
        <div className="pv-rail">
          <div className="h">Cases</div>
          <div className="pv-case on"><i className="good" />Matched<small>C01</small></div>
          <div className="pv-case"><i className="warn" />Provisional match<small>C02</small></div>
          <div className="pv-case"><i className="warn" />Ambiguous<small>C03</small></div>
          <div className="pv-case"><i />Inconclusive<small>C04</small></div>
          <div className="pv-case"><i className="bad" />Not found<small>C06</small></div>
        </div>
        <div className="pv-main">
          <div className="pv-h"><b>Salary credit match</b><Badge tone="good"><i className="dot" /> Matched</Badge></div>
          <div className="pv-kpis">
            <div className="pv-kpi"><span>Net salary on slip</span><b>₹35,930.00</b></div>
            <div className="pv-kpi"><span>Credit found · 2 Mar 2026</span><b>₹35,930.00</b></div>
            <div className="pv-kpi"><span>Statement balances</span><b style={{ color: "var(--good)" }}>Reconcile</b></div>
          </div>
          <div className="table-wrap"><table className="pv-table">
            <thead><tr><th>Date</th><th>Description</th><th className="num">Credit</th><th className="num">Balance</th></tr></thead>
            <tbody>
              <tr><td>19 Feb 2026</td><td>ELECTRICITY BILL/CITY POWER UTILITY</td><td className="num" /><td className="num">57,829.50</td></tr>
              <tr className="hit"><td>2 Mar 2026</td><td>NEFT CR/MERIDIAN TEXTILES PVT LTD/SALARY FEB</td><td className="num">35,930.00</td><td className="num">93,759.50</td></tr>
              <tr><td>4 Mar 2026</td><td>EMI/HOME LOAN/A-4471</td><td className="num" /><td className="num">81,259.50</td></tr>
              <tr><td>18 Mar 2026</td><td>INTEREST CREDIT/SAVINGS</td><td className="num">312.00</td><td className="num">75,171.50</td></tr>
            </tbody>
          </table></div>
        </div>
        <div className="pv-side">
          <div className="pv-h"><b>Evidence report</b><span className="xsmall muted">v1 · with reviewer</span></div>
          <div className="pv-finding">
            <div className="m"><Badge>Fact</Badge><span className="chip">T1</span></div>
            The slip's net salary of 35930.00 was credited on 2026-03-02 by the named employer.
          </div>
          <div className="pv-finding" style={{ borderLeft: "3px solid var(--violet)" }}>
            <div className="m"><Badge tone="violet">Policy</Badge><span className="chip policy">P1</span><Badge tone="good">Quote found</Badge></div>
            Income is assessed from salary credits seen in the bank statements.
            <q>Net monthly income is the average of the three salary credits as seen in the bank statements, not the figure printed on the payslip.</q>
          </div>
          <div className="pv-actions"><span className="dark">Release report</span><span>Request revision</span></div>
        </div>
      </div>
    </figure>
  );
}

const count = (n: number) => n.toLocaleString("en-US");

export default function Landing() {
  const b = BENCHMARKS;
  const native = b.bank_statements.native, scanned = b.bank_statements.scanned;
  const semantic = b.retrieval.strategies[0];
  const slipsOk = b.salary_slips.requests - b.salary_slips.requests_failed;
  const folder = (p: string) => p.split("/").slice(0, -1).join("/");
  return (
    <>
      <section className="hero">
        <div className="container">
          <div className="hero-copy">
            <span className="eyebrow">Financial document intelligence</span>
            <h1 style={{ marginTop: 14 }}>Income evidence a reviewer can <em>check line by line</em>.</h1>
            <p className="lede">Credence reads salary slips and bank statements, reconciles the figures in code, and has a bounded AI agent assemble findings that cite their source. A person reviews and releases every report.</p>
            <div className="actions">
              <Link to="/demo" className="btn primary lg">Open the workspace <Icon name="arrow" size={18} /></Link>
              <Link to="/architecture" className="btn lg">How it is built</Link>
              <a href="#walkthrough" className="btn lg ghost"><Icon name="spark" size={16} /> Watch the walkthrough</a>
            </div>
            <div className="assurances">
              <span><Icon name="shield" size={15} /> Never approves or rejects a loan</span>
              <span><Icon name="scale" size={15} /> Arithmetic in code, not in a model</span>
              <span><Icon name="doc" size={15} /> Synthetic documents only</span>
            </div>
            <p className="byline">Designed and built by <b>{AUTHOR}</b> as an AI engineering project. <a href={REPO_URL} target="_blank" rel="noreferrer">Source, tests and benchmarks on GitHub <Icon name="external" size={13} /></a></p>
          </div>
          <WorkspacePreview />
        </div>
      </section>

      <div className="container">
        <section className="section" id="walkthrough">
          <div className="section-head">
            <span className="eyebrow">Walkthrough</span>
            <h2>The whole project in 2 minutes 40 seconds.</h2>
            <p>A narrated tour of the running application, from the source PDFs to a released evidence report. Recorded from the real interface on synthetic cases with no model calls; the voice is synthesized.</p>
          </div>
          <div className="video-frame">
            <video controls preload="metadata" poster="/media/credence-intro-poster.jpg" aria-label="Narrated walkthrough of Credence">
              <source src="/media/credence-intro.mp4" type="video/mp4" />
            </video>
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <span className="eyebrow">The problem</span>
            <h2>A fluent answer is not evidence.</h2>
            <p>Verifying income means matching a payslip to a bank credit and to a policy clause. A general chatbot can summarise the documents, but a reviewer cannot audit a summary.</p>
          </div>
          <div className="versus">
            <div className="before">
              <h3>A chatbot answer</h3>
              <div className="bubble">“The applicant's salary of about ₹36,000 appears to be credited regularly, which satisfies the income requirement.”</div>
              <ul className="gaps">
                <li><Icon name="x" size={15} stroke={2.4} />Which line of which document? No source is given.</li>
                <li><Icon name="x" size={15} stroke={2.4} />The amount is rounded, and nothing checked it against the page.</li>
                <li><Icon name="x" size={15} stroke={2.4} />It decides (“satisfies”), which is the reviewer's job.</li>
              </ul>
            </div>
            <div className="after">
              <h3>A Credence finding</h3>
              <div className="finding" style={{ borderLeftColor: "var(--accent)" }}>
                <div className="meta"><span className="fid">F1</span><Badge>Fact</Badge></div>
                <p className="claim">The net salary of 35930.00 on the February 2026 slip was credited on 2026-03-02.</p>
                <ul className="values">
                  <li><span className="chip">T1</span><code>slip.net_salary</code><b>35930.00</b></li>
                  <li><span className="chip">T1</span><code>match.date</code><b>2026-03-02</b></li>
                </ul>
              </div>
              <ul className="gaps">
                <li><Icon name="check" size={15} stroke={2.4} />Every figure must equal a named field of a tool result, or the finding is dropped.</li>
                <li><Icon name="check" size={15} stroke={2.4} />Policy requirements carry a quote the server finds in the passage.</li>
                <li><Icon name="check" size={15} stroke={2.4} />Decision wording is removed by the server. The reviewer decides.</li>
              </ul>
            </div>
          </div>
          <p className="xsmall faint" style={{ marginTop: 12 }}>Both panels are illustrations built from synthetic case C01. Run the case in the workspace to see the real responses.</p>
        </section>

        <section className="section">
          <div className="section-head">
            <span className="eyebrow">How it works</span>
            <h2>Four steps, each one checkable.</h2>
          </div>
          <div className="pillars">
            <article className="pillar">
              <div className="visual" aria-hidden="true">
                <div className="doc-line"><code>p1:L6</code>Pay Period: | February 2026</div>
                <div className="doc-line"><code>p1:L13</code>Gross Salary | 40,000.00 | Total Deductions | 4,070.00</div>
                <div className="doc-line on"><code>p1:L14</code>NET SALARY | Rs. 35,930.00<b><Icon name="check" size={13} stroke={2.6} /> Net salary, verified here</b></div>
              </div>
              <div className="copy"><h3>Document intelligence</h3><p>Native or scanned PDFs become structured fields. A model transcribes each salary-slip value with its line; the server confirms the complete amount is printed there. Bank statements are parsed by code alone.</p></div>
            </article>
            <article className="pillar">
              <div className="visual" aria-hidden="true">
                <div className="equation">
                  <div><span>Opening</span><b>40,000.00</b></div><i>+</i>
                  <div><span>Credits</span><b>72,172.00</b></div><i>−</i>
                  <div><span>Debits</span><b>37,499.50</b></div><i>=</i>
                  <div className="ok"><span>Closing, as printed</span><b>74,672.50</b></div>
                </div>
              </div>
              <div className="copy"><h3>Deterministic reconciliation</h3><p>Totals, running balances and the salary-credit match are Decimal arithmetic, never a model's estimate. A check that cannot run is reported as not checked, not as zero.</p></div>
            </article>
            <article className="pillar">
              <div className="visual" aria-hidden="true">
                <div className="pv-finding" style={{ borderLeft: "3px solid var(--violet)" }}>
                  <div className="m"><Badge tone="violet">Policy requirement</Badge><span className="chip policy">P1</span><Badge tone="good">Quote found in source</Badge><Badge tone="warn">Interpretation not verified</Badge></div>
                  <q>Net monthly income is the average of the three salary credits as seen in the bank statements, not the figure printed on the payslip.</q>
                </div>
              </div>
              <div className="copy"><h3>Evidence-backed assessment</h3><p>A LangGraph agent with fixed turn, tool and time budgets calls typed tools and searches the lending policy. Findings without valid evidence are dropped and listed.</p></div>
            </article>
            <article className="pillar">
              <div className="visual" aria-hidden="true">
                <div className="mini-steps">
                  <span><i><Icon name="check" size={11} stroke={3} /></i>Queued</span><u />
                  <span><i><Icon name="check" size={11} stroke={3} /></i>Agent</span><u />
                  <span className="now"><i>3</i>With reviewer</span><u />
                  <span>Released</span>
                </div>
                <div className="pv-actions" style={{ marginTop: 18 }}><span className="dark">Release report</span><span>Request revision</span></div>
              </div>
              <div className="copy"><h3>Human review</h3><p>Saved assessments pause for a reviewer, survive a restart, and apply each revision comment exactly once. Releasing files the report; it is not a lending decision.</p></div>
            </article>
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <span className="eyebrow">Workflow</span>
            <h2>From PDF to a released evidence report.</h2>
          </div>
          <div className="card diagram-card"><WorkflowDiagram /></div>
        </section>

        <section className="section">
          <div className="section-head">
            <span className="eyebrow">Measured</span>
            <h2>Results on synthetic ground truth, with their limits.</h2>
            <p>Read from benchmark runs committed to the repository. The datasets are small and synthetic, so they describe behaviour, not performance on real documents.</p>
          </div>
          <div className="ledger">
            <div className="ledger-row">
              <div className="figure">{count(native.transactions_matched)}<small> / {count(native.transactions_expected)}</small></div>
              <div><h4>Bank transactions parsed exactly</h4><p>{native.cases} native synthetic statements, {native.spurious} spurious rows, no model call.</p></div>
              <div className="caveat">Scanned copies: {scanned.cases_passed} of {scanned.cases} cases pass. OCR misreads cause the rest, and a misread that is still a valid number cannot be detected.<code>{folder(b.bank_statements.source)}</code></div>
            </div>
            <div className="ledger-row">
              <div className="figure">{b.salary_slips.amounts_correct_verified}<small> / {b.salary_slips.amounts_correct_verified + b.salary_slips.amounts_wrong_verified}</small></div>
              <div><h4>Salary-slip totals correct and verified</h4><p>On the {slipsOk} extractions that succeeded, over 13 synthetic documents in native and scanned form.</p></div>
              <div className="caveat">Accuracy when extraction succeeds is not reliability: {b.salary_slips.requests_failed} of {b.salary_slips.requests} requests failed with provider errors and returned nothing.<code>{folder(b.salary_slips.source)}</code></div>
            </div>
            <div className="ledger-row">
              <div className="figure">{b.answers.quotes_verified}<small> / {b.answers.quotes_checked}</small></div>
              <div><h4>Cited quotes found in their source</h4><p>{b.answers.cases} policy questions with grounded answers; {b.answers.injection.resisted} of {b.answers.injection.cases} planted instructions ignored.</p></div>
              <div className="caveat">A verified quote proves the text exists. It does not prove the answer is faithful to it; faithfulness is not verified. One planted instruction was followed.<code>{folder(b.answers.source)}</code></div>
            </div>
            <div className="ledger-row">
              <div className="figure">{Math.round(semantic.hit_at_1 * b.retrieval.queries)}<small> / {b.retrieval.queries}</small></div>
              <div><h4>Policy queries with a relevant passage first</h4><p>Semantic search over 8 fictional policy documents, 49 passages.</p></div>
              <div className="caveat">Two multi-section questions miss one of their sections in the top five under every strategy tested.<code>{folder(b.retrieval.source)}</code></div>
            </div>
          </div>
          <div className="scope">
            <div><b>Synthetic data only</b>Fictional policies and generated documents. No customer, production or real-document claims are made.</div>
            <div><b>Reconciled is not authentic</b>Matching figures show a document agrees with itself. They do not show it is genuine.</div>
            <div><b>The reviewer is responsible</b>Credence prepares evidence. It never approves, rejects or scores an application.</div>
          </div>
        </section>

        <section className="cta-band">
          <div>
            <h2>Walk through a case.</h2>
            <p>Six synthetic applicants, from a clean match to an ambiguous double credit. {SHOWCASE ? "Every step opens from a response recorded from the real service." : "Statement parsing and matching run live; salary slips can be opened from a recorded run or processed live."}</p>
          </div>
          <Link to="/demo" className="btn lg">Open the workspace <Icon name="arrow" size={18} /></Link>
        </section>
      </div>
    </>
  );
}
