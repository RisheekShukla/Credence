import { Link } from "react-router-dom";
import { BENCHMARKS } from "../data";
import { WorkflowDiagram } from "../diagrams/diagrams";
import { Icon } from "../ui/components";
import { pct } from "../ui/format";

/** Abstract product illustration: shapes and evidence ids only, no figures that could read as results. */
function HeroArt() {
  return (
    <div className="hero-art" aria-hidden="true">
      <div className="art-card art-doc">
        <div className="art-head"><Icon name="doc" size={16} /><span>Salary slip</span><em>verified</em></div>
        {[72, 54, 64, 40].map((w, i) => (
          <div key={i} className="art-line"><span style={{ width: `${w}%` }} /><b><Icon name="check" size={11} stroke={3} /></b></div>
        ))}
      </div>
      <div className="art-card art-match">
        <div className="art-head"><Icon name="bank" size={16} /><span>Salary credit</span><em className="ok">matched</em></div>
        <div className="art-track"><i /><span /><b /></div>
      </div>
      <div className="art-card art-finding">
        <div className="art-head"><Icon name="spark" size={16} /><span>Finding</span></div>
        <div className="art-line plain"><span style={{ width: "88%" }} /></div>
        <div className="art-line plain"><span style={{ width: "64%" }} /></div>
        <div className="art-chips"><i>T1</i><i className="p">P2</i><small>cited · checked by the server</small></div>
      </div>
      <div className="art-card art-review">
        <span className="art-btn dark">Release report</span><span className="art-btn">Request revision</span>
      </div>
    </div>
  );
}

const CAPABILITIES = [
  { icon: "doc" as const, title: "Document intelligence", text: "Salary slips and bank statements, native or scanned, turned into structured fields with the line each value came from.",
    points: ["OCR for scanned pages", "Every amount verified on its cited line", "Deterministic statement parser"] },
  { icon: "scale" as const, title: "Deterministic checks", text: "Arithmetic and matching are code, not the model: reconciliation in Decimal and an auditable salary-credit match.",
    points: ["Running balances and totals", "Salary credit within a pay window", "Gaps reported as not checked, never as zero"] },
  { icon: "spark" as const, title: "Agentic analysis", text: "A bounded tool-calling agent reads the documents through typed tools and writes findings the server validates.",
    points: ["LangGraph orchestration", "Every value tied to a tool result", "Turn, tool and time budgets"] },
  { icon: "search" as const, title: "Policy retrieval", text: "The fictional lending policy is searched with local embeddings, and requirements are quoted word for word from the passage.",
    points: ["pgvector semantic search", "Quotes checked against the source", "Interpretation left to the reviewer"] },
];

const GUARDRAILS = [
  { title: "No automated decisions", text: "Credence never approves, rejects or scores an application. Decision language in findings is dropped by the server." },
  { title: "Evidence or nothing", text: "A finding without a valid citation, or with a number the cited result does not contain, is removed and shown as dropped." },
  { title: "Human review, persisted", text: "Saved assessments pause for a reviewer, survive restarts and apply each revision comment exactly once." },
  { title: "Synthetic data, local only", text: "The demo runs on fictional policies and synthetic documents against a service bound to this machine." },
];

export default function Landing() {
  const b = BENCHMARKS;
  const native = b.bank_statements.native;
  const semantic = b.retrieval.strategies[0];
  return (
    <>
      <section className="hero">
        <div className="container">
          <div>
            <span className="pill"><b>Financial Document Intelligence</b> Evidence-backed assessments with human review</span>
            <h1>Financial documents in.<br /><span className="soft">Evidence-backed assessments</span> out.</h1>
            <p className="lede">Credence reads salary slips and bank statements, reconciles them deterministically, and has an AI agent assemble cited findings against your lending policy. A person reviews every report. The system never makes the loan decision.</p>
            <div className="actions">
              <Link to="/demo" className="btn lg light">Explore live demo <Icon name="arrow" size={18} /></Link>
              <Link to="/architecture" className="btn lg outline">How it is built</Link>
            </div>
          </div>
          <HeroArt />
        </div>
      </section>

      <div className="container">
        <section className="section">
          <div className="section-head">
            <span className="eyebrow">The problem</span>
            <h2>Income verification is slow, manual and hard to audit.</h2>
            <p>Underwriters re-key figures from payslips, scroll statements for the salary credit and look up policy clauses by hand. Generic AI assistants answer quickly but cannot show where an answer came from.</p>
          </div>
          <div className="grid g3">
            {[
              ["01", "Cross-checking by hand", "Matching a declared salary to a bank credit means reading every line of a statement around the pay date."],
              ["02", "Answers without evidence", "A fluent summary is not an audit trail. Reviewers need the line, the passage and the arithmetic behind each claim."],
              ["03", "Decisions that drift", "When a model is allowed to conclude, accountability blurs. The decision has to stay with people."],
            ].map(([n, t, p]) => (
              <div key={n} className="card problem"><span className="n">{n}</span><h3>{t}</h3><p>{p}</p></div>
            ))}
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <span className="eyebrow">Capabilities</span>
            <h2>From PDF to a reviewable evidence report.</h2>
          </div>
          <div className="grid g4">
            {CAPABILITIES.map((c) => (
              <div key={c.title} className="card capability">
                <div className="icon"><Icon name={c.icon} size={20} /></div>
                <h3>{c.title}</h3><p>{c.text}</p>
                <ul>{c.points.map((p) => <li key={p}>{p}</li>)}</ul>
              </div>
            ))}
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <span className="eyebrow">Workflow</span>
            <h2>Every step leaves evidence behind.</h2>
            <p>Extraction, reconciliation and matching are deterministic. The model only transcribes and assembles; the server checks what it writes. Revisions loop back through the agent with the reviewer's comment.</p>
          </div>
          <div className="card diagram-card"><WorkflowDiagram /></div>
        </section>

        <section className="section">
          <div className="guardrails">
            <div>
              <span className="eyebrow" style={{ color: "#8ea2ff" }}>Guardrails</span>
              <h2 style={{ marginTop: 10 }}>Built to assist a reviewer, not to replace one.</h2>
              <p style={{ marginTop: 14, color: "#94a3b8" }}>Safeguards are enforced by the server on every response, not left to the prompt.</p>
            </div>
            <div className="grid g2" style={{ gap: 26 }}>
              {GUARDRAILS.map((g) => (
                <div key={g.title} className="item"><Icon name="shield" size={20} /><div><h4>{g.title}</h4><p>{g.text}</p></div></div>
              ))}
            </div>
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <span className="eyebrow">Measured, not claimed</span>
            <h2>Evaluated on synthetic ground truth.</h2>
            <p>Numbers read from the committed benchmark runs. Small, synthetic datasets: they show how the system behaves, not how it would perform on real documents.</p>
          </div>
          <div className="grid g4">
            <div className="card metric"><div className="value">{native.transactions_matched.toLocaleString()}/{native.transactions_expected.toLocaleString()}</div><div className="label">bank transactions extracted exactly, {native.spurious} spurious, no model call</div><div className="source">{b.bank_statements.source.split("/").slice(-2, -1)}</div></div>
            <div className="card metric"><div className="value">{b.salary_slips.amounts_correct_verified}/{b.salary_slips.amounts_correct_verified + b.salary_slips.amounts_wrong_verified}</div><div className="label">salary-slip totals correct and verified on their line, on every successful extraction</div><div className="source">{b.salary_slips.source.split("/").slice(-2, -1)}</div></div>
            <div className="card metric"><div className="value">{b.answers.quotes_verified}/{b.answers.quotes_checked}</div><div className="label">quotes in grounded answers found verbatim in their cited evidence</div><div className="source">{b.answers.source.split("/").slice(-2, -1)}</div></div>
            <div className="card metric"><div className="value">{pct(semantic.hit_at_1)}</div><div className="label">policy queries with a relevant passage ranked first ({b.retrieval.queries} queries)</div><div className="source">{b.retrieval.source.split("/").slice(-2, -1)}</div></div>
          </div>
        </section>

        <section className="cta-band">
          <h2>See it work on real API responses.</h2>
          <p>Six synthetic applicant cases, from a clean salary match to an ambiguous double credit. Process documents live or open a recorded run, then review the agent's report.</p>
          <Link to="/demo" className="btn accent lg">Explore live demo <Icon name="arrow" size={18} /></Link>
        </section>
      </div>
    </>
  );
}
