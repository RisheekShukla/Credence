import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { BENCHMARKS } from "../data";
import { AgentDiagram, DocumentDiagram, PersistenceDiagram, RagDiagram, SystemDiagram } from "../diagrams/diagrams";
import { Icon } from "../ui/components";
import { ms, pct } from "../ui/format";

function Section({ id, eyebrow, title, text, children }: { id: string; eyebrow: string; title: string; text: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="arch-section">
      <div className="section-head"><span className="eyebrow">{eyebrow}</span><h2>{title}</h2><p>{text}</p></div>
      {children}
    </section>
  );
}

function Source({ file, commit }: { file: string; commit: string }) {
  return <p className="source-note">Source: <code>{file}</code> · commit <code>{commit}</code></p>;
}

const TRADEOFFS: { title: string; text: string; decision: string }[] = [
  { title: "Semantic retrieval stays the default", text: "Hybrid RRF fixed the two multi-section queries (q25, q27) but regressed three paraphrase queries (q09, q20, q23), so Hit@1 fell from 0.938 to 0.906.",
    decision: "Hybrid and reranking are opt-in strategies; every benchmark, regressions included, is kept." },
  { title: "Reranking only reorders here", text: "The semantic top 10 already contains every labelled section (pool recall 1.000), so the cross-encoder raised MRR but could not add recall, at about six times the latency and 400 MB of memory.",
    decision: "Cross-encoder at depth 10 available, not default." },
  { title: "The model transcribes, code verifies", text: "Salary-slip values must appear as complete amounts on the line the model cites. Unverified values are returned marked and excluded from arithmetic, never corrected or derived.",
    decision: "Verification is reported apart from accuracy: a misread that happens to be a valid number is invisible to it." },
  { title: "Deterministic statements, LLM fallback opt-in", text: "The bank-statement parser makes no model call. On scanned fixtures, OCR typos failed 4 of 11 cases; one misread produced a different valid number and still reconciled.",
    decision: "Documented as a limitation; no digit-guessing heuristics." },
  { title: "No automated decisions", text: "Findings containing decision or comparison language are dropped by the server. Policy requirements are never compared with the applicant's figures.",
    decision: "The reviewer releases or revises a report; neither is a loan decision." },
  { title: "A found quote is not a correct reading", text: "The server proves a requirement's quote exists in the cited passage. It does not prove that the claim reads the quote correctly, which a test pins on purpose.",
    decision: "Requirements carry interpretation: not_verified, shown next to the quote." },
  { title: "At-least-once execution, exactly-once revisions", text: "A lease-based runner recovers assessments after a crash, so a graph step can run twice and repeat a provider call. Revision comments are applied exactly once, recorded in both the checkpoint and the status transaction.",
    decision: "Tested crash points: after a saved revision, after a checkpoint without a status update, between nodes." },
  { title: "Prompt injection: mitigated, not solved", text: "In the answer evaluation, three of four planted instructions were ignored; one planted addendum was repeated with a citation.",
    decision: "Added a conflicting-evidence rule and deterministic checks; its live effect is not yet measured." },
];

export default function Architecture() {
  const b = BENCHMARKS;
  const strategies = b.retrieval.strategies;
  const best = (k: "hit_at_1" | "recall_at_5" | "mrr_at_10") => Math.max(...strategies.map((s) => s[k]));
  const a = b.answers;
  return (
    <div className="container">
      <section className="page-hero">
        <span className="eyebrow">Engineering</span>
        <h1>How Credence is built.</h1>
        <p>A single FastAPI service with deterministic financial processing, retrieval over a fictional lending policy, a bounded LangGraph agent and persisted human review. Every component is measured on synthetic ground truth, and the trade-offs are written down.</p>
        <nav className="toc">
          {[["system", "System"], ["documents", "Document processing"], ["rag", "Retrieval and RAG"], ["agent", "Agent orchestration"], ["persistence", "Persistence and review"], ["evaluation", "Evaluation"], ["tradeoffs", "Trade-offs"]].map(([id, t]) => <a key={id} href={`#${id}`}>{t}</a>)}
        </nav>
      </section>

      <Section id="system" eyebrow="System" title="One service, clear boundaries."
        text="FastAPI with a single worker. Model inference is serialized through bounded gates (embedder, cross-encoder, OCR, LLM slots), and no database connection is held while a model runs. PostgreSQL is the source of truth; Elasticsearch is a rebuildable index fed through a transactional outbox.">
        <div className="card diagram-card"><SystemDiagram /></div>
      </Section>

      <Section id="documents" eyebrow="Financial documents" title="Deterministic where it can be, verified where it cannot."
        text="Pages are read natively or through OCR. The salary-slip model must cite a line for every value; the bank-statement parser is plain code. Reconciliation and matching use Decimal arithmetic, and a check that cannot run is reported as not checked, never as zero.">
        <div className="card diagram-card"><DocumentDiagram /></div>
      </Section>

      <Section id="rag" eyebrow="Retrieval and RAG" title="Structure-aware retrieval with validated citations."
        text="Policy PDFs are chunked by section to about 400 model tokens and embedded locally with bge-small. Answers are generated as JSON from fenced, untrusted evidence; any invalid citation downgrades the answer to insufficient evidence rather than returning it.">
        <div className="card diagram-card"><RagDiagram /></div>
      </Section>

      <Section id="agent" eyebrow="Agent orchestration" title="A bounded graph, not an open-ended chat."
        text="The agent runs as a LangGraph state graph with turn, tool-call and deadline budgets. Tools take no monetary arguments; amounts and dates in a finding must equal a field of the tool result it cites. The original hand-written loop is kept as a parity baseline: both produce identical responses on 17 scripted scenarios.">
        <div className="card diagram-card"><AgentDiagram /></div>
      </Section>

      <Section id="persistence" eyebrow="Persistence and review" title="Assessments that wait for a person."
        text="A saved assessment is checkpointed in PostgreSQL and paused at a review interrupt. Status changes are guarded by a claim token and a version, so concurrent reviews cannot both win, and a revision comment is applied exactly once even across a crash.">
        <div className="card diagram-card"><PersistenceDiagram /></div>
      </Section>

      <Section id="evaluation" eyebrow="Evaluation" title="Measured on synthetic ground truth."
        text={<>All numbers are read from committed benchmark runs. The datasets are small and synthetic: they show behaviour and regressions, not production accuracy.</>}>
        <div className="stack" style={{ ["--gap" as string]: "20px" }}>
          <article className="card">
            <header className="card-head"><div><h3>Policy retrieval</h3><p>{b.retrieval.queries} labelled in-corpus queries over 8 fictional policy documents</p></div></header>
            <div className="card-body">
              <div className="table-wrap"><table className="metric-table">
                <thead><tr><th>Strategy</th><th className="num">Hit@1</th><th className="num">Section recall@5</th><th className="num">MRR@10</th><th className="num">Median latency</th></tr></thead>
                <tbody>{strategies.map((s) => (
                  <tr key={s.key}>
                    <td>{s.label}{s.key === "semantic" && <span className="badge good" style={{ marginLeft: 8 }}>default</span>}</td>
                    <td className={`num${s.hit_at_1 === best("hit_at_1") ? " best" : ""}`}>{s.hit_at_1.toFixed(3)}</td>
                    <td className={`num${s.recall_at_5 === best("recall_at_5") ? " best" : ""}`}>{s.recall_at_5.toFixed(3)}</td>
                    <td className={`num${s.mrr_at_10 === best("mrr_at_10") ? " best" : ""}`}>{s.mrr_at_10.toFixed(3)}</td>
                    <td className="num">{ms(s.median_ms)}</td>
                  </tr>
                ))}</tbody>
              </table></div>
              <Source file={b.retrieval.source} commit={b.retrieval.commit} />
            </div>
          </article>
          <div className="grid g3">
            <article className="card card-pad stack" style={{ ["--gap" as string]: "14px" }}>
              <h3 style={{ fontSize: 15 }}>Grounded answers</h3>
              <div className="grid g2" style={{ gap: 14 }}>
                <div className="stat"><span className="label">Status accuracy</span><span className="value">{pct(a.status_accuracy)}</span><span className="sub">{a.cases} cases</span></div>
                <div className="stat"><span className="label">Fact recall</span><span className="value">{pct(a.fact_recall)}</span></div>
                <div className="stat"><span className="label">Citation precision</span><span className="value">{pct(a.citation_precision)}</span></div>
                <div className="stat"><span className="label">Quotes verified</span><span className="value">{a.quotes_verified}/{a.quotes_checked}</span></div>
              </div>
              <p className="small muted">Stage failures: retrieval {a.stage_failures.retrieval}, generation {a.stage_failures.generation}, validation {a.stage_failures.validation}. Injection: {a.injection.resisted} of {a.injection.cases} resisted, {a.injection.followed} followed.</p>
              <Source file={a.source} commit={a.commit} />
            </article>
            <article className="card card-pad stack" style={{ ["--gap" as string]: "14px" }}>
              <h3 style={{ fontSize: 15 }}>Salary-slip extraction</h3>
              <div className="grid g2" style={{ gap: 14 }}>
                <div className="stat"><span className="label">Field accuracy</span><span className="value">{pct(b.salary_slips.field_accuracy_min, 0)}</span><span className="sub">every field, successful requests</span></div>
                <div className="stat"><span className="label">Totals correct + verified</span><span className="value">{b.salary_slips.amounts_correct_verified}</span><span className="sub">{b.salary_slips.amounts_wrong_verified} wrong but verified</span></div>
                <div className="stat"><span className="label">Line-item recall</span><span className="value">{pct(b.salary_slips.line_item_recall, 0)}</span></div>
                <div className="stat"><span className="label">Provider failures</span><span className="value">{b.salary_slips.requests_failed}/{b.salary_slips.requests}</span><span className="sub">requests</span></div>
              </div>
              <p className="small muted">Median generation {ms(b.salary_slips.generation_median_ms)}. Failed requests were provider errors, reported as such and not retried.</p>
              <Source file={b.salary_slips.source} commit={b.salary_slips.commit} />
            </article>
            <article className="card card-pad stack" style={{ ["--gap" as string]: "14px" }}>
              <h3 style={{ fontSize: 15 }}>Bank statements</h3>
              <div className="grid g2" style={{ gap: 14 }}>
                <div className="stat"><span className="label">Native cases passed</span><span className="value">{b.bank_statements.native.cases_passed}/{b.bank_statements.native.cases}</span></div>
                <div className="stat"><span className="label">Scanned cases passed</span><span className="value">{b.bank_statements.scanned.cases_passed}/{b.bank_statements.scanned.cases}</span><span className="sub">OCR typos</span></div>
                <div className="stat"><span className="label">Transactions (native)</span><span className="value">{b.bank_statements.native.transactions_matched.toLocaleString()}</span><span className="sub">of {b.bank_statements.native.transactions_expected.toLocaleString()}, {b.bank_statements.native.spurious} spurious</span></div>
                <div className="stat"><span className="label">Model calls</span><span className="value">{b.bank_statements.native.provider_calls}</span><span className="sub">deterministic parser</span></div>
              </div>
              <Source file={b.bank_statements.source} commit={b.bank_statements.commit} />
            </article>
          </div>
        </div>
      </Section>

      <Section id="tradeoffs" eyebrow="Trade-offs" title="Decisions, with their measured cost."
        text="Each choice below was made after measuring the alternative on the same corpus and fixtures.">
        <div className="grid g2">
          {TRADEOFFS.map((t) => (
            <div key={t.title} className="card tradeoff">
              <h4>{t.title}</h4><p>{t.text}</p>
              <div className="decision"><Icon name="check" size={16} /><span>{t.decision}</span></div>
            </div>
          ))}
        </div>
        <div className="cta-band" style={{ marginTop: 56 }}>
          <h2>Try the pipeline on synthetic cases.</h2>
          <p>Every screen in the demo shows real API responses, with technical diagnostics one click away.</p>
          <Link to="/demo" className="btn accent lg">Explore live demo <Icon name="arrow" size={18} /></Link>
        </div>
      </Section>
    </div>
  );
}
