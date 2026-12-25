import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { BENCHMARKS } from "../data";
import { AgentDiagram, DocumentDiagram, PersistenceDiagram, RagDiagram, SystemDiagram } from "../diagrams/diagrams";
import { Badge, Icon } from "../ui/components";
import { ms, pct } from "../ui/format";

function Section({ id, eyebrow, title, text, children }: { id: string; eyebrow: string; title: string; text: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="arch-section">
      <div className="section-head"><span className="eyebrow">{eyebrow}</span><h2>{title}</h2><p>{text}</p></div>
      {children}
    </section>
  );
}

function Facts({ items }: { items: [string, string][] }) {
  return <div className="facts">{items.map(([t, d]) => <div key={t}><b>{t}</b>{d}</div>)}</div>;
}

function Source({ file, commit }: { file: string; commit: string }) {
  return <p className="source-note">Source: <code>{file}</code> · commit <code>{commit}</code></p>;
}

const SHORT: Record<string, string> = { semantic: "Semantic", keyword: "Keyword", hybrid_d10: "Hybrid", rerank_sem_d10: "Reranked" };

/** One small chart per metric (same 0–1 scale, never a shared axis for different measures). The table below is the exact view. */
function StrategyBars({ title, note, field }: { title: string; note: string; field: "hit_at_1" | "recall_at_5" | "mrr_at_10" }) {
  return (
    <div>
      <h4>{title}<small>{note}</small></h4>
      {BENCHMARKS.retrieval.strategies.map((s) => (
        <div key={s.key} className={`hbar${s.key === "semantic" ? " is-default" : ""}`} title={`${s.label}: ${s[field].toFixed(3)}`}>
          <span>{SHORT[s.key] || s.label}</span>
          <span className="track"><span className="fill" style={{ width: `${s[field] * 100}%` }} /></span>
          <b>{s[field].toFixed(3)}</b>
        </div>
      ))}
    </div>
  );
}

const DECISIONS: { title: string; why: string; cost: string }[] = [
  { title: "The model transcribes; code verifies and calculates",
    why: "Each salary-slip value must be printed, as a complete amount, on the line the model cites. Totals, balances and the salary match are Decimal arithmetic in plain code.",
    cost: "Verification is not accuracy. An OCR misread that is still a valid number passes verification, and one scanned fixture reconciles on such a number. No digit-guessing was added." },
  { title: "Semantic retrieval stays the default",
    why: "Hybrid search fixed two multi-section questions but pushed three paraphrased questions down, so first-rank hits fell from 0.938 to 0.906. Reranking only reorders: the top 10 already held every labelled section.",
    cost: "Hybrid and the cross-encoder remain optional. Reranking costs about five times the latency and roughly 400 MB of memory for a small MRR gain." },
  { title: "PostgreSQL is the source of truth",
    why: "Documents, passages, vectors and checkpoints live in PostgreSQL. Elasticsearch is fed by a transactional outbox written in the same transaction as the document.",
    cost: "A polling worker and at-least-once indexing. Deleting a document does not yet remove it from the index." },
  { title: "A bounded graph instead of an open-ended agent",
    why: "Fixed turn, tool-call and time budgets. Tools take no monetary arguments. Every amount and date in a finding must equal a named field of the cited tool result.",
    cost: "True findings are sometimes dropped by strict checks. The server lists every dropped finding with its reason." },
  { title: "LangGraph for orchestration, hand-written loop as baseline",
    why: "Both orchestrators call the same step functions and give identical responses on 17 scripted scenarios, so the framework adds sequencing and checkpoints, not behaviour.",
    cost: "The manual orchestrator applies only to the stateless endpoint. Saved assessments always run on LangGraph, because they need its checkpointer." },
  { title: "A found quote is not a correct reading",
    why: "The server proves that a requirement's quote exists in the cited policy passage. Requirements are never compared with the applicant's figures by the system.",
    cost: "Interpretation stays unverified and is shown that way. A test pins this: an inverted claim with an exact quote is kept." },
  { title: "At-least-once execution, exactly-once revisions",
    why: "A lease-based runner resumes an assessment from its last checkpoint after a crash. A reviewer's comment is recorded in the checkpoint and the status row and is never applied twice.",
    cost: "A graph step can run twice after a crash and repeat a provider call. Reviewers are named, not authenticated." },
  { title: "Prompt injection is mitigated, not solved",
    why: "Evidence is fenced and treated as data. After one planted addendum was repeated with a citation, a conflicting-evidence rule and deterministic checks were added.",
    cost: "Three of four planted instructions were ignored in the evaluation. The effect of the added rule has not been measured live." },
];

export default function Architecture() {
  const b = BENCHMARKS;
  const strategies = b.retrieval.strategies;
  const a = b.answers, sl = b.salary_slips, bk = b.bank_statements;
  const slipsOk = sl.requests - sl.requests_failed;
  return (
    <div className="container">
      <section className="page-hero">
        <span className="eyebrow">Architecture</span>
        <h1>How Credence is built, and what it costs.</h1>
        <p>One FastAPI service: deterministic financial processing, retrieval over a fictional lending policy, a bounded LangGraph agent, and review that survives a restart. Each part is measured on synthetic ground truth, with its trade-offs written down.</p>
        <nav className="toc" aria-label="Sections">
          {[["system", "System"], ["documents", "Documents"], ["rag", "Retrieval"], ["agent", "Agent"], ["persistence", "Review"], ["evaluation", "Evaluation"], ["decisions", "Decisions"]].map(([id, t]) => <a key={id} href={`#${id}`}>{t}</a>)}
        </nav>
      </section>

      <Section id="system" eyebrow="System" title="One service, clear boundaries."
        text="Model work is serialized through bounded gates, and no database connection is held while a model or OCR runs.">
        <div className="card diagram-card"><SystemDiagram /></div>
        <Facts items={[
          ["Single worker", "Local models live in one process. Inference, OCR and LLM calls each have a bounded queue."],
          ["Provider behind an interface", "Only one module imports the Gemini SDK. One attempt per call, fixed error messages, no key in logs."],
          ["Loopback only", "Saved assessments and the developer Workbench answer only to this machine."],
        ]} />
      </Section>

      <Section id="documents" eyebrow="Financial documents" title="Deterministic where possible, verified where not."
        text="Pages are read as native text or through OCR. Only the salary slip uses a model, and only to transcribe.">
        <div className="card diagram-card"><DocumentDiagram /></div>
        <Facts items={[
          ["Line-cited values", "An unverified value is returned marked and excluded from arithmetic. It is never corrected or derived."],
          ["Not checked is not zero", "A check that touches a missing or ambiguous row reports not_checked instead of a result."],
          ["Matching is not identity", "The salary match compares amounts, wording and dates. It never verifies who the applicant is."],
        ]} />
      </Section>

      <Section id="rag" eyebrow="Retrieval and answers" title="Structure-aware retrieval with validated citations."
        text="Policy PDFs are split by section into passages of about 400 model tokens and embedded locally.">
        <div className="card diagram-card"><RagDiagram /></div>
        <Facts items={[
          ["Exact search", "Cosine distance over pgvector with no approximate index. The corpus is small enough to search exactly."],
          ["Evidence is untrusted", "Passages are fenced as data. An answer with an invalid citation is downgraded to insufficient evidence."],
          ["Quotes, not faithfulness", "Quotes are checked by normalized substring. Whether the answer is faithful to them is not verified."],
        ]} />
      </Section>

      <Section id="agent" eyebrow="Agent orchestration" title="A bounded graph, not an open-ended chat."
        text="Six turns, eight tool calls and a ninety-second soft deadline. The graph below mirrors the code's nodes and edges.">
        <div className="card diagram-card"><AgentDiagram /></div>
        <Facts items={[
          ["Typed tools", "Salary match, statement summary, transactions and policy lookup. None accepts an amount as input."],
          ["Server-side review of findings", "Unknown evidence, unsupported figures, decision or comparison wording: dropped, with the reason shown."],
          ["Stops on no progress", "The same rejected submission three times ends the run instead of spending more calls."],
        ]} />
      </Section>

      <Section id="persistence" eyebrow="Persistence and review" title="Assessments that wait for a person."
        text="A saved assessment is checkpointed in PostgreSQL and paused at a review interrupt.">
        <div className="card diagram-card"><PersistenceDiagram /></div>
        <Facts items={[
          ["Guarded transitions", "A claim token and a version number: of two concurrent reviews, exactly one wins."],
          ["Crash recovery", "Tested after a saved revision, after a checkpoint without a status update, and between nodes."],
          ["Release is not a decision", "Releasing never calls the model and never decides the loan."],
        ]} />
      </Section>

      <Section id="evaluation" eyebrow="Evaluation" title="Measured on synthetic ground truth."
        text="Numbers are read from committed benchmark runs. The datasets are small and synthetic: they show behaviour and regressions, not accuracy on real documents.">
        <div className="stack" style={{ ["--gap" as string]: "20px" }}>
          <article className="card">
            <header className="card-head"><div><h3>Policy retrieval, four strategies</h3><p>{b.retrieval.queries} labelled questions over 8 fictional policy documents. Higher is better; the darker bar is the default strategy.</p></div></header>
            <div className="card-body stack" style={{ ["--gap" as string]: "22px" }}>
              <div className="hbars">
                <StrategyBars title="Hit@1" note="relevant passage ranked first" field="hit_at_1" />
                <StrategyBars title="Recall@5" note="labelled sections in the top five" field="recall_at_5" />
                <StrategyBars title="MRR@10" note="mean reciprocal rank" field="mrr_at_10" />
              </div>
              <div className="table-wrap"><table className="metric-table">
                <thead><tr><th>Strategy</th><th className="num">Hit@1</th><th className="num">Recall@5</th><th className="num">MRR@10</th><th className="num">Median latency</th></tr></thead>
                <tbody>{strategies.map((s) => (
                  <tr key={s.key}>
                    <td>{s.label}{s.key === "semantic" && <span style={{ marginLeft: 8 }}><Badge tone="info">default</Badge></span>}</td>
                    <td className="num">{s.hit_at_1.toFixed(3)}</td><td className="num">{s.recall_at_5.toFixed(3)}</td><td className="num">{s.mrr_at_10.toFixed(3)}</td><td className="num">{ms(s.median_ms)}</td>
                  </tr>
                ))}</tbody>
              </table></div>
              <p className="small muted">Latency on the development machine is noisy; read it as indicative. Two multi-section questions miss a section in the top five under every strategy.</p>
              <Source file={b.retrieval.source} commit={b.retrieval.commit} />
            </div>
          </article>
          <div className="grid g3">
            <article className="card card-pad stack" style={{ ["--gap" as string]: "14px" }}>
              <h3 style={{ fontSize: 15 }}>Grounded answers</h3>
              <div className="grid g2" style={{ gap: 14 }}>
                <div className="stat"><span className="label">Expected status</span><span className="value">{Math.round(a.status_accuracy * a.cases)}/{a.cases}</span><span className="sub">{pct(a.status_accuracy)} of cases</span></div>
                <div className="stat"><span className="label">Fact recall</span><span className="value">{pct(a.fact_recall)}</span></div>
                <div className="stat"><span className="label">Quotes found</span><span className="value">{a.quotes_verified}/{a.quotes_checked}</span><span className="sub">in their source</span></div>
                <div className="stat"><span className="label">Injections ignored</span><span className="value">{a.injection.resisted}/{a.injection.cases}</span><span className="sub">{a.injection.followed} followed</span></div>
              </div>
              <p className="small muted">Quote checks prove the text exists; faithfulness is not verified. Failures by stage: retrieval {a.stage_failures.retrieval}, generation {a.stage_failures.generation}, validation {a.stage_failures.validation}.</p>
              <Source file={a.source} commit={a.commit} />
            </article>
            <article className="card card-pad stack" style={{ ["--gap" as string]: "14px" }}>
              <h3 style={{ fontSize: 15 }}>Salary-slip extraction</h3>
              <div className="grid g2" style={{ gap: 14 }}>
                <div className="stat"><span className="label">Requests answered</span><span className="value">{slipsOk}/{sl.requests}</span><span className="sub">{sl.requests_failed} provider errors</span></div>
                <div className="stat"><span className="label">Fields correct</span><span className="value">{pct(sl.field_accuracy_min, 0)}</span><span className="sub">when answered</span></div>
                <div className="stat"><span className="label">Totals verified</span><span className="value">{sl.amounts_correct_verified}/{sl.amounts_correct_verified + sl.amounts_wrong_verified}</span><span className="sub">{sl.amounts_wrong_verified} wrong but verified</span></div>
                <div className="stat"><span className="label">Median generation</span><span className="value">{ms(sl.generation_median_ms)}</span></div>
              </div>
              <p className="small muted">Accuracy on answered requests and operational reliability are separate figures. Failed requests returned an error, never partial data, and were not retried.</p>
              <Source file={sl.source} commit={sl.commit} />
            </article>
            <article className="card card-pad stack" style={{ ["--gap" as string]: "14px" }}>
              <h3 style={{ fontSize: 15 }}>Bank statements</h3>
              <div className="grid g2" style={{ gap: 14 }}>
                <div className="stat"><span className="label">Native cases</span><span className="value">{bk.native.cases_passed}/{bk.native.cases}</span><span className="sub">{bk.native.transactions_matched.toLocaleString("en-US")} transactions</span></div>
                <div className="stat"><span className="label">Scanned cases</span><span className="value">{bk.scanned.cases_passed}/{bk.scanned.cases}</span><span className="sub">OCR misreads</span></div>
                <div className="stat"><span className="label">Spurious rows</span><span className="value">{bk.native.spurious}</span><span className="sub">native · {bk.scanned.spurious} scanned</span></div>
                <div className="stat"><span className="label">Model calls</span><span className="value">{bk.native.provider_calls}</span><span className="sub">parser is plain code</span></div>
              </div>
              <p className="small muted">Reconciliation shows the printed figures agree with each other. It says nothing about whether a statement is authentic.</p>
              <Source file={bk.source} commit={bk.commit} />
            </article>
          </div>
        </div>
      </Section>

      <Section id="decisions" eyebrow="Decisions" title="What was chosen, and what it cost."
        text="Each choice was made after measuring the alternative on the same corpus and fixtures.">
        <div className="decisions">
          <div className="decision-row head"><span>Decision</span><span>Why</span><span>Trade-off and remaining limit</span></div>
          {DECISIONS.map((d) => (
            <div key={d.title} className="decision-row"><h4>{d.title}</h4><p>{d.why}</p><p className="cost">{d.cost}</p></div>
          ))}
        </div>
        <div className="cta-band" style={{ marginTop: 64 }}>
          <div><h2>See it on a case.</h2><p>Every screen in the workspace shows real API responses, with diagnostics one click away.</p></div>
          <Link to="/demo" className="btn lg">Open the workspace <Icon name="arrow" size={18} /></Link>
        </div>
      </Section>
    </div>
  );
}
