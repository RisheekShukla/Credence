// Builds the frontend's data from committed repository artefacts. Never edit the outputs by hand.
//
//   public/cases/*.pdf              the synthetic PDFs of the demo cases (copied from data/synthetic)
//   public/cases/recorded/<slip>.json   real salary-slip extraction responses recorded by the
//                                   committed benchmark run (HTTP 200 only), with their provenance
//   src/generated/cases.json        case manifest (data/synthetic/salary_verification/cases.json)
//   src/generated/benchmarks.json   headline numbers read from benchmarks/*/results.json
//
// Nothing here calls the API or a model. A missing artefact is an error, not a silent gap.
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const FRONTEND = join(HERE, "..");
const REPO = join(FRONTEND, "..");
const OUT_CASES = join(FRONTEND, "public", "cases");
const OUT_RECORDED = join(OUT_CASES, "recorded");
const OUT_GEN = join(FRONTEND, "src", "generated");

const read = (p) => JSON.parse(readFileSync(p, "utf-8"));
const rel = (p) => relative(REPO, p).replaceAll("\\", "/");
function need(p) {
  if (!existsSync(p)) throw new Error(`missing artefact: ${rel(p)}`);
  return p;
}

for (const d of [OUT_CASES, OUT_RECORDED, OUT_GEN]) mkdirSync(d, { recursive: true });

// ───────────── demo cases ─────────────
const casesFile = need(join(REPO, "data/synthetic/salary_verification/cases.json"));
const slipPdf = (id, variant) => join(REPO, "data/synthetic/salary_slips/pdf", `${id}_${variant}.pdf`);
const statementPdf = (id, variant) =>
  id.startsWith("v")
    ? join(REPO, "data/synthetic/salary_verification/pdf", `${id}_${variant}.pdf`)
    : join(REPO, "data/synthetic/bank_statements/pdf", `${id}_${variant}.pdf`);

// Recorded slip responses: every committed salary-slip benchmark folder, main run first.
const slipRuns = readdirSync(join(REPO, "benchmarks/salary_slips"))
  .sort((a, b) => a.length - b.length || a.localeCompare(b))
  .map((folder) => join(REPO, "benchmarks/salary_slips", folder, "results.json"))
  .filter(existsSync)
  .map((file) => ({ file, data: read(file) }));

function recordedSlip(slip) {
  for (const variant of ["native", "scanned"]) {
    for (const { file, data } of slipRuns) {
      const r = data.responses && data.responses[`${slip}_${variant}`];
      if (!r || r.http_status !== 200 || !r.body) continue;
      return {
        variant,
        source: rel(file),
        label: data.run.label,
        commit: String(data.provenance.commit || "").slice(0, 7),
        recorded_at: data.run.at_utc,
        model: r.body.generation ? r.body.generation.model : null,
        body: r.body,
      };
    }
  }
  return null;
}

const manifest = read(casesFile);
const cases = [];
const copied = new Set();
const copy = (src) => {
  const name = src.split(/[\\/]/).pop();
  if (!copied.has(name)) { copyFileSync(need(src), join(OUT_CASES, name)); copied.add(name); }
  return `/cases/${name}`;
};
for (const c of manifest.cases) {
  const slipFiles = { native: copy(slipPdf(c.slip, "native")) };
  if (existsSync(slipPdf(c.slip, "scanned"))) slipFiles.scanned = copy(slipPdf(c.slip, "scanned"));
  const statementFiles = { native: copy(statementPdf(c.statement, "native")) };
  if (existsSync(statementPdf(c.statement, "scanned"))) statementFiles.scanned = copy(statementPdf(c.statement, "scanned"));
  const rec = recordedSlip(c.slip);
  let recorded = null;
  if (rec) {
    const { body, ...meta } = rec;
    writeFileSync(join(OUT_RECORDED, `${c.slip}.json`), JSON.stringify({ ...meta, body }));
    recorded = { ...meta, url: `/cases/recorded/${c.slip}.json` };
  }
  cases.push({
    id: c.id,
    title: c.title,
    slip: { id: c.slip, files: slipFiles, recorded },
    statement: { id: c.statement, files: statementFiles },
    days_before: c.days_before ?? null,
    days_after: c.days_after ?? null,
    expected_outcome: c.expect ? c.expect.outcome : null,
  });
}
writeFileSync(join(OUT_GEN, "cases.json"), JSON.stringify({ source: rel(casesFile), cases }, null, 2));

// ───────────── evaluation numbers ─────────────
const retrievalFile = need(join(REPO, "benchmarks/retrieval/rerank-2026-12-12/results.json"));
const retrieval = read(retrievalFile);
function strategy(key, label, block) {
  const m = block.metrics.all_in_corpus;
  return {
    key, label,
    hit_at_1: m.at_k["1"].hit_rate,
    recall_at_5: m.at_k["5"].section_recall,
    mrr_at_10: m.at_k["10"].mrr,
    median_ms: block.latency.top_k_request.median_ms,
  };
}

const answersFile = need(join(REPO, "benchmarks/answers/full-2026-12-14/results.json"));
const answers = read(answersFile);
const as = answers.summary;

const slipsFile = need(join(REPO, "benchmarks/salary_slips/slips-2026-12-15/results.json"));
const slips = read(slipsFile);
const ss = slips.summary;

const bankFile = need(join(REPO, "benchmarks/bank_statements/deterministic-2026-12-16/results.json"));
const bank = read(bankFile);
const bankVariant = (v) => {
  const s = bank.summary_by_variant[v];
  return {
    cases: s.cases, cases_passed: s.cases_passed,
    transactions_expected: s.transactions.expected, transactions_matched: s.transactions.matched,
    spurious: s.transactions.spurious, missed: s.transactions.missed,
    provider_calls: s.provider_calls, median_ms: s.total_ms.median,
  };
};

const benchmarks = {
  retrieval: {
    source: rel(retrievalFile),
    commit: String(retrieval.provenance.git_commit).slice(0, 7),
    queries: retrieval.metrics.all_in_corpus.queries,
    strategies: [
      strategy("semantic", "Semantic (pgvector cosine)", retrieval),
      strategy("keyword", "Keyword (Elasticsearch BM25)", retrieval.keyword),
      strategy("hybrid_d10", "Hybrid RRF, depth 10", retrieval.hybrid_d10),
      strategy("rerank_sem_d10", "Semantic + cross-encoder, depth 10", retrieval.rerank_sem_d10),
    ],
  },
  answers: {
    source: rel(answersFile),
    commit: String(answers.provenance.commit).slice(0, 7),
    cases: as.cases,
    status_accuracy: as.status_accuracy,
    fact_recall: as.fact_recall_mean,
    support_recall: as.support_recall_mean,
    citation_precision: as.citation_precision_mean,
    quotes_checked: as.verification.quotes_checked,
    quotes_verified: as.verification.quotes_verified,
    invalid_citation_cases: as.verification.invalid_citation_cases,
    stage_failures: as.stage_failures,
    injection: as.injection,
    generation_median_ms: as.latency_ms.generation.median_ms,
  },
  salary_slips: {
    source: rel(slipsFile),
    commit: String(slips.provenance.commit).slice(0, 7),
    requests: ss.cases,
    requests_failed: ss.requests_failed,
    field_accuracy_min: Math.min(...Object.values(ss.field_accuracy)),
    amounts_correct_verified: ss.amount_outcomes.correct_verified,
    amounts_wrong_verified: ss.amount_outcomes.wrong_verified,
    line_item_recall: ss.line_items.recall_mean,
    generation_median_ms: ss.generation_ms.median,
  },
  bank_statements: {
    source: rel(bankFile),
    commit: String(bank.provenance.commit).slice(0, 7),
    native: bankVariant("native"),
    scanned: bankVariant("scanned"),
  },
};
writeFileSync(join(OUT_GEN, "benchmarks.json"), JSON.stringify(benchmarks, null, 2));

console.log(`prepare: ${cases.length} cases, ${copied.size} PDFs, ${cases.filter((c) => c.slip.recorded).length} recorded slips, benchmarks from 4 runs`);
