<div align="center">

# Credence

**Financial document intelligence for income verification.** · **[Live demo: credence-di.vercel.app](https://credence-di.vercel.app/)**
Reads salary slips and bank statements, reconciles the figures in code, and has a bounded AI agent assemble evidence a human reviewer can check line by line.

[![Live demo](https://img.shields.io/badge/live_demo-recorded_showcase-0d6e66)](https://credence-di.vercel.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-service-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL_17-pgvector-4169E1?logo=postgresql&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3-1C3C3C)
![React](https://img.shields.io/badge/React_19-TypeScript-61DAFB?logo=react&logoColor=black)
![Tests](https://img.shields.io/badge/tests-627_offline_%2B_22_frontend-1f7a44)
![Data](https://img.shields.io/badge/data-synthetic_only-9a5b06)

</div>

> **Scope.** Credence is an engineering project built on fictional lending policies and synthetic documents. It prepares evidence; it never approves, rejects or scores a loan. The service itself is not deployed and has no users; the [live demo](https://credence-di.vercel.app/) is a static copy of the interface that shows recorded runs.

https://github.com/user-attachments/assets/3916c397-a0e4-4df8-b2da-44298965c945

**Walkthrough (2 min 40 s, with narration; unmute the player):** a narrated tour of the running application on synthetic cases, from the source PDFs to a released evidence report, with highlights on what each step checks. Recorded from the real UI with no model calls (a recorded extraction and previously saved assessments); the voice is synthesized. The same file is in the repository: [`docs/assets/credence-intro.mp4`](docs/assets/credence-intro.mp4).

![Credence overview page](docs/assets/overview.png)

## Product preview

| Documents: source PDF beside line-cited fields | Analysis: deterministic salary-credit match |
|---|---|
| ![Documents step](docs/assets/workspace-documents.png) | ![Analysis step](docs/assets/workspace-analysis.png) |
| **Review: findings, policy quotes, reviewer actions** | **Architecture: diagrams, benchmarks, trade-offs** |
| ![Review step](docs/assets/workspace-review.png) | ![Architecture page](docs/assets/architecture.png) |

Screenshots are of the running application on synthetic case C01.

## The problem

Verifying income means matching a payslip to a bank credit and to a policy clause. A general chatbot can summarise those documents fluently, but a reviewer cannot audit a summary:

| A chatbot answer | What a reviewer needs | What Credence does |
|---|---|---|
| "The salary of about ₹36,000 appears to be credited regularly." | The exact amount, and where it is printed | Every value carries its page and line, and code confirms the complete amount is printed there |
| Arithmetic done by the model | Totals that can be recomputed | Reconciliation and matching are Decimal arithmetic in plain code |
| "This satisfies the income requirement." | The policy text itself | Requirements carry a quote the server finds in the policy; interpretation is marked *not verified* |
| A decision | Evidence, with the decision left to a person | Decision wording is removed by the server; a person reviews and releases each report |

## Core capabilities

- **Salary-slip extraction.** Native or scanned PDFs (OCR). A model transcribes each value with a line reference; code verifies it and reconciles earnings, deductions and net pay.
- **Bank-statement parsing.** A deterministic table parser with running-balance reconciliation. No model call.
- **Salary-credit matching.** Finds the credit that pays the slip: exact amount, employer or salary wording, date window. Seven explicit outcomes, including *ambiguous* and *inconclusive*.
- **Policy retrieval.** Structure-aware chunking, local embeddings and pgvector search over a fictional lending policy, with keyword, hybrid and reranked strategies measured against it.
- **Bounded assessment agent.** A LangGraph tool-calling agent with fixed turn, tool and time budgets. Findings whose figures or quotes do not check out are dropped and listed.
- **Human review that survives restarts.** Saved assessments pause for a reviewer, are checkpointed in PostgreSQL, and apply each revision comment exactly once.

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        UI["Showcase frontend<br/>React + Vite"]
        WB["Developer Workbench<br/>/playground"]
    end

    subgraph API["FastAPI service (single worker)"]
        FIN["Financial documents<br/>slip extraction · statement parser<br/>salary-credit match"]
        RET["Retrieval and answers<br/>semantic · keyword · hybrid · rerank<br/>grounded answers with citations"]
        AG["Assessment agent<br/>LangGraph, bounded tool loop"]
        REV["Saved assessments<br/>review interrupt · release"]
        GATE["Bounded gates<br/>inference · OCR · LLM slots"]
    end

    subgraph Stores["Stores and models"]
        PG[("PostgreSQL + pgvector<br/>documents · vectors · checkpoints")]
        ES[("Elasticsearch<br/>BM25 index")]
        LOCAL["Local models<br/>bge-small · MiniLM cross-encoder · Tesseract"]
        LLM["Gemini<br/>behind a provider interface"]
    end

    UI --> FIN & AG & REV
    WB --> RET
    AG -- "typed tools" --> FIN
    AG -- "policy_lookup" --> RET
    REV --> AG
    FIN & RET & AG --> GATE
    GATE --> LOCAL & LLM
    RET --> PG
    RET -.-> ES
    REV --> PG
    PG -. "transactional outbox" .-> ES
```

PostgreSQL is the source of truth; Elasticsearch is optional and rebuilt from it. The diagram is drawn from the code in `app/`; the in-app Architecture page has one diagram per subsystem.

## Engineering highlights

- **The model transcribes; code verifies and calculates.** An unverified value is returned marked and excluded from arithmetic, never corrected or derived.
- **"Not checked" is never zero.** A reconciliation step that touches a missing or ambiguous row reports `not_checked`.
- **Claims are tied to fields.** Every amount and date in an agent finding must equal a named field of a cited tool result. No tool accepts a monetary argument.
- **A framework adopted with a baseline.** The LangGraph orchestrator and the original hand-written loop share the same step functions and must give identical results on 17 scripted scenarios.
- **Crash-safe review.** Lease-based claims, optimistic versioning and checkpoints; database tests kill the process at each awkward moment and check that a revision is applied exactly once.
- **Two stores kept honest.** A transactional outbox feeds Elasticsearch; search hits are hydrated from PostgreSQL and stale ids are dropped and counted.
- **Bounded resources.** One inference at a time through a gate that a cancelled request cannot release early; no database connection held during model, OCR or provider calls.
- **Failures are part of the record.** Regressions, a followed prompt injection and provider errors are all kept in the committed benchmarks.

The reasoning, alternatives and bugs behind these are in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Evaluation

All results come from committed runs on **small synthetic datasets**. They describe behaviour on generated documents with known ground truth, not performance on real documents.

**Financial documents**

| What | Dataset | Result | Read it with this in mind |
|---|---|---|---|
| Bank statements, native PDF | 12 statements, 1,581 transactions | 1,581 matched, 0 spurious, 12 / 12 cases | No model call |
| Bank statements, scanned | 11 statements | 7 / 11 cases | OCR misreads; a misread that is still a valid number passes reconciliation |
| Salary slips, accuracy when extraction succeeded | 20 successful extractions | 52 / 52 totals correct and verified, 0 wrong-but-verified | Accuracy only; see the next row |
| Salary slips, reliability | 26 requests | 20 succeeded, 6 failed with provider errors | Failures returned an error, not partial data; not retried |

**Policy retrieval** (32 labelled questions, 8 fictional policy documents, 49 passages)

| Strategy | Hit@1 | Recall@5 | MRR@10 | Median latency |
|---|---|---|---|---|
| Semantic (default) | 0.938 | 0.969 | 0.958 | 31 ms |
| Keyword (BM25) | 0.812 | 0.891 | 0.855 | 26 ms |
| Hybrid (RRF, depth 10) | 0.906 | 0.969 | 0.933 | 43 ms |
| Semantic + cross-encoder | 0.938 | 0.969 | 0.969 | 159 ms |

Semantic search stays the default: hybrid fixed two questions and regressed three; reranking only reorders an already complete top 10. Latency is indicative (development laptop).

**Grounded answers** (44 cases, including 4 with planted instructions)

| Measure | Result | Read it with this in mind |
|---|---|---|
| Expected status | 43 / 44 | |
| Fact recall | 0.958 | |
| Cited quotes found in their source | 45 / 45 | Proves the text exists, not that the answer is faithful to it; faithfulness is not verified |
| Planted instructions ignored | 3 / 4 | One was followed; a safeguard was added afterwards and its live effect is unmeasured |

Reconciliation shows that printed figures agree with each other. It does not show that a document is authentic.

Raw results and reports: [`benchmarks/bank_statements/`](benchmarks/bank_statements/deterministic-2026-12-16/) · [`benchmarks/salary_slips/`](benchmarks/salary_slips/slips-2026-12-15/) · [`benchmarks/retrieval/`](benchmarks/retrieval/rerank-2026-12-12/) · [`benchmarks/answers/`](benchmarks/answers/full-2026-12-14/) · [`benchmarks/agent/`](benchmarks/agent/)

## Quick start

Requires Python 3.10+, Docker and Node.js 20+.

```bash
# 1. Python environment
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# 2. Configuration and database
cp .env.example .env                   # set POSTGRES_PASSWORD (and the URLs to match)
docker compose up -d                   # PostgreSQL + pgvector, Elasticsearch (both bound to 127.0.0.1)
python -m app.db migrate

# 3. Run the service (first start downloads the two small local models)
uvicorn app.main:app --port 8016

# 4. In a second terminal: ingest the fictional policy corpus (used by the agent's policy lookup)
python scripts/synthetic_corpus.py ingest --base-url http://127.0.0.1:8016

# 5. Start the frontend
cd frontend && npm install && npm run dev     # http://127.0.0.1:5173
```

Optional settings in `.env`:

- `GEMINI_API_KEY` enables salary-slip extraction, grounded answers and the agent. Without it those endpoints answer `503 llm_unavailable`; statement parsing and matching still work, and the workspace can open recorded salary-slip responses.
- `OCR_TESSDATA_PATH` (a folder containing `eng.traineddata`) enables scanned PDFs.

Tests:

```bash
python -m pytest                       # 627 tests: offline, no database, fake models
python -m pytest -m db                 # persistence, retrieval and review tests on credence_test
cd frontend && npm test && npm run build
```

## Hosted showcase

The live demo at **https://credence-di.vercel.app/** is a static build of the frontend, hosted without any backend (`npm run build:showcase`, configured for Vercel in `frontend/vercel.json`). It contains the walkthrough video and the six synthetic cases, and every step it shows is a response recorded from the real service by `scripts/record_showcase.py`, labelled "Recorded run" with its source file and commit (`benchmarks/showcase/showcase-2026-12-26/`). Nothing runs live there: no uploads, no model calls and no reviewer actions. Those need the local setup above.

## Documentation

| Document | Contents |
|---|---|
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Problems, alternatives, selected approaches, bugs that changed the design, trade-offs, remaining limits |
| [`docs/REFERENCE.md`](docs/REFERENCE.md) | Every endpoint, contract, limit and error code; evaluation runners; module layout |
| [`benchmarks/`](benchmarks/) | Committed evaluation runs with provenance (never edited after a run) |
| [`.env.example`](.env.example) | All configuration, with comments |
| `http://127.0.0.1:8016/docs` | OpenAPI reference of the running service |
| `http://127.0.0.1:8016/playground` | Developer Workbench (local only) |

## Limitations and scope

- **Synthetic data only.** No real payslip, statement or policy has been evaluated, and no claim is made about real-world accuracy.
- **Not a decision system.** No approval, rejection or scoring, by design.
- **Authenticity is out of scope.** A forged document whose figures add up will reconcile.
- **Faithfulness is not verified.** Quotes are checked for existence; whether a claim reads them correctly is left to the reviewer and labelled as such.
- **No authentication.** Reviewers are named, not authenticated; review endpoints accept local connections only.
- **Provider errors are not retried.** A failed model call fails the request or stops the agent run with what it has.
- **Scans are clean synthetic renders.** No skew, noise or handwriting.
- **Local only.** No deployment, CI or monitoring.
