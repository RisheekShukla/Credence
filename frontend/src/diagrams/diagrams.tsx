// The diagrams describe the implemented system (see README.md and CLAUDE.md); nothing here is aspirational.
import { Flow } from "./Flow";

export function WorkflowDiagram() {
  const y = 40, h = 76, w = 186;
  return (
    <Flow title="Credence end-to-end workflow" width={1100} height={200}
      nodes={[
        { id: "docs", x: 10, y, w, h, tag: "Input", title: "Financial documents", sub: "Salary slip · bank statement", tone: "plain" },
        { id: "extract", x: 232, y, w, h, tag: "Extract", title: "Read and verify", sub: "Native text or OCR, line refs", tone: "accent" },
        { id: "reconcile", x: 454, y, w, h, tag: "Check", title: "Reconcile and match", sub: "Decimal arithmetic, no LLM", tone: "good" },
        { id: "agent", x: 676, y, w, h, tag: "Analyse", title: "Agent assessment", sub: "Tools + policy citations", tone: "violet" },
        { id: "review", x: 898, y, w: 192, h, tag: "Decide", title: "Human review", sub: "Release or request revision", tone: "ink" },
      ]}
      edges={[{ from: "docs", to: "extract" }, { from: "extract", to: "reconcile" }, { from: "reconcile", to: "agent" }, { from: "agent", to: "review" },
        { from: "review", to: "agent", label: "Reviewer requests a revision", below: true }]}
    />
  );
}

export function SystemDiagram() {
  return (
    <Flow title="System architecture" width={1100} height={470}
      groups={[{ x: 0, y: 0, w: 210, h: 470, label: "Clients" }, { x: 240, y: 0, w: 560, h: 470, label: "FastAPI service · one worker" }, { x: 830, y: 0, w: 270, h: 470, label: "Stores and models" }]}
      nodes={[
        { id: "ui", x: 20, y: 60, title: "Showcase frontend", sub: "React · this site", tone: "ink" },
        { id: "wb", x: 20, y: 160, title: "Workbench", sub: "Developer debugging", tone: "muted" },
        { id: "eval", x: 20, y: 260, title: "Evaluation runners", sub: "scripts/ · over HTTP", tone: "muted" },
        { id: "fin", x: 260, y: 60, w: 250, title: "Financial documents", sub: "/financial/* · slips, statements, match", tone: "accent" },
        { id: "ret", x: 260, y: 160, w: 250, title: "Retrieval and answers", sub: "/retrieval/* · /rag/answer", tone: "accent" },
        { id: "agent", x: 260, y: 260, w: 250, title: "Agent (LangGraph)", sub: "/agent/assess · bounded tool loop", tone: "violet" },
        { id: "asm", x: 260, y: 360, w: 250, title: "Saved assessments", sub: "/agent/assessments · checkpointed", tone: "violet" },
        { id: "gates", x: 550, y: 260, w: 230, title: "Bounded gates", sub: "Inference · OCR · LLM slots", tone: "plain" },
        { id: "pg", x: 850, y: 60, w: 230, title: "PostgreSQL + pgvector", sub: "Source of truth · checkpoints", tone: "good" },
        { id: "es", x: 850, y: 160, w: 230, title: "Elasticsearch", sub: "BM25 index, rebuilt via outbox", tone: "plain" },
        { id: "models", x: 850, y: 260, w: 230, title: "Local models + OCR", sub: "bge-small · MiniLM · Tesseract", tone: "plain" },
        { id: "llm", x: 850, y: 360, w: 230, title: "Gemini", sub: "Behind a provider interface", tone: "warn" },
      ]}
      edges={[{ from: "ui", to: "fin" }, { from: "wb", to: "ret" }, { from: "eval", to: "agent" }, { from: "fin", to: "gates" }, { from: "ret", to: "gates" }, { from: "agent", to: "gates" },
        { from: "gates", to: "models" }, { from: "gates", to: "llm" }, { from: "ret", to: "pg" }, { from: "ret", to: "es", dashed: true }, { from: "asm", to: "agent", side: "v" }]}
    />
  );
}

export function RagDiagram() {
  const y = 30;
  return (
    <Flow title="Retrieval-augmented answer pipeline" width={1100} height={250}
      nodes={[
        { id: "pdf", x: 0, y, w: 150, tag: "Ingest", title: "Policy PDFs", sub: "PyMuPDF, page map", tone: "plain" },
        { id: "chunk", x: 185, y, w: 165, tag: "Chunk", title: "Structure-aware", sub: "~400 tokens, headings", tone: "plain" },
        { id: "embed", x: 385, y, w: 165, tag: "Embed", title: "bge-small (local)", sub: "384-dim, pinned revision", tone: "accent" },
        { id: "store", x: 585, y, w: 165, tag: "Store", title: "pgvector", sub: "+ outbox → Elasticsearch", tone: "good" },
        { id: "search", x: 185, y: 150, w: 165, tag: "Retrieve", title: "Semantic (default)", sub: "Hybrid RRF · rerank opt.", tone: "accent" },
        { id: "ctx", x: 385, y: 150, w: 165, tag: "Context", title: "Fenced evidence", sub: "E1…En, token budget", tone: "plain" },
        { id: "gen", x: 585, y: 150, w: 165, tag: "Generate", title: "Gemini, JSON schema", sub: "Temperature 0", tone: "warn" },
        { id: "val", x: 785, y: 150, w: 175, tag: "Validate", title: "Citations + quotes", sub: "Invalid → insufficient", tone: "violet" },
        { id: "q", x: 0, y: 150, w: 150, tag: "Query", title: "Question", sub: "Token-checked", tone: "muted" },
      ]}
      edges={[{ from: "pdf", to: "chunk" }, { from: "chunk", to: "embed" }, { from: "embed", to: "store" }, { from: "q", to: "search" }, { from: "search", to: "ctx" },
        { from: "ctx", to: "gen" }, { from: "gen", to: "val" }, { from: "store", to: "search", dashed: true, side: "v" }]}
    />
  );
}

export function DocumentDiagram() {
  return (
    <Flow title="Financial document processing" width={1100} height={260}
      nodes={[
        { id: "pdf", x: 0, y: 95, w: 150, tag: "Upload", title: "PDF", sub: "Page and pixel caps", tone: "plain" },
        { id: "ocr", x: 185, y: 95, w: 170, tag: "Read", title: "Native text or OCR", sub: "Tesseract @ 300 dpi", tone: "muted" },
        { id: "slip", x: 395, y: 20, w: 200, tag: "Salary slip", title: "LLM transcribes", sub: "Value + line ref, never derives", tone: "warn" },
        { id: "stmt", x: 395, y: 170, w: 200, tag: "Bank statement", title: "Deterministic parser", sub: "Column map, dates, balances", tone: "accent" },
        { id: "verify", x: 635, y: 20, w: 200, tag: "Verify", title: "Values on cited line", sub: "Complete amounts only", tone: "violet" },
        { id: "recon", x: 635, y: 170, w: 200, tag: "Reconcile", title: "Running balances", sub: "Decimal, not_checked ≠ 0", tone: "good" },
        { id: "match", x: 885, y: 95, w: 210, tag: "Match", title: "Salary credit", sub: "Window, employer, exact amount", tone: "good" },
      ]}
      edges={[{ from: "pdf", to: "ocr" }, { from: "ocr", to: "slip" }, { from: "ocr", to: "stmt" }, { from: "slip", to: "verify" }, { from: "stmt", to: "recon" },
        { from: "verify", to: "match" }, { from: "recon", to: "match" }]}
    />
  );
}

export function AgentDiagram() {
  // Mirrors app/agent/graph.py: limits -> model -> tools | nudge; tools -> submission | feedback;
  // submission -> feedback | stop (review interrupt when persistent); feedback, nudge and review -> limits.
  return (
    <Flow title="Agent orchestration graph" width={1100} height={320}
      nodes={[
        { id: "start", x: 0, y: 128, w: 120, title: "Start", sub: "Question + docs", tone: "muted" },
        { id: "limits", x: 155, y: 128, w: 150, tag: "Node", title: "limits", sub: "Turn cap, deadline", tone: "plain" },
        { id: "model", x: 340, y: 128, w: 150, tag: "Node", title: "model", sub: "Gemini, tools offered", tone: "warn" },
        { id: "tools", x: 525, y: 30, w: 160, tag: "Node", title: "tools", sub: "Match · summary · policy", tone: "accent" },
        { id: "nudge", x: 525, y: 226, w: 160, tag: "Node", title: "nudge", sub: "Text reply: ask once", tone: "plain" },
        { id: "submission", x: 745, y: 30, w: 160, tag: "Node", title: "submission", sub: "Server checks findings", tone: "violet" },
        { id: "feedback", x: 745, y: 226, w: 160, tag: "Node", title: "feedback", sub: "Results back to model", tone: "plain" },
        { id: "review", x: 962, y: 30, w: 136, tag: "Interrupt", title: "review", sub: "Human decides", tone: "ink" },
      ]}
      edges={[{ from: "start", to: "limits" }, { from: "limits", to: "model" }, { from: "model", to: "tools" }, { from: "model", to: "nudge" },
        { from: "tools", to: "submission", label: "submit" }, { from: "tools", to: "feedback", label: "data", side: "v" },
        { from: "submission", to: "review", label: "accepted" }, { from: "submission", to: "feedback", label: "rejected", side: "v" },
        { from: "feedback", to: "limits", dashed: true, side: "h" }, { from: "nudge", to: "limits", dashed: true, side: "h" }]}
    />
  );
}

export function PersistenceDiagram() {
  const y = 40;
  return (
    <Flow title="Assessment lifecycle" width={1100} height={210}
      nodes={[
        { id: "queued", x: 0, y, w: 150, title: "queued", sub: "Stored request", tone: "muted" },
        { id: "running", x: 190, y, w: 160, title: "running", sub: "Lease 300 s + heartbeat", tone: "accent" },
        { id: "review", x: 390, y, w: 180, title: "awaiting_review", sub: "Checkpoint at interrupt", tone: "warn" },
        { id: "released", x: 640, y, w: 160, title: "released", sub: "No model call", tone: "good" },
        { id: "resuming", x: 390, y: 140, w: 180, title: "resuming", sub: "Comment applied once, then review", tone: "violet" },
        { id: "failed", x: 190, y: 140, w: 160, title: "failed", sub: "After 3 attempts", tone: "plain" },
        { id: "purge", x: 850, y, w: 190, title: "purged", sub: "After retention (30 days)", tone: "muted" },
      ]}
      edges={[{ from: "queued", to: "running" }, { from: "running", to: "review" }, { from: "review", to: "released", label: "release" }, { from: "review", to: "resuming", label: "revise", side: "v" },
        { from: "running", to: "failed", label: "attempts exhausted", dashed: true, side: "v" }, { from: "released", to: "purge", dashed: true }]}
    />
  );
}
