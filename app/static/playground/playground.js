/* Credence Retrieval Playground. Vanilla JS, no build step.
 *
 * Data flow
 *   load:   GET /embeddings/model, GET /documents, GET /playground/eval-queries
 *   search: one request per selected strategy, in parallel:
 *             semantic  POST /retrieval/search   (pgvector exact cosine)
 *             keyword   POST /retrieval/keyword  (Elasticsearch BM25)
 *             hybrid    POST /retrieval/hybrid   (Reciprocal Rank Fusion of both; candidate depth + k from the controls)
 *             rerank    POST /retrieval/rerank   (cross-encoder over the semantic or hybrid pool; pool + depth from the controls)
 *           -> one "run" {key, strategy, latencyMs, response | error} each
 *   ask:    GET /rag/status (provider identity), POST /rag/answer -> the answer panel (status, answer,
 *           evidence table with citations and quote checks, timings, token usage, verification)
 *   threshold slider: re-renders acceptance from the stored runs, no request.
 *
 * `state.runs` is a list rendered as side-by-side columns, each with its own
 * diagnostics, latency and scores; a failing strategy shows its error in its
 * own column instead of hiding the others.
 */
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };

  const STRATEGIES = {
    semantic: { path: "/retrieval/search", title: "semantic · exact cosine (pgvector <=>)", scoreKind: "cosine" },
    keyword: { path: "/retrieval/keyword", title: "keyword · BM25 (Elasticsearch)", scoreKind: "bm25" },
    hybrid: { path: "/retrieval/hybrid", title: "hybrid · RRF (semantic + keyword)", scoreKind: "rrf" },
    rerank: { path: "/retrieval/rerank", title: "rerank · cross-encoder (raw logit)", scoreKind: "logit" },
  };

  const state = {
    model: null,
    documents: [],          // from GET /documents (stored documents, with model fingerprint)
    presets: [],            // labelled queries
    preset: null,           // selected labelled query, or null
    runs: [],               // [{key, strategy, scoreKind, latencyMs, response, error}]
    threshold: 0,
  };

  // ───────────────────────── bootstrap ─────────────────────────
  async function getJSON(url) {
    const r = await fetch(url);
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw apiError(r, body);
    return body;
  }

  function apiError(r, body) {
    const e = body && body.error ? `${body.error.code}: ${body.error.message}` : JSON.stringify(body, null, 2);
    return new Error(`HTTP ${r.status}\n${e}`);
  }

  async function init() {
    try {
      state.model = await getJSON("/embeddings/model");
      const m = state.model.model;
      $("#model-identity").textContent = `${m.name} · rev ${m.revision ? m.revision.slice(0, 8) : "unverified"} · fp ${m.fingerprint.slice(0, 12)}… · ${m.dimension}d`;
    } catch (e) { showError(e); }
    try {
      const listing = await getJSON("/documents?limit=200");
      state.documents = listing.documents;
      renderDocuments();
    } catch (e) {
      $("#documents").innerHTML = "";
      $("#documents").append(el("span", "muted small", `documents unavailable: ${e.message.split("\n")[0]}`));
    }
    try {
      const data = await getJSON("/playground/eval-queries");
      state.presets = data.queries;
      renderPresets();
    } catch (e) { $("#preset").disabled = true; }
  }

  // ───────────────────────── controls ─────────────────────────
  function renderDocuments() {
    const box = $("#documents");
    box.innerHTML = "";
    if (!state.documents.length) { box.append(el("span", "muted small", "no documents stored")); return; }
    const fp = state.model ? state.model.model.fingerprint : null;
    for (const d of state.documents) {
      const label = el("label");
      const cb = el("input"); cb.type = "checkbox"; cb.value = d.document_id;
      const compatible = !fp || d.model.fingerprint === fp;
      label.append(cb, el("span", compatible ? "" : "incompatible", d.filename || "(no filename)"),
        el("span", "mono", `${d.chunk_count} chunks${compatible ? "" : " · other model"}`));
      label.title = d.document_id;
      box.append(label);
    }
  }

  function selectedDocumentIds() {
    return [...document.querySelectorAll("#documents input:checked")].map((c) => c.value);
  }

  function renderPresets() {
    const sel = $("#preset");
    const groups = {};
    for (const q of state.presets) (groups[q.type] ||= []).push(q);
    for (const [type, qs] of Object.entries(groups)) {
      const og = el("optgroup"); og.label = `${type} (${qs.length})`;
      for (const q of qs) { const o = el("option", "", `${q.id} · ${q.query}`); o.value = q.id; og.append(o); }
      sel.append(og);
    }
  }

  $("#preset").addEventListener("change", (ev) => {
    const q = state.presets.find((p) => p.id === ev.target.value) || null;
    state.preset = q;
    const info = $("#preset-info");
    if (!q) { info.classList.add("hidden"); return; }
    $("#query").value = q.query;
    $("#preset-type").textContent = q.type; $("#preset-type").className = `pill ${q.type}`;
    $("#preset-id").textContent = q.id;
    $("#preset-notes").textContent = q.notes || "";
    const ul = $("#preset-expected"); ul.innerHTML = "";
    if (!q.relevant.length) ul.append(el("li", "muted", "none: out-of-corpus query, every hit is irrelevant"));
    for (const r of q.relevant) { const li = el("li"); li.append(el("span", "", r.section), " ", el("span", "mono", r.document)); ul.append(li); }
    info.classList.remove("hidden");
    renderAll();
  });

  $("#query").addEventListener("input", () => {
    if (state.preset && $("#query").value !== state.preset.query) { state.preset = null; $("#preset").value = ""; $("#preset-info").classList.add("hidden"); renderAll(); }
  });

  $("#threshold").addEventListener("input", (ev) => {
    state.threshold = parseFloat(ev.target.value);
    $("#threshold-value").textContent = state.threshold.toFixed(2);
    renderAll();  // client-side only: no request
  });

  $("#docs-clear").addEventListener("click", () => document.querySelectorAll("#documents input").forEach((c) => (c.checked = false)));
  $("#search").addEventListener("click", search);
  $("#query").addEventListener("keydown", (ev) => { if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) search(); });

  // ───────────────────────── search ─────────────────────────
  function selectedStrategies() {
    return Object.keys(STRATEGIES).filter((key) => $(`#strategy-${key}`).checked);
  }

  async function runStrategy(key, body) {
    const def = STRATEGIES[key];
    const run = { key, strategy: def.title, scoreKind: def.scoreKind, latencyMs: 0, response: null, error: null };
    if (key === "hybrid") {  // the fusion parameters apply to this strategy only
      body = { ...body, candidate_depth: parseInt($("#depth").value, 10), rrf_k: parseInt($("#rrfk").value, 10) };
    } else if (key === "rerank") {  // pool source + depth; the hybrid pool reuses the RRF k control for its order
      body = { ...body, candidates: $("#rerank-pool").value, candidate_depth: parseInt($("#rerank-depth").value, 10), rrf_k: parseInt($("#rrfk").value, 10) };
    }
    const t0 = performance.now();
    try {
      const r = await fetch(def.path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      run.latencyMs = performance.now() - t0;
      const payload = await r.json().catch(() => ({}));
      if (!r.ok) throw apiError(r, payload);
      run.response = payload;
    } catch (e) {
      run.latencyMs = performance.now() - t0;
      run.error = e.message || String(e);
    }
    return run;
  }

  async function search() {
    const query = $("#query").value;
    const topK = parseInt($("#topk").value, 10);
    const ids = selectedDocumentIds();
    const body = { query, top_k: topK };
    if (ids.length) body.document_ids = ids;   // never send []: the API rejects it on purpose
    const keys = selectedStrategies();
    if (!keys.length) { showError(new Error("select at least one strategy")); return; }

    setBusy(true);
    hideError();
    try {
      state.runs = await Promise.all(keys.map((key) => runStrategy(key, body)));  // the same body to every strategy, concurrently
      if (state.runs.every((run) => run.error)) showError(new Error(state.runs.map((run) => `${run.key}: ${run.error}`).join("\n")));
      renderAll();
    } finally {
      setBusy(false);
    }
  }

  function setBusy(busy) {
    $("#search").disabled = busy;
    $("#status").textContent = busy ? "searching…" : "";
  }
  function showError(e) { const box = $("#error"); box.textContent = e.message || String(e); box.classList.remove("hidden"); }
  function hideError() { $("#error").classList.add("hidden"); }

  // ───────────────────────── grounded answer (POST /rag/answer) ─────────────────────────
  async function loadLLMStatus() {
    try {
      const s = await getJSON("/rag/status");
      $("#llm-identity").textContent = s.configured ? `${s.provider} · ${s.model} · timeout ${s.timeout_seconds}s · budget ${s.context_budget_tokens} tok (×${s.safety_factor})` : "not configured (503)";
      $("#ask").disabled = !s.configured;
    } catch (e) { $("#llm-identity").textContent = `status unavailable: ${e.message.split("\n")[0]}`; }
  }

  async function askQuestion() {
    const question = $("#query").value;
    const ids = selectedDocumentIds();
    const body = { question, top_k: parseInt($("#ask-topk").value, 10), strategy: $("#ask-strategy").value };
    if (ids.length) body.document_ids = ids;  // never send []
    $("#ask").disabled = true; $("#ask-status").textContent = "retrieving + generating…"; hideError();
    const t0 = performance.now();
    try {
      const r = await fetch("/rag/answer", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      const payload = await r.json().catch(() => ({}));
      if (!r.ok) throw apiError(r, payload);
      renderAnswer(payload, performance.now() - t0);
    } catch (e) {
      $("#answer").classList.add("hidden");
      showError(e);
    } finally {
      $("#ask").disabled = false; $("#ask-status").textContent = "";
    }
  }

  function renderAnswer(res, browserMs) {
    const box = $("#answer"); box.classList.remove("hidden");
    const status = $("#answer-status");
    status.textContent = res.status.replace("_", " ");
    status.className = `pill ${res.status}`;
    const gen = res.generation;
    $("#answer-model").textContent = gen ? `${gen.provider} · ${gen.model} · finish ${gen.finish_reason}` : "model not called";
    $("#answer-text").textContent = res.answer || "";
    $("#answer-text").classList.toggle("hidden", !res.answer);
    $("#answer-missing").textContent = res.missing_information ? `Missing information: ${res.missing_information}` : "";

    const stats = $("#answer-stats"); stats.innerHTML = "";
    const t = res.timings_ms;
    stats.append(
      stat("retrieval / context / generation (server ms)", `${t.retrieval.toFixed(0)} / ${t.context.toFixed(0)} / ${t.generation.toFixed(0)}`),
      stat("slot wait · total · browser", `${t.generation_queue.toFixed(0)} · ${t.total.toFixed(0)} · ${browserMs.toFixed(0)} ms`),
      stat("strategy · top_k · returned", `${res.retrieval.strategy} · ${res.retrieval.top_k} · ${res.retrieval.returned}`, res.retrieval.degraded),
      stat("evidence included / omitted", `${res.context.included} / ${res.context.omitted}`, res.context.omitted > 0),
      stat("estimated tokens / budget", `${res.context.estimate.total} / ${res.context.estimate.budget_tokens}`),
    );
    if (gen) {
      const u = gen.usage;
      stats.append(stat("tokens prompt / output / thoughts", `${u.prompt_tokens ?? "—"} / ${u.output_tokens ?? "—"} / ${u.thoughts_tokens ?? "—"}`));
    }
    if (res.verification) {
      const v = res.verification;
      stats.append(
        stat("citations valid / invalid", `${v.citations_valid} / ${v.citations_invalid.length}`, v.citations_invalid.length > 0),
        stat("inline refs / invalid", `${v.inline_references.length} / ${v.inline_invalid.length}`, v.inline_invalid.length > 0),
        stat("quotes verified / checked", `${v.quotes_verified} / ${v.quotes_checked}`, v.quotes_unverified.length > 0),
        stat("sources available / deleted", `${v.citations_resolved} / ${v.citations_unresolved.length}`, v.citations_unresolved.length > 0),
        stat("downgraded", v.downgraded ? v.downgraded_reason : "no", v.downgraded),
        stat("conflicting evidence", String(v.conflicts_reported), v.conflicts_reported > 0),
        stat("faithfulness", v.faithfulness, true),
      );
      const conflicts = (res.conflicts || []).map((c) => `${c.evidence_ids.join(" vs ")}: ${c.description || "(no description)"}`).join(" · ");
      $("#answer-verification").textContent = `model status: ${v.model_status}` + (v.status_adjusted ? ` → ${res.status} (${v.status_adjusted_reason})` : "")
        + (v.fields_dropped.length ? ` · dropped: ${v.fields_dropped.join(", ")}` : "") + (conflicts ? ` · conflicts: ${conflicts}` : "");
    } else {
      $("#answer-verification").textContent = "";
    }

    const citations = new Map(res.citations.map((c) => [c.evidence_id, c]));
    const tbody = $("#answer-evidence"); tbody.innerHTML = "";
    for (const e of res.evidence) {
      const c = e.evidence_id ? citations.get(e.evidence_id) : null;
      const tr = el("tr");
      if (c) tr.className = "cited";
      if (!e.included) tr.className = "omitted";
      tr.append(
        el("td", "mono", e.evidence_id || `— (${e.omitted_reason})`), el("td", "", e.rank), el("td", "mono", e.score.toFixed(3)),
        el("td", "mono", e.document.filename || "(no filename)"), el("td", "", e.headings.length ? e.headings[e.headings.length - 1] : "—"),
        el("td", "", e.page_start === e.page_end ? e.page_start : `${e.page_start}–${e.page_end}`), el("td", "mono", `${e.token_count} (${e.estimated_tokens})`),
        el("td", c ? "found" : "", c ? `${c.source}${c.resolved ? " · available" : " · DELETED, unresolved"}` : ""),
        el("td", "small", c && c.quote ? `“${c.quote}” ${c.quote_verified === null ? "" : c.quote_verified ? "✓ in chunk" : "✗ not found"}` : ""),
      );
      tbody.append(tr);
    }
  }

  $("#ask").addEventListener("click", askQuestion);
  loadLLMStatus();

  // ───────────────────────── rendering ─────────────────────────
  function isExpected(hit) {
    if (!state.preset) return false;
    const stem = (hit.document.filename || "").replace(/\.pdf$/i, "");
    const headings = new Set(hit.heuristic_headings.map((h) => h.text));
    return state.preset.relevant.some((r) => r.document === stem && (headings.has(r.section) || hit.text.includes(r.section)));
  }

  function renderAll() {
    const runsBox = $("#runs"); runsBox.innerHTML = "";
    const diag = $("#diagnostics"); diag.innerHTML = "";
    if (!state.runs.length) { diag.classList.add("hidden"); $("#expected-vs-actual").classList.add("hidden"); $("#empty").classList.remove("hidden"); return; }
    $("#empty").classList.add("hidden");
    diag.classList.remove("hidden");
    for (const run of state.runs) { renderDiagnostics(run, diag); runsBox.append(renderRun(run)); }
    renderComparison(state.runs);
  }

  function stat(k, v, warn) { const s = el("div", `stat${warn ? " warn" : ""}`); s.append(el("div", "v", v), el("div", "k", k)); return s; }

  function renderDiagnostics(run, into) {
    into.append(el("div", "run-title", run.strategy));
    if (run.error) { into.append(stat("request latency (browser)", `${run.latencyMs.toFixed(0)} ms`), stat("error", run.error.split("\n")[0], true)); return; }
    const res = run.response;
    if (run.scoreKind === "cosine") {
      const accepted = res.results.filter((h) => h.score >= state.threshold).length;
      into.append(
        stat("request latency (browser)", `${run.latencyMs.toFixed(0)} ms`),
        stat("candidate chunks", res.corpus.candidate_chunks, res.corpus.candidate_chunks === 0),
        stat("compatible documents", res.corpus.compatible_documents),
        stat("incompatible documents", res.corpus.incompatible_documents, res.corpus.incompatible_documents > 0),
        stat("retrieved / accepted", `${res.results.length} / ${accepted}`),
        stat("query tokens", res.query_token_count),
        stat("top_k", res.top_k),
        stat("model", `${res.model.name.split("/").pop()} · ${res.model.fingerprint.slice(0, 8)}`),
      );
    } else if (run.scoreKind === "rrf") {
      const s = res.strategies.semantic, k = res.strategies.keyword, f = res.fusion;
      const degraded = res.degraded;
      const d = stat("keyword strategy", degraded ? `${k.status}: ${k.error_message || k.error_code}` : "ok", degraded);
      if (degraded) d.classList.add("degraded");
      into.append(
        stat("request latency (browser)", `${run.latencyMs.toFixed(0)} ms`),
        stat("semantic / keyword (server)", `${s.latency_ms.toFixed(0)} / ${k.latency_ms.toFixed(0)} ms`),
        stat("candidate depth · k", `${f.candidate_depth} · ${f.k}`),
        stat("candidates semantic / keyword", `${s.candidates} / ${k.candidates}`, s.candidates < f.candidate_depth || k.candidates < f.candidate_depth),
        stat("fused · in both", `${f.fused_candidates} · ${f.both_strategies}`),
        stat("returned", `${res.results.length} of top_k ${res.top_k}`),
        d,
        stat("compatible / incompatible docs", `${s.corpus.compatible_documents} / ${s.corpus.incompatible_documents}`, s.corpus.incompatible_documents > 0),
      );
      if (k.corpus) {  // index synchronization diagnostics are kept: the fingerprint filter does not prove the index is in sync
        into.append(
          stat("stored / indexed chunks", `${k.corpus.stored_chunks} / ${k.corpus.indexed_chunks}`, k.corpus.indexed_chunks !== k.corpus.stored_chunks),
          stat("index total chunks", k.corpus.index_total_chunks, k.corpus.index_total_chunks !== k.corpus.stored_chunks),
          stat("keyword matching / stale dropped", `${k.corpus.matching_hits} / ${k.stale_hits_dropped}`, k.stale_hits_dropped > 0),
        );
      }
    } else if (run.scoreKind === "logit") {
      const c = res.candidates, rr = res.rerank, s = c.semantic, k = c.keyword;
      const d = stat("keyword strategy", k ? (res.degraded ? `${k.status}: ${k.error_message || k.error_code}` : "ok") : "not used (semantic pool)", res.degraded);
      if (res.degraded) d.classList.add("degraded");
      into.append(
        stat("request latency (browser)", `${run.latencyMs.toFixed(0)} ms`),
        stat("rerank inference / slot wait (server)", `${rr.inference_ms.toFixed(0)} / ${rr.queue_wait_ms.toFixed(0)} ms`),
        stat("pool · requested depth", `${c.source} · ${c.requested_depth}${c.rrf_k ? ` · k ${c.rrf_k}` : ""}`),
        stat("pool size · in both", `${c.pool_size} · ${c.both_strategies}`, c.pool_size === 0),
        stat("candidates semantic / keyword", `${s.candidates} / ${k ? k.candidates : "—"}`, s.candidates < c.requested_depth),
        stat("pairs scored · truncated", `${rr.pairs_scored} · ${rr.truncated_pairs}`, rr.truncated_pairs > 0),
        stat("batch size · batches", `${rr.batch_size} · ${rr.batches}`),
        stat("query tokens / budget", `${rr.query_tokens} / ${rr.query_budget} (max ${rr.max_tokens} per pair)`),
        stat("returned", `${res.results.length} of top_k ${res.top_k}`),
        d,
        stat("reranker", `${res.reranker.name.split("/").pop()} · ${res.reranker.fingerprint.slice(0, 8)} · ${res.reranker.output}`),
        stat("compatible / incompatible docs", `${s.corpus.compatible_documents} / ${s.corpus.incompatible_documents}`, s.corpus.incompatible_documents > 0),
      );
      if (k && k.corpus) {
        into.append(
          stat("stored / indexed chunks", `${k.corpus.stored_chunks} / ${k.corpus.indexed_chunks}`, k.corpus.indexed_chunks !== k.corpus.stored_chunks),
          stat("keyword matching / stale dropped", `${k.corpus.matching_hits} / ${k.stale_hits_dropped}`, k.stale_hits_dropped > 0),
        );
      }
    } else {
      // Four different numbers, kept apart on purpose: what PostgreSQL holds,
      // what the index holds, what matched the query, and what was stale.
      const c = res.corpus;
      into.append(
        stat("request latency (browser)", `${run.latencyMs.toFixed(0)} ms`),
        stat("documents", c.documents),
        stat("stored chunks (PostgreSQL)", c.stored_chunks),
        stat("indexed chunks (filter)", c.indexed_chunks, c.indexed_chunks !== c.stored_chunks),
        stat("index total chunks", c.index_total_chunks, c.index_total_chunks !== c.stored_chunks),
        stat("matching hits", c.matching_hits, c.matching_hits === 0),
        stat("retrieved / stale dropped", `${res.results.length} / ${c.stale_hits_dropped}`, c.stale_hits_dropped > 0),
        stat("top_k", res.top_k),
        stat("index · analyzer", `${res.index.name} · ${res.index.analyzer}`),
        stat("fields", res.index.fields.join(", ")),
      );
    }
    if (res.document_ids) into.append(stat("document filter", `${res.document_ids.length} id(s)`));
  }

  function findExpected(run, r) {
    if (!run.response) return null;
    return run.response.results.find((h) => (h.document.filename || "").replace(/\.pdf$/i, "") === r.document &&
      (h.heuristic_headings.some((x) => x.text === r.section) || h.text.includes(r.section))) || null;
  }

  function renderComparison(runs) {
    const box = $("#expected-vs-actual");
    if (!state.preset || !state.preset.relevant.length) { box.classList.add("hidden"); return; }
    box.classList.remove("hidden");
    const thead = $("#compare-head"); thead.innerHTML = "";
    const head = el("tr");
    head.append(el("th", "", "Expected section"), el("th", "", "Document"));
    for (const run of runs) { head.append(el("th", "", `${run.key}: rank`), el("th", "", `${run.key}: score`)); }
    thead.append(head);
    const tbody = $("#compare-body"); tbody.innerHTML = "";
    for (const r of state.preset.relevant) {
      const tr = el("tr");
      tr.append(el("td", "", r.section), el("td", "mono", r.document));
      for (const run of runs) {
        const hit = findExpected(run, r);
        if (run.error) { tr.append(el("td", "missing", "error"), el("td", "mono", "—")); continue; }
        tr.append(el("td", hit ? "found" : "missing", hit ? `#${hit.rank}` : `not in top ${run.response.top_k}`),
          el("td", "mono", hit ? hit.score.toFixed(3) : "—"));
      }
      tbody.append(tr);
    }
  }

  function renderRun(run) {
    const col = el("div", "run");
    col.append(el("div", "run-head", run.strategy));
    if (run.error) { col.append(el("div", "panel error", run.error)); return col; }
    if (!run.response.results.length) {
      const c = run.response.corpus;
      let why = "no results";
      if (run.scoreKind === "cosine" && c.candidate_chunks === 0) {
        why = c.compatible_documents === 0 && c.incompatible_documents > 0 ? "no results: the stored documents were embedded by another model (incompatible vector space)"
          : c.compatible_documents === 0 ? "no results: the database has no documents (within the filter)"
          : "no results: no chunks matched the filter";
      } else if (run.scoreKind === "bm25") {
        why = c.indexed_chunks === 0 ? (c.stored_chunks === 0 ? "no results: no chunks stored (within the filter)" : "no results: the chunks are stored but not indexed (start the outbox worker: python -m app.outbox run)")
          : "no results: no indexed chunk shares a term with the query (after analysis: stemming, stop words)";
      } else if (run.scoreKind === "rrf") {
        why = "no results: neither strategy returned a candidate" + (run.response.degraded ? " (keyword strategy degraded)" : "");
      } else if (run.scoreKind === "logit") {
        why = "no results: the candidate pool was empty, so the cross-encoder was not run" + (run.response.degraded ? " (keyword strategy degraded)" : "");
      }
      col.append(el("div", "panel muted", why));
      return col;
    }
    const scores = run.response.results.map((h) => h.score);
    const range = { max: Math.max(...scores), min: Math.min(...scores) };
    for (const hit of run.response.results) col.append(renderCard(hit, run, range));
    return col;
  }

  function renderCard(hit, run, range) {
    const node = $("#card-template").content.firstElementChild.cloneNode(true);
    const cosine = run.scoreKind === "cosine";
    const accepted = cosine ? hit.score >= state.threshold : true;  // the threshold is a cosine threshold
    node.classList.toggle("rejected", !accepted);
    node.classList.toggle("bm25", run.scoreKind === "bm25");
    node.classList.toggle("rrf", run.scoreKind === "rrf");
    node.classList.toggle("logit", run.scoreKind === "logit");
    node.classList.toggle("expected-hit", isExpected(hit));
    node.querySelector(".rank").textContent = `#${hit.rank}`;
    // Cosine is in [-1, 1]: the bar maps [0, 1] onto the width and clamps
    // negatives to 0 (unit-length text embeddings score above 0 in practice).
    // BM25 and fused RRF scores are positive but not on a fixed scale, so
    // their bar is relative to the column's best score. Cross-encoder logits
    // can be negative: their bar spans the column's [min, max] range.
    let pct;
    if (cosine) pct = Math.max(0, Math.min(1, hit.score)) * 100;
    else if (run.scoreKind === "logit") pct = range.max > range.min ? ((hit.score - range.min) / (range.max - range.min)) * 90 + 10 : 100;
    else pct = range.max > 0 ? (hit.score / range.max) * 100 : 0;
    node.querySelector(".scorefill").style.width = `${pct}%`;
    node.querySelector(".scoremark").style.left = `${state.threshold * 100}%`;
    node.querySelector(".scoremark").style.display = cosine && state.threshold > 0 ? "" : "none";
    node.querySelector(".score").textContent = hit.score.toFixed(4);
    const acc = node.querySelector(".accept");
    if (cosine) {
      acc.textContent = accepted ? "accepted" : `rejected < ${state.threshold.toFixed(2)}`;
      acc.className = `accept ${accepted ? "ok" : "no"}`;
    } else if (run.scoreKind === "rrf") {
      acc.textContent = "RRF · no threshold";
      acc.className = "accept no";
    } else if (run.scoreKind === "logit") {
      acc.textContent = `logit · sigmoid ${hit.sigmoid_score.toFixed(3)} (not a probability)`;
      acc.className = "accept no";
    } else {
      acc.textContent = "BM25 · no threshold";
      acc.className = "accept no";
    }
    node.querySelector(".doc").textContent = hit.document.filename || "(no filename)";
    if (hit.contributions) {  // explainability: which strategy ranked this chunk where, and what each added
      const box = el("div", "contribs");
      for (const name of ["semantic", "keyword"]) {
        const c = hit.contributions[name];
        box.append(c ? el("span", "contrib", `${name} #${c.rank} · ${c.score.toFixed(name === "semantic" ? 3 : 2)} · +${c.rrf.toFixed(5)}`)
                     : el("span", "contrib absent", `${name}: not in candidates`));
      }
      node.querySelector(".card-head").after(box);
    }
    if (hit.candidate) {  // where the first stage(s) had this chunk before the cross-encoder moved it
      const c = hit.candidate;
      const box = el("div", "contribs");
      box.append(el("span", "contrib", `pool #${c.pool_rank}`));
      box.append(c.semantic_rank !== null ? el("span", "contrib", `semantic #${c.semantic_rank} · ${c.semantic_score.toFixed(3)}`) : el("span", "contrib absent", "semantic: not in candidates"));
      if (c.keyword_rank !== null || run.response.candidates.source === "hybrid") {
        box.append(c.keyword_rank !== null ? el("span", "contrib", `keyword #${c.keyword_rank} · ${c.keyword_score.toFixed(2)}`) : el("span", "contrib absent", "keyword: not in candidates"));
      }
      box.append(el("span", `contrib${hit.truncated ? " warn" : " absent"}`, `${hit.passage_tokens} passage tokens${hit.truncated ? " · truncated" : ""}`));
      node.querySelector(".card-head").after(box);
    }

    const headings = node.querySelector(".headings");
    if (hit.heuristic_headings.length) for (const h of hit.heuristic_headings) headings.append(el("span", "crumb", h.text));
    else headings.append(el("span", "muted", "no heading detected"));

    node.querySelector(".chunk-text").textContent = hit.text;
    const pages = hit.page_start === hit.page_end ? `page ${hit.page_start}` : `pages ${hit.page_start}–${hit.page_end}`;
    node.querySelector(".meta").textContent = `${pages} · ${hit.token_count} tokens · chunk ${hit.index} · ${hit.segments.length} segments`;
    node.querySelector(".chunk-id").textContent = hit.chunk_id;

    node.querySelector(".copy").addEventListener("click", async (ev) => {
      try { await navigator.clipboard.writeText(hit.text); ev.target.textContent = "copied"; setTimeout(() => (ev.target.textContent = "copy text"), 1200); }
      catch { ev.target.textContent = "copy failed"; }
    });
    const details = node.querySelector(".details");
    node.querySelector(".toggle").addEventListener("click", () => details.classList.toggle("hidden"));
    const raw = node.querySelector(".raw-json");
    raw.textContent = JSON.stringify(hit, null, 2);
    node.querySelector(".toggle-json").addEventListener("click", () => raw.classList.toggle("hidden"));

    const tbody = node.querySelector(".segments tbody");
    hit.segments.forEach((s, i) => {
      const tr = el("tr");
      tr.append(el("td", "", i + 1), el("td", "", s.kind), el("td", "", s.role || ""), el("td", "", s.page_number ?? ""),
        el("td", "", s.kind === "source" ? `${s.start}–${s.end}` : ""), el("td", "", `${s.chunk_start}–${s.chunk_end}`),
        el("td", "", s.kind === "separator" ? JSON.stringify(s.text) : ""));
      tbody.append(tr);
    });
    node.querySelector(".headings-json").textContent = JSON.stringify(hit.heuristic_headings, null, 2);
    return node;
  }

  init();
})();
