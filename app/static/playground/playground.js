/* Credence Retrieval Playground. Vanilla JS, no build step.
 *
 * Data flow
 *   load:   GET /embeddings/model, GET /documents, GET /playground/eval-queries
 *   search: POST /retrieval/search  -> one "run" {strategy, latencyMs, response}
 *   threshold slider: re-renders acceptance from the stored runs, no request.
 *
 * `state.runs` is a list so that later strategies (hybrid, RRF, reranking)
 * can be shown side by side as extra columns with their own latency and scores.
 */
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };

  const state = {
    model: null,
    documents: [],          // from GET /documents (stored documents, with model fingerprint)
    presets: [],            // labelled queries
    preset: null,           // selected labelled query, or null
    runs: [],               // [{strategy, latencyMs, response}]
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
  async function search() {
    const query = $("#query").value;
    const topK = parseInt($("#topk").value, 10);
    const ids = selectedDocumentIds();
    const body = { query, top_k: topK };
    if (ids.length) body.document_ids = ids;   // never send []: the API rejects it on purpose

    setBusy(true);
    hideError();
    try {
      const t0 = performance.now();
      const r = await fetch("/retrieval/search", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      const latencyMs = performance.now() - t0;
      const payload = await r.json().catch(() => ({}));
      if (!r.ok) throw apiError(r, payload);
      state.runs = [{ strategy: "exact cosine (pgvector <=>)", latencyMs, response: payload }];
      renderAll();
    } catch (e) {
      showError(e);
    } finally {
      setBusy(false);
    }
  }

  function setBusy(busy) {
    $("#search").disabled = busy;
    $("#status").textContent = busy ? "embedding query and searching…" : "";
  }
  function showError(e) { const box = $("#error"); box.textContent = e.message || String(e); box.classList.remove("hidden"); }
  function hideError() { $("#error").classList.add("hidden"); }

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
    renderComparison(state.runs[0]);
  }

  function stat(k, v, warn) { const s = el("div", `stat${warn ? " warn" : ""}`); s.append(el("div", "v", v), el("div", "k", k)); return s; }

  function renderDiagnostics(run, into) {
    const res = run.response;
    const accepted = res.results.filter((h) => h.score >= state.threshold).length;
    into.append(el("div", "run-title", run.strategy));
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
    if (res.document_ids) into.append(stat("document filter", `${res.document_ids.length} id(s)`));
  }

  function renderComparison(run) {
    const box = $("#expected-vs-actual");
    if (!state.preset || !state.preset.relevant.length) { box.classList.add("hidden"); return; }
    box.classList.remove("hidden");
    const tbody = $("#compare-body"); tbody.innerHTML = "";
    for (const r of state.preset.relevant) {
      const hit = run.response.results.find((h) => (h.document.filename || "").replace(/\.pdf$/i, "") === r.document &&
        (h.heuristic_headings.some((x) => x.text === r.section) || h.text.includes(r.section)));
      const tr = el("tr");
      tr.append(el("td", "", r.section), el("td", "mono", r.document),
        el("td", hit ? "found" : "missing", hit ? `#${hit.rank}` : `not in top ${run.response.top_k}`),
        el("td", "mono", hit ? hit.score.toFixed(3) : "—"));
      tbody.append(tr);
    }
  }

  function renderRun(run) {
    const col = el("div", "run");
    if (!run.response.results.length) {
      const c = run.response.corpus;
      const why = c.candidate_chunks === 0
        ? (c.compatible_documents === 0 && c.incompatible_documents > 0 ? "no results: the stored documents were embedded by another model (incompatible vector space)"
          : c.compatible_documents === 0 ? "no results: the database has no documents (within the filter)"
          : "no results: no chunks matched the filter")
        : "no results";
      col.append(el("div", "panel muted", why));
      return col;
    }
    for (const hit of run.response.results) col.append(renderCard(hit));
    return col;
  }

  function renderCard(hit) {
    const node = $("#card-template").content.firstElementChild.cloneNode(true);
    const accepted = hit.score >= state.threshold;
    node.classList.toggle("rejected", !accepted);
    node.classList.toggle("expected-hit", isExpected(hit));
    node.querySelector(".rank").textContent = `#${hit.rank}`;
    const pct = Math.max(0, Math.min(1, hit.score)) * 100;  // bar maps [0,1] cosine onto width; negatives clamp to 0
    node.querySelector(".scorefill").style.width = `${pct}%`;
    node.querySelector(".scoremark").style.left = `${state.threshold * 100}%`;
    node.querySelector(".scoremark").style.display = state.threshold > 0 ? "" : "none";
    node.querySelector(".score").textContent = hit.score.toFixed(4);
    const acc = node.querySelector(".accept");
    acc.textContent = accepted ? "accepted" : `rejected < ${state.threshold.toFixed(2)}`;
    acc.className = `accept ${accepted ? "ok" : "no"}`;
    node.querySelector(".doc").textContent = hit.document.filename || "(no filename)";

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
