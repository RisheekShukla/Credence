/* Credence Workbench. Vanilla JS, no build step, no data of its own.
 *
 * Data flow (existing endpoints only, request and response bodies unchanged):
 *   load:      GET  /financial/status                   -> provider / OCR line
 *   slip:      POST /financial/salary-slip/extract      (multipart PDF) -> state.slip
 *   statement: POST /financial/bank-statement/extract   (multipart PDF) -> state.statement
 *   match:     POST /financial/salary-credit-match      {salary_slip, bank_statement, days_before, days_after}
 *   assess:    POST /agent/assess                       {question, salary_slip?, bank_statement?, days_before, days_after}
 *
 * The extraction responses are sent back to the server exactly as received. Everything shown
 * comes from those responses; API data is rendered through textContent only, never as HTML.
 *
 * Agent findings are shown in two panels that never mix: applicant findings (facts and conclusions,
 * T evidence from the financial tools) and policy requirements (P evidence from policy_lookup). A
 * requirement's quote was found in its passage by the server; whether the claim reads the quote
 * correctly is NOT checked, so the claim and the quote are shown next to each other for the reviewer.
 */
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined && text !== null) n.textContent = String(text); return n; };
  const clear = (node) => { node.innerHTML = ""; return node; };
  const add = (parent, ...children) => { for (const c of children) if (c) parent.appendChild(c); return parent; };

  const state = { slip: null, statement: null, match: null, agent: null, evidenceId: null, busy: false };

  // ───────────────────────── HTTP ─────────────────────────
  async function request(method, url, body) {
    const started = performance.now();
    const init = { method };
    if (body instanceof FormData) init.body = body;
    else if (body !== undefined) { init.body = JSON.stringify(body); init.headers = { "Content-Type": "application/json" }; }
    const r = await fetch(url, init);
    const data = await r.json().catch(() => null);
    const ms = Math.round(performance.now() - started);
    if (!r.ok) throw apiError(r.status, data);
    return { data, ms };
  }

  function apiError(status, data) {
    let detail;
    if (data && data.error) detail = `${data.error.code}: ${data.error.message}`;
    else if (data && Array.isArray(data.detail)) detail = data.detail.map((d) => `${(d.loc || []).join(".")}: ${d.msg}`).join("\n");
    else detail = data ? JSON.stringify(data, null, 2) : "no response body";
    return new Error(`HTTP ${status}\n${detail}`);
  }

  // ───────────────────────── small renderers ─────────────────────────
  const GOOD = new Set(["extracted", "pass", "matched", "completed", "complete", "ok", "accepted", "present", "same", "true", "salary_slip", "detected"]);
  const WARN = new Set(["extracted_with_issues", "provisional_match", "matched_with_discrepancy", "partial", "ambiguous", "incomplete",
    "not_checked", "inconclusive", "not_checkable", "turn_limit", "deadline", "no_progress", "partial_evidence", "inherited", "warning"]);
  const BAD = new Set(["fail", "failed", "not_found", "provider_error", "error", "rejected", "refused", "not_a_salary_slip", "other", "false", "absent", "different", "missing"]);

  function tone(value) {
    const v = String(value);
    if (GOOD.has(v)) return "good";
    if (WARN.has(v)) return "warn";
    if (BAD.has(v)) return "bad";
    return "";
  }
  const pill = (value, forced) => el("span", `pill ${forced || tone(value)}`, value === null || value === undefined ? "—" : value);
  const bool = (v, yes = "verified", no = "unverified") => (v === true ? pill(yes, "good") : v === false ? pill(no, "bad") : pill("—"));
  const fmt = (v) => (v === null || v === undefined || v === "" ? "—" : v);
  const ms = (v) => (typeof v === "number" ? `${Math.round(v)} ms` : "—");

  function summary(items) {
    const box = el("div", "summary");
    for (const [label, value] of items) {
      if (value === undefined) continue;
      const item = el("span", "item");
      if (value instanceof Node) { add(item, document.createTextNode(`${label} `), value); }
      else { item.textContent = `${label} `; add(item, el("b", null, fmt(value))); }
      box.appendChild(item);
    }
    return box;
  }

  function kv(pairs) {
    const dl = el("dl", "kv");
    for (const [k, v] of pairs) {
      if (v === undefined) continue;
      add(dl, el("dt", null, k));
      const dd = el("dd");
      if (v instanceof Node) dd.appendChild(v); else dd.textContent = fmt(v);
      dl.appendChild(dd);
    }
    return dl;
  }

  // headers: [label, "num"?]; rows: array of {cells: [string|Node], flag?: bool}
  function table(headers, rows, scroll) {
    const wrap = el("div", scroll ? "table-wrap scroll" : "table-wrap");
    const t = el("table");
    const tr = el("tr");
    for (const [h, cls] of headers) tr.appendChild(el("th", cls, h));
    add(t, add(el("thead"), tr));
    const tb = el("tbody");
    for (const row of rows) {
      const r = el("tr", row.flag ? "flag" : null);
      row.cells.forEach((c, i) => {
        const td = el("td", headers[i] && headers[i][1]);
        if (c instanceof Node) td.appendChild(c); else td.textContent = fmt(c);
        r.appendChild(td);
      });
      tb.appendChild(r);
    }
    add(t, tb);
    return add(wrap, t);
  }

  function list(items) {
    const ul = el("ul", "plain");
    for (const i of items) ul.appendChild(el("li", null, i));
    return ul;
  }

  function raw(data, label = "Raw response") {
    const d = el("details", "raw");
    add(d, el("summary", null, label), el("pre", "json", JSON.stringify(data, null, 2)));
    return d;
  }

  const errorBox = (e) => el("div", "error", e.message || String(e));
  const loading = (text) => el("p", "loading", text);
  const heading = (text) => el("h4", null, text);
  const note = (text) => (text ? el("p", "note", text) : null);

  function sourceCell(src) {
    if (!src) return "—";
    const span = el("span");
    add(span, el("span", "ref", src.ref), el("span", "source-text", src.text));
    return span;
  }

  // ───────────────────────── status ─────────────────────────
  async function loadStatus() {
    try {
      const { data } = await request("GET", "/financial/status");
      const llm = data.llm_configured ? `LLM ${data.llm_provider} · ${data.llm_model}` : "LLM not configured (slip extraction and the agent will answer 503)";
      const ocr = data.ocr.available ? `OCR ${data.ocr.language} @ ${data.ocr.dpi} dpi` : "OCR off (scanned pages answer 503)";
      $("#status-line").textContent = `${llm} · ${ocr}`;
    } catch (e) {
      $("#status-line").textContent = `Service status unavailable: ${e.message.split("\n")[0]}`;
    }
  }

  // ───────────────────────── extraction ─────────────────────────
  async function extract(kind) {
    const input = $(`#${kind}-file`);
    const out = clear($(`#${kind}-result`));
    if (!input.files.length) return;
    const url = kind === "slip" ? "/financial/salary-slip/extract" : "/financial/bank-statement/extract";
    const form = new FormData();
    form.append("file", input.files[0]);
    out.appendChild(loading(kind === "slip" ? "Extracting (one LLM call)…" : "Extracting…"));
    setBusy(true);
    try {
      const { data, ms: took } = await request("POST", url, form);
      state[kind === "slip" ? "slip" : "statement"] = data;
      markDownstreamStale();
      clear(out).appendChild(kind === "slip" ? renderSlip(data, took) : renderStatement(data, took));
    } catch (e) {
      state[kind === "slip" ? "slip" : "statement"] = null;
      clear(out).appendChild(errorBox(e));
    } finally {
      setBusy(false);
    }
  }

  const FIELD_LABELS = {
    employer_name: "Employer", employee_name: "Employee", employee_id: "Employee id", pay_period: "Pay period",
    currency: "Currency", gross_salary: "Gross salary", total_deductions: "Total deductions", net_salary: "Net salary",
  };

  function renderSlip(d, took) {
    const box = el("div");
    const gen = d.generation;
    add(box, summary([
      ["status", pill(d.status)],
      ["type", pill(d.document_type)],
      ["pages", `${d.document.pages} (${d.document.pages_native} native, ${d.document.pages_ocr} OCR)`],
      ["model", gen ? gen.model : "—"],
      ["tokens", gen && gen.usage ? `${fmt(gen.usage.prompt_tokens)} + ${fmt(gen.usage.output_tokens)}` : "—"],
      ["server", ms(d.timings_ms && d.timings_ms.total)],
      ["round trip", `${took} ms`],
    ]));
    if (d.document_type_reason) add(box, note(`Document type: ${d.document_type_reason}`));

    add(box, heading("Extracted fields"));
    const rows = Object.entries(d.fields || {}).map(([name, f]) => ({
      flag: f.verified === false || f.missing,
      cells: [FIELD_LABELS[name] || name, f.missing ? pill("missing", "warn") : fmt(f.value), fmt(f.normalized), sourceCell(f.source),
        f.missing ? "—" : bool(f.verified), fmt(f.issue)],
    }));
    add(box, table([["Field"], ["Printed"], ["Normalized"], ["Source line"], ["Check"], ["Issue"]], rows));

    for (const [title, items] of [["Earnings", d.earnings], ["Deductions", d.deductions]]) {
      add(box, heading(`${title} (${(items || []).length})`));
      if (!items || !items.length) { add(box, el("p", "empty", "None returned.")); continue; }
      add(box, table([["Label"], ["Amount", "num"], ["Normalized", "num"], ["Ref"], ["Check"]], items.map((i) => ({
        flag: !(i.label_verified && i.amount_verified),
        cells: [i.label, i.amount, i.normalized, el("span", "ref", i.source ? i.source.ref : "—"),
          bool(i.label_verified && i.amount_verified)],
      }))));
    }

    add(box, renderSlipReconciliation(d.reconciliation));
    if (d.missing_fields && d.missing_fields.length) add(box, heading("Missing fields"), list(d.missing_fields));
    if (d.issues && d.issues.length) add(box, heading("Issues"), list(d.issues.map((i) => (typeof i === "string" ? i : JSON.stringify(i)))));
    add(box, raw(d));
    return box;
  }

  function renderSlipReconciliation(rec) {
    const box = el("div");
    if (!rec) return box;
    add(box, heading("Slip reconciliation"));
    add(box, el("div", "outcome"), null);
    box.lastChild.append(document.createTextNode("Reconciled "), pill(rec.reconciled ? "pass" : "fail", rec.reconciled ? "good" : "bad"));
    add(box, table([["Check"], ["Result"], ["Computed", "num"], ["Reported", "num"], ["Difference", "num"], ["Reason"]],
      (rec.checks || []).map((c) => ({ flag: c.result !== "pass", cells: [c.name, pill(c.result), c.computed, c.reported, c.difference, c.reason] }))));
    add(box, note(rec.note));
    return box;
  }

  function renderStatement(d, took) {
    const box = el("div");
    add(box, summary([
      ["status", pill(d.status)],
      ["period", d.period ? `${fmt(d.period.start)} → ${fmt(d.period.end)}` : "—"],
      ["currency", d.currency],
      ["pages", `${d.document.pages} (${d.document.pages_native} native, ${d.document.pages_ocr} OCR)`],
      ["layout", d.layout],
      ["dates", d.date_format],
      ["server", ms(d.timings_ms && d.timings_ms.total)],
      ["round trip", `${took} ms`],
    ]));
    if (d.unfinished && d.unfinished.length) add(box, el("div", "stale", `Unfinished: ${d.unfinished.map((u) => `${u.stage} (${u.detail})`).join("; ")}`));

    add(box, heading("Header fields"));
    add(box, kv(Object.entries(d.fields || {}).map(([k, f]) => {
      const v = el("span");
      add(v, document.createTextNode(`${fmt(f && f.value)} `), f && f.ref ? el("span", "ref", f.ref) : null);
      return [k.replace(/_/g, " "), v];
    })));

    const cov = d.coverage || {};
    add(box, heading("Extraction coverage"));
    add(box, summary([
      ["completeness", pill(cov.completeness)],
      ["pages read", cov.pages_read],
      ["transactions ok", cov.transactions_ok],
      ["ambiguous", cov.transactions_ambiguous],
      ["unparsed rows", (cov.unparsed_rows || []).length],
      ["suspected skipped", cov.suspected_skipped_rows],
    ]));
    if (cov.reasons && cov.reasons.length) add(box, list(cov.reasons));
    add(box, note(cov.note));

    add(box, renderStatementReconciliation(d.reconciliation));

    const agg = d.aggregates;
    if (agg && agg.by_month) {
      add(box, heading("By month"));
      add(box, table([["Month"], ["Transactions", "num"], ["Credits", "num"], ["Debits", "num"], ["Total credits", "num"], ["Total debits", "num"], ["Net", "num"]],
        Object.entries(agg.by_month).map(([m, a]) => ({ cells: [m, a.transactions, a.credits, a.debits, a.total_credits, a.total_debits, a.net] }))));
      add(box, note(agg.note));
    }

    const txns = d.transactions || [];
    add(box, heading(`Transactions (${txns.length})`));
    add(box, table([["#", "num"], ["Date"], ["Description"], ["Debit", "num"], ["Credit", "num"], ["Balance", "num"], ["Status"], ["Ref"]],
      txns.map((t) => ({
        flag: t.status !== "ok",
        cells: [t.index, t.date || t.date_raw, t.description, t.debit, t.credit, t.balance,
          t.issue ? add(el("span"), pill(t.status), el("span", "source-text", t.issue)) : pill(t.status), el("span", "ref", (t.lines || []).join(", "))],
      })), true));
    add(box, raw(d));
    return box;
  }

  function renderStatementReconciliation(rec) {
    const box = el("div");
    if (!rec) return box;
    add(box, heading("Balance reconciliation"));
    const g = rec.global_check || {};
    add(box, summary([
      ["consistent", pill(rec.consistent ? "pass" : "fail", rec.consistent ? "good" : "bad")],
      ["global", pill(g.result)],
      ["opening", g.opening],
      ["+ credits", g.total_credits],
      ["− debits", g.total_debits],
      ["= computed", g.computed_closing],
      ["reported closing", g.reported_closing],
      ["difference", g.difference],
    ]));
    if (g.reason) add(box, note(g.reason));
    const steps = [];
    for (const [name, r] of [["running balance", rec.running], ["page transitions", rec.page_transitions]]) {
      if (!r) continue;
      add(box, el("p", "note", `${name}: ${r.checked} checked, ${r.passed} passed, ${(r.failed || []).length} failed, ${(r.not_checked || []).length} not checked`));
      for (const f of r.failed || []) steps.push({ flag: true, cells: [name, f.transaction ?? f.page ?? "—", el("span", "ref", f.ref || "—"), f.expected, f.reported, f.difference, pill(f.result)] });
      for (const n of r.not_checked || []) steps.push({ cells: [name, n.transaction ?? n.page ?? "—", el("span", "ref", n.ref || "—"), "—", "—", "—", add(el("span"), pill("not_checked"), el("span", "source-text", n.reason || ""))] });
    }
    if (steps.length) add(box, table([["Check"], ["Txn / page", "num"], ["Ref"], ["Expected", "num"], ["Reported", "num"], ["Difference", "num"], ["Result"]], steps));
    add(box, note(rec.note));
    return box;
  }

  // ───────────────────────── salary credit match ─────────────────────────
  function windowDays() {
    return { days_before: Number($("#days-before").value), days_after: Number($("#days-after").value) };
  }

  async function runMatch() {
    const out = clear($("#match-result"));
    out.appendChild(loading("Matching…"));
    setBusy(true);
    try {
      const { data, ms: took } = await request("POST", "/financial/salary-credit-match",
        { salary_slip: state.slip, bank_statement: state.statement, ...windowDays() });
      state.match = data;
      clear(out).appendChild(renderMatch(data, took));
    } catch (e) {
      state.match = null;
      clear(out).appendChild(errorBox(e));
    } finally {
      setBusy(false);
    }
  }

  function renderMatch(m, took) {
    const box = el("div");
    const head = el("div", "outcome");
    add(head, pill(m.outcome));
    for (const r of m.reasons || []) head.appendChild(pill(r, "info"));
    if (took !== undefined) head.appendChild(el("span", "muted", `${took} ms`));
    add(box, head);

    const w = m.window || {}, wc = m.window_coverage || {};
    add(box, heading("Matching window"));
    add(box, kv([
      ["window", `${fmt(w.start)} → ${fmt(w.end)} (anchor ${fmt(w.anchor)}, −${w.days_before} / +${w.days_after} days)`],
      ["statement", `${fmt(wc.statement_start)} → ${fmt(wc.statement_end)} (${fmt(wc.period_source)})`],
      ["window coverage", pill(wc.status)],
    ]));
    if (wc.reasons && wc.reasons.length) add(box, list(wc.reasons));

    const s = m.salary_slip || {};
    add(box, heading("Slip figures used"));
    add(box, kv([["employer", s.employer_name], ["pay period", s.pay_period], ["net salary", s.net_salary], ["gross salary", s.gross_salary], ["currency", s.currency]]));

    add(box, heading("Matched credit"));
    if (m.match) {
      const x = m.match;
      add(box, kv([
        ["transaction", `#${x.transaction} · ${fmt(x.date)}`],
        ["description", x.description],
        ["credit", `${x.credit} (${x.amount_kind})`],
        ["employer named", pill(x.employer_evidence)],
        ["salary keyword", pill(String(x.salary_keyword))],
        ["period label", x.period_label],
        ["balance continuity", add(el("span"), pill(x.balance_continuity), el("span", "source-text", x.balance_continuity_detail || ""))],
        ["lines", el("span", "ref", (x.lines || []).join(", "))],
        ["discrepancies", x.discrepancies && x.discrepancies.length ? add(el("span", "chips"), ...x.discrepancies.map((dd) => pill(dd, "warn"))) : "none"],
      ]));
    } else {
      add(box, el("p", "empty", "No credit selected."));
    }
    add(box, el("p", "note", `${(m.candidates || []).length} candidate(s); ${(m.amount_only_credits || []).length} credit(s) with the amount but no employer or salary evidence (never matched).`));

    add(box, heading("Submission checks"));
    add(box, table([["Check"], ["Result"], ["Detail"]], (m.submission_checks || []).map((c) => ({ flag: c.result !== "pass", cells: [c.name, pill(c.result), c.detail] }))));

    const id = m.identity || {};
    add(box, heading("Identity"));
    add(box, kv([["verified", bool(id.verified, "verified", "not verified")], ["name comparison", pill(id.name_comparison)],
      ["employee (slip)", id.employee_name], ["account holder", id.account_holder]]));
    add(box, note(id.note));

    if (m.reviewer_flags && m.reviewer_flags.length) add(box, heading("Reviewer flags"), list(m.reviewer_flags));
    add(box, note(m.provenance && m.provenance.note), note(m.note));
    add(box, raw(m));
    return box;
  }

  // ───────────────────────── agent assessment ─────────────────────────
  async function runAgent() {
    const out = clear($("#agent-result"));
    out.appendChild(loading("Assessing (up to 6 LLM calls)…"));
    setBusy(true);
    const body = { question: $("#question").value, ...windowDays() };
    if (state.slip) body.salary_slip = state.slip;
    if (state.statement) body.bank_statement = state.statement;
    try {
      const { data, ms: took } = await request("POST", "/agent/assess", body);
      state.agent = data;
      state.evidenceId = data.evidence && data.evidence.length ? data.evidence[0].id : null;
      clear(out).appendChild(renderAgent(data, took));
      renderEvidence();
      renderTrace();
    } catch (e) {
      state.agent = null;
      clear(out).appendChild(errorBox(e));
      renderEvidence();
      renderTrace();
    } finally {
      setBusy(false);
    }
  }

  function evidenceChips(ids) {
    const chips = el("span", "chips");
    for (const id of ids || []) {
      const b = el("button", "chip", id);
      b.type = "button";
      b.title = "Inspect this evidence";
      b.addEventListener("click", () => { state.evidenceId = id; renderEvidence(); $("#evidence").scrollIntoView({ behavior: "smooth" }); });
      chips.appendChild(b);
    }
    return chips;
  }

  function renderAgent(a, took) {
    const box = el("div");
    const l = a.limits || {}, u = a.usage || {}, v = a.verification || {};
    add(box, summary([
      ["status", pill(a.status)],
      ["stopped", pill(a.stopped_reason)],
      ["error", a.error_code ? pill(a.error_code, "bad") : undefined],
      ["turns", `${l.turns_used} / ${l.max_turns}`],
      ["tool calls", `${l.tool_calls_used} / ${l.max_tool_calls}${l.tool_calls_refused ? ` (${l.tool_calls_refused} refused)` : ""}`],
      ["policy lookups", v.policy_available ? `${fmt(l.policy_lookups_used)} / ${fmt(l.max_policy_lookups)}` : pill("not available", "warn")],
      ["tokens", `${fmt(u.prompt_tokens)} + ${fmt(u.output_tokens)}`],
      ["model", a.model],
      ["server", ms(a.elapsed_ms)],
      ["round trip", `${took} ms`],
    ]));

    const findings = a.findings || [];
    const applicant = findings.filter((f) => f.kind !== "requirement");
    const policy = findings.filter((f) => f.kind === "requirement");
    add(box, heading(`Findings kept (${findings.length} of ${fmt(v.findings_submitted)} submitted)`));
    const split = el("div", "split");
    const left = el("div", "panel");
    add(left, el("h5", null, `Applicant findings (${applicant.length})`), el("p", "panel-hint", "What the submitted documents show. Cites financial tool results (T)."));
    const kept = el("div", "findings");
    for (const f of applicant) kept.appendChild(applicantCard(f));
    if (!kept.childNodes.length) kept.appendChild(el("p", "empty", "No applicant findings kept."));
    add(left, kept);
    const right = el("div", "panel policy");
    add(right, el("h5", null, `Policy requirements (${policy.length})`),
      el("p", "panel-hint", "What the lending policy says. Cites policy passages (P). Not compared with the applicant: that is the reviewer's judgement."));
    const reqs = el("div", "findings");
    for (const f of policy) reqs.appendChild(requirementCard(f));
    if (!reqs.childNodes.length) reqs.appendChild(el("p", "empty", v.policy_available ? "No policy requirements kept." : "Policy lookup is not available on this server (no database)."));
    add(right, reqs);
    add(box, add(split, left, right));

    if (a.dropped_findings && a.dropped_findings.length) {
      add(box, heading(`Dropped by the server's checks (${a.dropped_findings.length})`));
      const dropped = el("div", "findings");
      for (const f of a.dropped_findings) {
        const card = el("div", "finding dropped");
        add(card, add(el("div", "meta"), pill(f.reason, "bad")), el("p", "claim", f.claim), evidenceChips(f.evidence));
        dropped.appendChild(card);
      }
      add(box, dropped);
    }

    if (a.open_questions && a.open_questions.length) add(box, heading("Open questions for the reviewer"), list(a.open_questions));
    if (v.submit_rejections && v.submit_rejections.length) add(box, heading("Rejected submissions"), list(v.submit_rejections));
    if (a.salary_credit_match) {
      const m = el("details", "raw");
      add(m, el("summary", null, `Deterministic salary credit match used by the agent: ${a.salary_credit_match.outcome}`), renderMatch(a.salary_credit_match));
      add(box, m);
    }
    add(box, note(a.provenance && a.provenance.note), note(a.note));
    add(box, raw(a));
    return box;
  }

  function applicantCard(f) {
    const card = el("div", "finding");
    const meta = el("div", "meta");
    add(meta, el("span", "ref", f.id), pill(f.kind, "info"), pill(f.topic), f.salary_outcome ? pill(f.salary_outcome) : null);
    add(card, meta, el("p", "claim", f.claim));
    if (f.values && f.values.length) {
      const vals = list(f.values.map((x) => `${x.evidence} · ${x.field} = ${typeof x.value === "string" ? x.value : JSON.stringify(x.value)}`));
      vals.className = "values";
      add(card, vals);
    }
    return add(card, evidenceChips(f.evidence));
  }

  function sourceLabel(src) {
    if (!src) return "—";
    const pages = src.pages ? (src.pages.start === src.pages.end ? `p. ${src.pages.start}` : `pp. ${src.pages.start}–${src.pages.end}`) : null;
    return [src.document && src.document.filename, src.section, pages].filter(Boolean).join(" · ");
  }

  function requirementCard(f) {
    const card = el("div", "finding requirement");
    const meta = el("div", "meta");
    add(meta, el("span", "ref", f.id), pill("requirement", "info"),
      pill(f.quote_check === "found_in_source" ? "quote found in source" : fmt(f.quote_check), f.quote_check === "found_in_source" ? "good" : "bad"),
      pill(f.interpretation === "not_verified" ? "interpretation not verified" : fmt(f.interpretation), "warn"));
    const compare = el("div", "compare");
    add(compare, el("span", "label", "Claim (model)"), el("p", "claim", f.claim),
      el("span", "label", "Quote (policy text)"), el("blockquote", "quote", f.quote));
    add(card, meta, compare);
    const src = el("p", "source-line");
    add(src, document.createTextNode("Source "), evidenceChips(f.evidence), el("span", "source-text", sourceLabel(f.source)));
    add(card, src, el("p", "panel-hint", "The server found the quote in the passage. It did not check that the claim reads it correctly or that it applies here: compare the two."));
    return card;
  }

  // Highlight each quote inside the passage text with <mark> elements built from text nodes (never HTML).
  // Matching is case- and whitespace-insensitive, like the server's check.
  function highlighted(text, quotes) {
    const p = el("p", "passage");
    const ranges = [];
    for (const q of quotes) {
      const words = String(q).trim().split(/\s+/).filter(Boolean).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
      if (!words.length) continue;
      const m = new RegExp(words.join("\\s+"), "i").exec(text);
      if (m) ranges.push([m.index, m.index + m[0].length]);
    }
    ranges.sort((x, y) => x[0] - y[0]);
    let at = 0;
    for (const [start, end] of ranges) {
      if (start < at) continue;
      p.appendChild(document.createTextNode(text.slice(at, start)));
      p.appendChild(el("mark", "quote-hl", text.slice(start, end)));
      at = end;
    }
    p.appendChild(document.createTextNode(text.slice(at)));
    return p;
  }

  function evidenceButton(e) {
    const b = el("button", e.id === state.evidenceId ? "active" : null);
    b.type = "button";
    const r = e.result || {};
    const label = e.tool === "policy_lookup" ? `${fmt(r.section)} · score ${fmt(r.score)}` : (Object.keys(e.args || {}).length ? JSON.stringify(e.args) : "no arguments");
    add(b, el("span", "id", e.id), document.createTextNode(e.tool), el("span", "source-text", label));
    b.addEventListener("click", () => { state.evidenceId = e.id; renderEvidence(); });
    return b;
  }

  function renderEvidence() {
    const view = clear($("#evidence-view"));
    const ev = state.agent ? state.agent.evidence || [] : [];
    if (!ev.length) { view.appendChild(el("p", "empty", state.agent ? "The assessment produced no evidence." : "Run an assessment to see its evidence.")); return; }
    const listBox = el("div", "evidence-list");
    const groups = [["Applicant evidence (T)", ev.filter((e) => e.tool !== "policy_lookup")], ["Policy evidence (P)", ev.filter((e) => e.tool === "policy_lookup")]];
    for (const [label, items] of groups) {
      if (!items.length) continue;
      listBox.appendChild(el("div", "group-label", label));
      for (const e of items) listBox.appendChild(evidenceButton(e));
    }
    const sel = ev.find((e) => e.id === state.evidenceId) || ev[0];
    const citingFindings = (state.agent.findings || []).filter((f) => (f.evidence || []).includes(sel.id));
    const citing = citingFindings.map((f) => f.id);
    const detail = el("div", "evidence-detail");
    if (sel.tool === "policy_lookup") {
      const r = sel.result || {};
      const pages = r.pages ? (r.pages.start === r.pages.end ? String(r.pages.start) : `${r.pages.start}–${r.pages.end}`) : null;
      add(detail, kv([["evidence", sel.id], ["document", r.document && r.document.filename], ["section", r.section], ["pages", pages],
        ["score", `${fmt(r.score)} (cosine similarity, uncalibrated)`], ["query", sel.args && sel.args.query], ["chunk", `#${fmt(r.chunk_index)} · ${fmt(r.chunk_id)}`],
        ["cited by", citing.length ? citing.join(", ") : "no kept finding"]]));
      const quotes = citingFindings.filter((f) => f.kind === "requirement" && f.source && f.source.evidence === sel.id).map((f) => f.quote);
      add(detail, heading(quotes.length ? "Passage (quoted words highlighted)" : "Passage (as given to the model)"), highlighted(r.text || "", quotes));
      if (r.text_truncated) add(detail, note("The passage was cut for the model; quotes are checked against the text shown here."));
      add(detail, raw(sel.result, "Raw tool result"));
    } else {
      add(detail, kv([["evidence", sel.id], ["tool", sel.tool], ["arguments", JSON.stringify(sel.args || {})], ["cited by", citing.length ? citing.join(", ") : "no kept finding"]]));
      add(detail, heading("Tool result (as given to the model)"), el("pre", "json", JSON.stringify(sel.result, null, 2)));
    }
    add(view, listBox, detail);
  }

  function traceDetail(step) {
    const d = step.detail || {};
    if (step.kind === "model") {
      if (d.error) return add(el("span"), pill(d.error, "bad"));
      const parts = [];
      if (d.calls && d.calls.length) parts.push(`calls ${d.calls.join(", ")}`);
      if (d.text) parts.push(`text: ${d.text}`);
      parts.push(`finish ${fmt(d.finish_reason)}`);
      if (d.usage) parts.push(`${fmt(d.usage.prompt_tokens)} + ${fmt(d.usage.output_tokens)} tokens`);
      parts.push(ms(d.latency_ms));
      if (d.queue_ms) parts.push(`queued ${ms(d.queue_ms)}`);
      return parts.join(" · ");
    }
    if (step.kind === "tool") {
      const span = el("span");
      add(span, document.createTextNode(`${fmt(d.tool)} `), pill(d.status));
      if (d.evidence_id) add(span, document.createTextNode(" → "), evidenceChips([d.evidence_id]));
      if (d.evidence_ids && d.evidence_ids.length) add(span, document.createTextNode(" → "), evidenceChips(d.evidence_ids));
      const extra = [];
      if (d.passages && d.passages.length) extra.push(d.passages.map((p) => `${p.evidence_id} ${fmt(p.section)} (${fmt(p.score)})`).join(", "));
      if (d.corpus) extra.push(`${fmt(d.corpus.policy_documents_found)}/${fmt(d.corpus.policy_documents_expected)} policy documents`);
      if (d.error_code) extra.push(d.error_code);
      if (d.args && Object.keys(d.args).length) extra.push(`args ${JSON.stringify(d.args)}`);
      if (d.result_chars !== undefined && d.result_chars !== null) extra.push(`${d.result_chars} chars`);
      if (d.latency_ms !== undefined) extra.push(ms(d.latency_ms));
      if (extra.length) add(span, el("span", "source-text", extra.join(" · ")));
      return span;
    }
    if (step.kind === "submit") {
      const span = el("span");
      add(span, pill(d.status));
      if (d.status === "accepted") add(span, document.createTextNode(` ${d.findings_kept} kept · ${d.findings_dropped} dropped`));
      if (d.problem) add(span, el("span", "source-text", d.problem));
      return span;
    }
    return JSON.stringify(d);
  }

  function renderTrace() {
    const view = clear($("#trace-view"));
    const trace = state.agent ? state.agent.trace || [] : [];
    if (!trace.length) { view.appendChild(el("p", "empty", state.agent ? "The assessment has no trace." : "Run an assessment to see its trace.")); return; }
    const t = table([["Turn"], ["Step"], ["Details"]], trace.map((s) => ({
      flag: (s.detail && (s.detail.error || s.detail.status === "rejected" || s.detail.status === "refused")) || false,
      cells: [s.turn, pill(s.kind, s.kind === "model" ? "info" : s.kind === "notice" ? "warn" : ""), traceDetail(s)],
    })));
    t.querySelector("table").classList.add("trace");
    t.querySelectorAll("tbody tr").forEach((r) => { r.children[0].className = "turn"; r.children[1].className = "kind"; });
    view.appendChild(t);
  }

  // ───────────────────────── wiring ─────────────────────────
  function markDownstreamStale() {
    for (const [key, sel] of [["match", "#match-result"], ["agent", "#agent-result"]]) {
      if (!state[key]) continue;
      const out = $(sel);
      if (!out.querySelector(".stale")) out.prepend(el("div", "stale", "The documents changed since this result. Run it again to use them."));
    }
  }

  function setBusy(busy) {
    state.busy = busy;
    $("#slip-extract").disabled = busy || !$("#slip-file").files.length;
    $("#statement-extract").disabled = busy || !$("#statement-file").files.length;
    $("#match-run").disabled = busy || !(state.slip && state.statement);
    $("#agent-run").disabled = busy || !(state.slip || state.statement) || !$("#question").value.trim();
  }

  function init() {
    $("#slip-file").addEventListener("change", () => setBusy(state.busy));
    $("#statement-file").addEventListener("change", () => setBusy(state.busy));
    $("#question").addEventListener("input", () => setBusy(state.busy));
    $("#slip-extract").addEventListener("click", () => extract("slip"));
    $("#statement-extract").addEventListener("click", () => extract("statement"));
    $("#match-run").addEventListener("click", runMatch);
    $("#agent-run").addEventListener("click", runAgent);
    setBusy(false);
    loadStatus();
  }

  init();
})();
