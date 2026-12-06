(() => {
  "use strict";

  const API_BASE = (window.EASYBEE_API_BASE || "http://127.0.0.1:8000").replace(/\/$/, "");
  const tabs = [...document.querySelectorAll(".tab")];
  const feedback = document.querySelector("#feedback");
  const results = document.querySelector("#results");
  const MAX_FILE_BYTES = 10 * 1024 * 1024;

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);
  }

  function safeLink(value) {
    try {
      const url = new URL(value);
      return ["http:", "https:"].includes(url.protocol) ? url.href : "";
    } catch {
      return "";
    }
  }

  function showFeedback(message, kind = "info") {
    feedback.textContent = message;
    feedback.className = `feedback ${kind}`;
    feedback.hidden = false;
  }

  function setBusy(form, busy) {
    const button = form.querySelector("button[type=submit]");
    button.disabled = busy;
    button.innerHTML = busy ? '<span class="spinner" aria-hidden="true"></span> Checking…' : form.id === "external-form" ? 'Search sources <span aria-hidden="true">→</span>' : 'Compare documents <span aria-hidden="true">→</span>';
    form.setAttribute("aria-busy", String(busy));
  }

  async function postForm(path, body) {
    let response;
    try {
      response = await fetch(`${API_BASE}${path}`, { method: "POST", body });
    } catch {
      throw new Error(`Could not reach EasyBee. Check that the API is running at ${API_BASE}.`);
    }
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || `The request failed (${response.status}).`);
    return payload;
  }

  function fileNames(form) {
    const files = [...form.querySelectorAll('input[type="file"]')].map(input => input.files[0]);
    for (const file of files) {
      if (!file) throw new Error("Choose all required documents first.");
      if (file.size > MAX_FILE_BYTES) throw new Error(`${file.name} is larger than the 10 MB limit.`);
      if (!/\.(txt|pdf|docx)$/i.test(file.name)) throw new Error("Upload a TXT, PDF or DOCX file.");
    }
    return files;
  }

  function renderComparison(payload) {
    const r = payload.result;
    const nameA = payload.documents?.document_a || "Document A";
    const nameB = payload.documents?.document_b || "Document B";
    const phraseMatches = (r.matching_phrases || []).slice(0, 25);
    results.innerHTML = `<div class="results-head"><div><p class="eyebrow">COMPARISON COMPLETE</p><h2>Similarity overview</h2><p class="intro-copy">${escapeHtml(nameA)} <span aria-hidden="true">↔</span> ${escapeHtml(nameB)}</p></div><div class="score-ring"><strong>${Number(r.similarity_percentage).toFixed(1)}<small>%</small></strong><span>overall similarity</span></div></div>
      <div class="metrics"><article><strong>${Number(r.word_similarity_percentage ?? 0).toFixed(1)}%</strong><span>Word similarity</span></article><article><strong>${Number(r.character_similarity_percentage ?? 0).toFixed(1)}%</strong><span>Character similarity</span></article><article><strong>${r.matching_passages_count || 0}</strong><span>Matching passages</span></article><article><strong>${r.unique_matching_phrases_count || 0}</strong><span>Distinct matching phrases</span></article></div>
      <h3>Matching passages</h3>${(r.matching_passages || []).length ? `<div class="match-list">${r.matching_passages.map(item => `<article class="match-card"><div class="match-meta"><span>${Number(item.similarity_percentage).toFixed(1)}% passage similarity</span><span>${item.sentence_matches} sentence${item.sentence_matches === 1 ? "" : "s"}</span></div><div class="passage-columns"><div><span class="passage-label">${escapeHtml(nameA)}</span><p>${escapeHtml(item.text_a)}</p></div><div><span class="passage-label">${escapeHtml(nameB)}</span><p>${escapeHtml(item.text_b)}</p></div></div></article>`).join("")}</div>` : '<p class="empty-state">No passages exceeded the matching threshold.</p>'}${phraseMatches.length ? `<details class="references phrase-details"><summary>Review matching phrases (${r.unique_matching_phrases_count || phraseMatches.length})</summary><div class="phrase-list">${phraseMatches.map(item => `<article><strong>${escapeHtml(item.phrase)}</strong><span>${item.word_count} words</span></article>`).join("")}</div></details>` : ""}<p class="result-notice">${escapeHtml(r.notice || "Similarity is not proof of plagiarism. Review matches in context.")}</p>`;
    results.hidden = false;
  }

  function renderExternal(payload) {
    const r = payload.result;
    const cards = (r.source_comparisons || []).map(item => {
      const c = item.comparison || {};
      const url = safeLink(item.url);
      const matchedQueries = (item.matched_queries || []).slice(0, 2).join(" · ");
      return `<article class="source-card"><div class="source-top"><div><span class="source-provider">${escapeHtml(item.providers?.join(", ") || item.provider || "Source")}</span><h3>${escapeHtml(item.title || "Untitled source")}</h3></div><strong class="source-score">${Number(c.similarity_percentage || 0).toFixed(1)}%</strong></div><p class="source-detail">${Number(item.relevance_score || 0) ? `Search relevance ${Math.round(item.relevance_score * 100)}% · ` : ""}${escapeHtml(item.content_type || "Source text")}${item.published_date ? ` · ${escapeHtml(item.published_date)}` : ""}</p>${url ? `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">View source ↗</a>` : ""}${matchedQueries ? `<p class="query-detail">Found from: ${escapeHtml(matchedQueries)}</p>` : ""}${(c.matching_passages || []).slice(0, 2).map(m => `<blockquote>${escapeHtml(m.text_b)}</blockquote>`).join("")}</article>`;
    }).join("");
    const references = (r.reference_results || []).map(item => { const url = safeLink(item.url); return `<p>${escapeHtml(item.title || "Untitled")}${url ? ` — <a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">open source</a>` : ""}</p>`; }).join("");
    results.innerHTML = `<div class="results-head"><div><p class="eyebrow">SOURCE SEARCH COMPLETE</p><h2>Review discovered sources</h2><p class="intro-copy">${r.source_count || 0} sources found · ${r.compared_source_count || 0} compared · ${r.reference_only_count || 0} metadata-only</p></div></div>${cards ? `<div class="source-list">${cards}</div>` : '<p class="empty-state">No comparable source text was found. Try a document with more searchable text.</p>'}${references ? `<details class="references"><summary>${r.reference_results.length} metadata-only references</summary>${references}</details>` : ""}${(r.provider_errors || []).length ? `<p class="result-notice">Some providers could not respond: ${escapeHtml(r.provider_errors.map(e => e.provider).join(", "))}. Other available results are shown above.</p>` : ""}<p class="result-notice">Source coverage is limited to the providers searched. A match needs human review and is not a plagiarism verdict.</p>`;
    results.hidden = false;
  }

  tabs.forEach(tab => tab.addEventListener("click", () => {
    tabs.forEach(item => { const active = item === tab; item.classList.toggle("active", active); item.setAttribute("aria-selected", String(active)); });
    document.querySelectorAll(".panel").forEach(panel => { const active = panel.id === `panel-${tab.dataset.panel}`; panel.hidden = !active; panel.classList.toggle("hidden", !active); });
    feedback.hidden = true;
    results.hidden = true;
  }));

  document.querySelectorAll('input[type="file"]').forEach(input => input.addEventListener("change", () => {
    const label = document.querySelector(`[data-file-label="${input.id}"]`);
    label.textContent = input.files[0]?.name || "Browse or drop a file";
    label.classList.toggle("selected", Boolean(input.files[0]));
  }));

  document.querySelector("#similarity-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    results.hidden = true;
    try {
      const [a, b] = fileNames(form);
      const body = new FormData(); body.append("document_a", a); body.append("document_b", b);
      setBusy(form, true); showFeedback("Comparing documents…");
      const payload = await postForm("/api/similarity", body);
      renderComparison(payload); showFeedback("Your comparison is ready.", "success");
    } catch (error) { showFeedback(error.message, "error"); }
    finally { setBusy(form, false); }
  });

  document.querySelector("#external-form").addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.currentTarget;
    results.hidden = true;
    try {
      const [file] = fileNames(form);
      if (!document.querySelector("#external-consent").checked) throw new Error("Consent is required before searching external sources.");
      const body = new FormData(); body.append("document", file); body.append("external_search_consent", "true");
      setBusy(form, true); showFeedback("Searching providers and comparing available source text. This may take a little while.");
      const payload = await postForm("/api/plagiarism-check", body);
      renderExternal(payload); showFeedback("Your source search is ready.", "success");
    } catch (error) { showFeedback(error.message, "error"); }
    finally { setBusy(form, false); }
  });
})();
