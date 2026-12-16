/* Knowledge Assistant - frontend (no build step, no external deps) */
"use strict";

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

const ICONS = {
  trash: '<svg viewBox="0 0 24 24" class="icon"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg>',
  retry: '<svg viewBox="0 0 24 24" class="icon"><path d="M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7"/></svg>',
  copy: '<svg viewBox="0 0 24 24" class="icon"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h8"/></svg>',
  bot: '<svg viewBox="0 0 32 32"><path d="M9 10h9a5 5 0 0 1 5 5v7H14a5 5 0 0 1-5-5z"/></svg>',
};

const SUGGESTIONS = [
  ["Overview", "What is this document about?"],
  ["Summary", "Summarize the key points."],
  ["Revision notes", "Make revision notes with the important terms to remember."],
  ["Interview prep", "Give me likely interview questions on this, with answers."],
];

const state = {
  docs: [],
  maxDocs: 40,
  model: localStorage.getItem("ka.model") || "",
  sessionId: localStorage.getItem("ka.session") || null,
  controller: null,
  health: null,
};

/* ------------------------------------------------------------------ utils */

async function api(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, { cache: "no-store", ...opts });
  } catch (e) {
    throw new Error("Cannot reach the server. Is it running?");
  }
  let data = null;
  try { data = await res.json(); } catch (_) { /* non-JSON */ }
  if (!res.ok) throw new Error((data && data.detail) || `Request failed (${res.status})`);
  return data;
}

function toast(msg, kind = "") {
  const t = el("div", `toast ${kind}`, msg);
  $("#toasts").appendChild(t);
  setTimeout(() => t.remove(), kind === "err" ? 6000 : 3500);
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function timeAgo(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return "";
  const s = (Date.now() - d.getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return d.toLocaleDateString();
}

/* --------------------------------------------------------------- markdown */

function inline(md) {
  let s = escapeHtml(md);
  const codes = [];
  s = s.replace(/`([^`]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
  s = s.replace(/\[(\d+(?:\s*[,;]\s*\d+)*)\]/g, (_, nums) =>
    nums.split(/\s*[,;]\s*/).map((n) => `<button type="button" class="cite" data-n="${n}">${n}</button>`).join("")
  );
  s = s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[+i]}</code>`);
  return s;
}

function renderMarkdown(md) {
  const lines = md.replace(/\r/g, "").split("\n");
  const out = [];
  let list = null; // {type, items}
  let para = [];
  let code = null;

  const flushPara = () => { if (para.length) { out.push(`<p>${inline(para.join(" "))}</p>`); para = []; } };
  const flushList = () => {
    if (list) { out.push(`<${list.type}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.type}>`); list = null; }
  };

  for (const raw of lines) {
    if (code !== null) {
      if (/^\s*```/.test(raw)) { out.push(`<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`); code = null; }
      else code.push(raw);
      continue;
    }
    if (/^\s*```/.test(raw)) { flushPara(); flushList(); code = []; continue; }
    const line = raw.trimEnd();
    if (!line.trim()) { flushPara(); flushList(); continue; }
    let m;
    if ((m = line.match(/^\s{0,3}(#{1,6})\s+(.*)$/))) {
      flushPara(); flushList();
      const lvl = Math.min(4, Math.max(3, m[1].length));
      out.push(`<h${lvl}>${inline(m[2])}</h${lvl}>`);
    } else if ((m = line.match(/^\s*(?:[-*+•])\s+(.*)$/))) {
      flushPara();
      if (!list || list.type !== "ul") { flushList(); list = { type: "ul", items: [] }; }
      list.items.push(m[1]);
    } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
      flushPara();
      if (!list || list.type !== "ol") { flushList(); list = { type: "ol", items: [] }; }
      list.items.push(m[1]);
    } else if (list && /^\s{2,}\S/.test(raw)) {
      list.items[list.items.length - 1] += " " + line.trim();
    } else {
      flushList();
      para.push(line.trim());
    }
  }
  if (code !== null) out.push(`<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`);
  flushPara(); flushList();
  return out.join("");
}

/* ------------------------------------------------------------------ health */

async function refreshHealth() {
  const status = $("#status");
  try {
    const h = await api("/api/health");
    state.health = h;
    status.className = "status " + (h.ollama ? "ok" : "err");
    $("#statusText").textContent = h.ollama
      ? `Ollama · ${h.embeddings ? "hybrid search" : "keyword search"}`
      : "Ollama offline - start the Ollama app";
    renderModels(h);
  } catch (e) {
    status.className = "status err";
    $("#statusText").textContent = "Server offline";
  }
}

function renderModels(h) {
  const sel = $("#modelSelect");
  const models = h.models || [];
  const current = state.model && models.includes(state.model) ? state.model : h.answer_model || models[0] || "";
  const sig = models.join("|") + "#" + current;
  if (sel.dataset.sig === sig) return;
  sel.dataset.sig = sig;
  sel.innerHTML = "";
  if (!models.length) {
    sel.appendChild(new Option("No models", ""));
    sel.disabled = true;
    return;
  }
  sel.disabled = false;
  models.forEach((m) => sel.appendChild(new Option(m.replace(/:latest$/, ""), m, false, m === current)));
  state.model = current;
}

/* --------------------------------------------------------------- documents */

async function refreshDocs() {
  try {
    const data = await api("/api/documents");
    state.docs = data.documents || [];
    state.maxDocs = data.max_documents || state.maxDocs;
    renderDocs();
    if (state.docs.some((d) => d.status === "processing")) setTimeout(refreshDocs, 1500);
  } catch (e) {
    toast(e.message, "err");
  }
}

function renderDocs() {
  const list = $("#docList");
  list.innerHTML = "";
  $("#docCount").textContent = `${state.docs.length} / ${state.maxDocs}`;
  $("#docEmpty").hidden = state.docs.length > 0;
  $("#docToolbar").hidden = state.docs.length === 0;
  const ready = state.docs.filter((d) => d.status === "ready");
  $("#selectedCount").textContent = `${ready.filter((d) => d.is_selected).length} of ${ready.length} selected`;

  for (const doc of state.docs) {
    const li = el("li", `doc ${doc.is_selected ? "" : "off"} ${doc.status}`);
    li.title = doc.source_url || doc.name;

    const cb = el("input");
    cb.type = "checkbox";
    cb.checked = doc.is_selected;
    cb.disabled = doc.status !== "ready";
    cb.setAttribute("aria-label", `Use ${doc.name}`);
    cb.addEventListener("click", (e) => e.stopPropagation());
    cb.addEventListener("change", () => toggleDoc(doc, cb.checked));

    const badge = el("span", `badge ${doc.source_type}`, doc.source_type === "url" ? "web" : doc.source_type);

    const text = el("div", "doc-text");
    text.appendChild(el("div", "doc-name", doc.name));
    const meta = el("div", "doc-meta");
    if (doc.status === "processing") {
      meta.innerHTML = '<span class="spinner"></span> Indexing…';
    } else if (doc.status === "error") {
      meta.classList.add("err");
      meta.textContent = doc.error || "Failed";
      meta.title = doc.error || "";
    } else {
      meta.textContent = `${doc.chunk_count} chunk${doc.chunk_count === 1 ? "" : "s"}`;
    }
    text.appendChild(meta);

    const actions = el("div", "doc-actions");
    if (doc.status === "error") {
      const retry = el("button", "icon-btn");
      retry.type = "button";
      retry.title = "Retry";
      retry.innerHTML = ICONS.retry;
      retry.addEventListener("click", (e) => { e.stopPropagation(); retryDoc(doc); });
      actions.appendChild(retry);
    }
    const del = el("button", "icon-btn");
    del.type = "button";
    del.title = "Remove";
    del.innerHTML = ICONS.trash;
    del.addEventListener("click", (e) => { e.stopPropagation(); deleteDoc(doc); });
    actions.appendChild(del);

    li.addEventListener("click", () => { if (!cb.disabled) { cb.checked = !cb.checked; toggleDoc(doc, cb.checked); } });
    li.append(cb, badge, text, actions);
    list.appendChild(li);
  }
}

async function toggleDoc(doc, selected) {
  doc.is_selected = selected;
  renderDocs();
  try {
    await api(`/api/documents/${doc.id}/select`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ selected }),
    });
  } catch (e) {
    toast(e.message, "err");
    refreshDocs();
  }
}

async function selectAll(selected) {
  try {
    await api("/api/documents/select-all", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ selected }),
    });
  } catch (e) { toast(e.message, "err"); }
  refreshDocs();
}

async function deleteDoc(doc) {
  if (!confirm(`Remove “${doc.name}” from the knowledge hub?`)) return;
  try {
    await api(`/api/documents/${doc.id}`, { method: "DELETE" });
    toast(`Removed ${doc.name}`);
  } catch (e) { toast(e.message, "err"); }
  refreshDocs();
}

async function retryDoc(doc) {
  doc.status = "processing";
  renderDocs();
  try {
    const r = await api(`/api/documents/${doc.id}/retry`, { method: "POST" });
    toast(`Indexed ${doc.name} (${r.chunks_indexed} chunks)`, "ok");
  } catch (e) { toast(e.message, "err"); }
  refreshDocs();
}

async function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  const zone = $("#dropzone");
  zone.classList.add("busy");
  // optimistic placeholders
  const placeholders = files.map((f) => ({
    id: "tmp-" + Math.random(), name: f.name, source_type: (f.name.split(".").pop() || "").toLowerCase(),
    status: "processing", is_selected: true, chunk_count: 0,
  }));
  state.docs = [...placeholders, ...state.docs];
  renderDocs();

  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  try {
    const data = await api("/api/documents/upload", { method: "POST", body: form });
    for (const r of data.results || []) {
      if (r.ok) toast(`Indexed ${r.name} · ${r.chunks_indexed} chunks`, "ok");
      else toast(`${r.name}: ${r.error}`, "err");
    }
  } catch (e) {
    toast(e.message, "err");
  } finally {
    zone.classList.remove("busy");
    $("#fileInput").value = "";
    refreshDocs();
  }
}

async function addUrl(url) {
  const input = $("#urlInput");
  input.disabled = true;
  const placeholder = { id: "tmp-url", name: url, source_type: "url", status: "processing", is_selected: true, chunk_count: 0 };
  state.docs = [placeholder, ...state.docs];
  renderDocs();
  try {
    const r = await api("/api/documents/url", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }),
    });
    toast(`Indexed ${r.name} · ${r.chunks_indexed} chunks`, "ok");
    input.value = "";
  } catch (e) {
    toast(e.message, "err");
  } finally {
    input.disabled = false;
    refreshDocs();
  }
}

/* ------------------------------------------------------------------- chat */

function renderSuggestions() {
  const box = $("#suggestions");
  box.innerHTML = "";
  for (const [title, q] of SUGGESTIONS) {
    const b = el("button", "suggestion");
    b.type = "button";
    b.innerHTML = `<strong>${escapeHtml(title)}</strong>${escapeHtml(q)}`;
    b.addEventListener("click", () => ask(q));
    box.appendChild(b);
  }
}

function showWelcome(show) {
  $("#welcome").hidden = !show;
}

function scrollToBottom(force = false) {
  const chat = $("#chat");
  const nearBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 160;
  if (force || nearBottom) chat.scrollTop = chat.scrollHeight;
}

function addUserMessage(text) {
  const m = el("div", "msg user");
  m.appendChild(el("div", "bubble", text));
  $("#messages").appendChild(m);
  scrollToBottom(true);
}

function addAssistantShell() {
  const m = el("div", "msg assistant");
  const av = el("div", "avatar");
  av.innerHTML = ICONS.bot;
  const body = el("div", "body");
  const answer = el("div", "answer");
  answer.innerHTML = '<span class="typing"><i></i><i></i><i></i></span><span class="stage">Searching your documents…</span>';
  body.appendChild(answer);
  m.append(av, body);
  $("#messages").appendChild(m);
  scrollToBottom(true);
  return { root: m, body, answer };
}

function renderSources(shell, citations) {
  shell.body.querySelector(".sources")?.remove();
  if (!citations || !citations.length) return;
  const wrap = el("div", "sources");
  const head = el("div", "sources-head", "Sources ");
  if (citations.some((c) => c.inferred)) head.appendChild(el("small", "", "· most relevant passages"));
  wrap.appendChild(head);
  for (const c of citations) {
    const card = el("div", "source");
    const ns = [c.n, ...(c.aliases || [])];
    card.dataset.ns = ns.join(" ");
    const top = el("div", "source-top");
    top.append(el("span", "n", ns.join(", ")), el("span", "name", c.source), el("span", "loc", c.location));
    card.appendChild(top);
    card.appendChild(el("blockquote", "quote", `“${c.quote}”`));
    if (c.context && c.context.trim() !== c.quote.replace(/ …$/, "").trim()) {
      const det = el("details");
      det.appendChild(el("summary", "", "Show full passage"));
      det.appendChild(el("p", "", c.context));
      card.appendChild(det);
    }
    wrap.appendChild(card);
  }
  shell.body.appendChild(wrap);
}

function renderActions(shell, text) {
  const bar = el("div", "msg-actions");
  const copy = el("button", "icon-btn");
  copy.type = "button";
  copy.innerHTML = ICONS.copy + "<span>Copy</span>";
  copy.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(text); toast("Copied"); } catch (_) { toast("Copy failed", "err"); }
  });
  bar.appendChild(copy);
  shell.body.appendChild(bar);
}

function finalizeAnswer(shell, data) {
  shell.answer.classList.remove("caret");
  shell.answer.classList.toggle("notfound", !!data.not_found);
  shell.answer.innerHTML = renderMarkdown(data.answer || "");
  renderSources(shell, data.citations);
  if (!data.not_found) renderActions(shell, data.answer || "");
}

// citation chip -> highlight matching source card in the same message
$("#messages").addEventListener("click", (e) => {
  const chip = e.target.closest(".cite");
  if (!chip) return;
  const msg = chip.closest(".msg");
  const card = msg && msg.querySelector(`.source[data-ns~="${chip.dataset.n}"]`);
  if (!card) return;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1200);
});

function setBusy(busy) {
  const btn = $("#sendBtn");
  btn.classList.toggle("stop", busy);
  btn.setAttribute("aria-label", busy ? "Stop" : "Send");
  $("#composerHint").textContent = busy ? "Generating… click ■ to stop" : "Enter to send · Shift+Enter for a new line";
}

async function ask(question) {
  question = (question || "").trim();
  if (!question || state.controller) return;
  const selected = state.docs.filter((d) => d.is_selected && d.status === "ready").map((d) => d.id);

  showWelcome(false);
  addUserMessage(question);
  const shell = addAssistantShell();
  const input = $("#questionInput");
  input.value = "";
  autosize();

  const controller = new AbortController();
  state.controller = controller;
  setBusy(true);

  let text = "";
  let raf = 0;
  const paint = () => {
    raf = 0;
    shell.answer.innerHTML = renderMarkdown(text);
    shell.answer.classList.add("caret");
    scrollToBottom();
  };

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        question, model: state.model || null,
        session_id: state.sessionId, selected_document_ids: selected,
      }),
    });
    if (!res.ok || !res.body) {
      let detail = `Request failed (${res.status})`;
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let finished = false;
    while (!finished) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === "start") {
          if (ev.session_id) { state.sessionId = ev.session_id; localStorage.setItem("ka.session", ev.session_id); }
          if (ev.sources && ev.sources.length) {
            const stage = shell.answer.querySelector(".stage");
            if (stage) stage.textContent = `Reading ${ev.sources.length} passages with ${(ev.model || "").replace(/:latest$/, "")}…`;
          }
        } else if (ev.type === "token") {
          text += ev.text;
          if (!raf) raf = requestAnimationFrame(paint);
        } else if (ev.type === "done") {
          if (raf) cancelAnimationFrame(raf);
          finalizeAnswer(shell, ev);
          finished = true;
        } else if (ev.type === "error") {
          throw new Error(ev.message);
        }
      }
    }
    if (!finished) {
      if (raf) cancelAnimationFrame(raf);
      finalizeAnswer(shell, { answer: text || "The response ended unexpectedly.", citations: [] });
    }
  } catch (e) {
    if (raf) cancelAnimationFrame(raf);
    shell.answer.classList.remove("caret");
    if (e.name === "AbortError") {
      shell.answer.innerHTML = renderMarkdown(text ? text + "\n\n*(stopped)*" : "*Stopped.*");
    } else {
      shell.answer.classList.add("error");
      shell.answer.textContent = e.message;
    }
  } finally {
    state.controller = null;
    setBusy(false);
    scrollToBottom();
    refreshHistory();
    input.focus();
  }
}

/* ---------------------------------------------------------------- history */

async function refreshHistory() {
  try {
    const data = await api("/api/sessions");
    const list = $("#historyList");
    list.innerHTML = "";
    for (const s of data.sessions || []) {
      const li = el("li", `history-item ${s.id === state.sessionId ? "active" : ""}`);
      li.title = `${s.title} · ${timeAgo(s.updated_at)}`;
      li.appendChild(el("span", "", s.title));
      const del = el("button", "icon-btn");
      del.type = "button";
      del.title = "Delete chat";
      del.innerHTML = ICONS.trash;
      del.addEventListener("click", async (e) => {
        e.stopPropagation();
        try { await api(`/api/sessions/${s.id}`, { method: "DELETE" }); } catch (err) { toast(err.message, "err"); }
        if (s.id === state.sessionId) newChat();
        refreshHistory();
      });
      li.appendChild(del);
      if (s.id === state.sessionId) $("#chatTitle").textContent = s.title;
      li.addEventListener("click", () => loadSession(s.id));
      list.appendChild(li);
    }
  } catch (_) { /* non-critical */ }
}

async function loadSession(id) {
  if (state.controller) return;
  try {
    const data = await api(`/api/sessions/${id}/messages`);
    state.sessionId = id;
    localStorage.setItem("ka.session", id);
    $("#messages").innerHTML = "";
    const msgs = data.messages || [];
    showWelcome(msgs.length === 0);
    for (const m of msgs) {
      if (m.role === "user") addUserMessage(m.content);
      else {
        const shell = addAssistantShell();
        const nf = m.content.startsWith("I couldn't find") || m.content.startsWith("No resources are selected");
        finalizeAnswer(shell, { answer: m.content, citations: m.citations, not_found: nf });
      }
    }
    scrollToBottom(true);
    refreshHistory();
    $("#sidebar").classList.remove("open");
  } catch (e) {
    toast(e.message, "err");
  }
}

function newChat() {
  if (state.controller) state.controller.abort();
  state.sessionId = null;
  localStorage.removeItem("ka.session");
  $("#messages").innerHTML = "";
  $("#chatTitle").textContent = "New chat";
  showWelcome(true);
  refreshHistory();
  $("#questionInput").focus();
  $("#sidebar").classList.remove("open");
}

/* ----------------------------------------------------------------- wiring */

function autosize() {
  const t = $("#questionInput");
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight, 200) + "px";
}

function wire() {
  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    if (state.controller) { state.controller.abort(); return; }
    ask($("#questionInput").value);
  });
  $("#questionInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!state.controller) ask(e.target.value);
    }
  });
  $("#questionInput").addEventListener("input", autosize);

  $("#modelSelect").addEventListener("change", (e) => {
    state.model = e.target.value;
    localStorage.setItem("ka.model", state.model);
  });

  $("#newChatBtn").addEventListener("click", newChat);
  $("#menuBtn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));

  const zone = $("#dropzone");
  $("#fileInput").addEventListener("change", (e) => uploadFiles(e.target.files));
  ["dragenter", "dragover"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.remove("drag"); }));
  zone.addEventListener("drop", (e) => uploadFiles(e.dataTransfer.files));
  // dropping a file anywhere else should not navigate away
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  $("#urlForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const url = $("#urlInput").value.trim();
    if (url) addUrl(url);
  });
  $("#selectAllBtn").addEventListener("click", () => selectAll(true));
  $("#selectNoneBtn").addEventListener("click", () => selectAll(false));

  window.addEventListener("focus", () => { refreshDocs(); refreshHealth(); });
}

async function init() {
  wire();
  renderSuggestions();
  await Promise.all([refreshHealth(), refreshDocs()]);
  if (state.sessionId) await loadSession(state.sessionId);
  else refreshHistory();
  setInterval(refreshHealth, 20000);
}

init();
