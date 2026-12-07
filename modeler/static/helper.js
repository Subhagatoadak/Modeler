// Modeler AI: a chat assistant available on every page, and "Fix with AI" diagnoses with one-click fixes.
import { TOKEN, $, $$, esc, icon, toast, toastErr, confirmModal, md, wireMarkdown } from "./core.js";

const STORE = "modeler-ai-chat";
const SUGGEST = {
  home: ["What can Modeler do for me?", "Which models run well on my machine?", "Walk me through deploying my first model"],
  discover: ["Which model should I download for coding help?", "GGUF, MLX or safetensors - which files do I need?"],
  downloads: ["My download is stuck - what should I do?", "How do I speed up downloads?"],
  library: ["Which of my models should I quantize?", "How do I free up disk space safely?"],
  analyze: ["How do I read the capacity plan?", "How many users can one A40 serve?"],
  assistant: ["What should I ask the coding agent to do?", "Claude Code vs Codex vs Gemini CLI?"],
  quantize: ["Which quantization should I pick?", "MLX vs GGUF on a Mac?", "When should I use AWQ on RunPod?"],
  designer: ["How do I distill a 7B model into a 1B?", "Logit KD or synthetic data - which is better?"],
  deploy: ["Why is my deployment not starting?", "Which GPU should I use for a 70B model?", "How do I lower my RunPod bill?"],
  playground: ["Why are responses slow?", "How do I compare two models fairly?"],
  settings: ["Where do I get the API keys?", "How do updates work?"],
};

export function initHelper({ api, go, page }) {
  const fab = $("#aiFab"), panel = $("#aiPanel");
  let msgs = load(), focus = null, busy = false, ctrl = null, providers = [], fixedCb = null;

  fab.insertAdjacentHTML("afterbegin", `${icon("sparkles")}<span>Ask AI</span>`);
  panel.innerHTML = `
    <div class="ai-head">
      <div class="av">${icon("bot")}</div>
      <div class="grow"><b>Modeler AI</b><small id="aiSub">Help with anything in the app</small></div>
      <select id="aiProv" title="Which AI answers"></select>
      <button class="btn icon sm ghost" id="aiClear" title="New conversation">${icon("refresh")}</button>
      <button class="btn icon sm ghost" id="aiClose" title="Close">${icon("x")}</button>
    </div>
    <div class="ai-focus" id="aiFocus" style="display:none"></div>
    <div class="ai-log" id="aiLog"></div>
    <div class="ai-input"><textarea id="aiIn" rows="1" placeholder="Ask anything about models, GPUs, errors…"></textarea>
      <button class="btn primary" id="aiSend">${icon("send")}</button></div>`;
  const log = $("#aiLog", panel), input = $("#aiIn", panel);

  const open = async (show = true) => {
    panel.classList.toggle("show", show);
    fab.classList.remove("alert");
    if (show) { await loadProviders(); render(); setTimeout(() => input.focus(), 60); }
  };
  fab.onclick = () => open(!panel.classList.contains("show"));
  $("#aiClose", panel).onclick = () => open(false);
  $("#aiClear", panel).onclick = () => { ctrl?.abort(); msgs = []; setFocus(null); save(); render(); };
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "j") { e.preventDefault(); open(!panel.classList.contains("show")); }
  });

  async function loadProviders() {
    try {
      const r = await api("/api/helper/providers");
      providers = r.providers;
      const sel = $("#aiProv", panel);
      sel.innerHTML = `<option value="auto">Auto</option>` + providers.map((p) =>
        `<option value="${esc(p.id)}" ${p.ready ? "" : "disabled"}>${esc(p.label)}${p.ready ? "" : " - add key"}</option>`).join("");
      sel.value = providers.some((p) => p.id === r.selected && p.ready) ? r.selected : "auto";
      const active = providers.find((p) => p.id === r.active);
      $("#aiSub", panel).textContent = active ? `Answering with ${active.label}` : "Add a Gemini key or start an endpoint to chat";
      sel.onchange = () => api("/api/settings", { method: "POST", body: { helper_provider: sel.value } }).then(loadProviders).catch(toastErr);
    } catch { /* offline backend: the send call will show the error */ }
  }

  function setFocus(f) {
    focus = f;
    const bar = $("#aiFocus", panel);
    bar.style.display = f ? "" : "none";
    if (f) {
      bar.innerHTML = `${icon("sparkles")}<span class="grow ellipsis">Talking about <b>${esc(f.title || f.kind)}</b> - its logs and settings are included</span><button class="btn icon sm ghost" title="Stop including it">${icon("x")}</button>`;
      $("button", bar).onclick = () => setFocus(null);
    }
  }

  // ------------------------------------------------------------ rendering
  function render() {
    if (!msgs.length) {
      const p = page();
      log.innerHTML = `<div class="ai-welcome"><div class="big">${icon("sparkles")}</div><h3>Hi! How can I help?</h3>
        <div>I can see your machine, downloads, deployments and recent jobs - ask me anything, or press <b>Fix with AI</b> on anything that fails.</div></div>
        <div class="ai-suggest">${(SUGGEST[p] || SUGGEST.home).map((q) => `<button class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join("")}</div>`;
      $$("[data-q]", log).forEach((b) => (b.onclick = () => send(b.dataset.q)));
      return;
    }
    log.innerHTML = "";
    msgs.forEach((m, i) => log.appendChild(node(m, i)));
    log.scrollTop = log.scrollHeight;
  }
  function node(m, i) {
    const d = document.createElement("div");
    if (m.type === "diag") { d.className = "ai-diag"; d.innerHTML = diagHTML(m.diag); wireDiag(d, m.diag); return d; }
    if (m.role === "user") { d.className = "ai-msg user"; d.textContent = m.content; return d; }
    d.className = `ai-msg bot md${m.error ? " err" : ""}`;
    d.innerHTML = m.error ? esc(m.content) : md(m.content || "") || '<span class="typing"><i></i><i></i><i></i></span>';
    wireLinks(d);
    d.dataset.i = i;
    return d;
  }
  function wireLinks(el) {
    wireMarkdown(el);
    $$('a[href^="#/"]', el).forEach((a) => (a.onclick = (e) => { e.preventDefault(); go(a.getAttribute("href").slice(2)); }));
  }
  const conf = { high: ["green", "confident"], medium: ["amber", "likely"], low: ["", "a guess"] };
  function diagHTML(g) {
    const [cls, word] = conf[g.confidence] || conf.medium;
    return `<div class="dh"><div class="row between"><span class="small dim">${icon("sparkles")} Diagnosis · ${esc(g.item?.title || g.item?.kind || "")}</span><span class="pill ${cls}">${word}</span></div>
        <b class="mt-s">${esc(g.summary || "Here is what I found")}</b></div>
      ${g.cause ? `<div class="cause"><b>Cause:</b> ${esc(g.cause)}</div>` : ""}
      ${(g.fixes || []).map((f, i) => `<div class="ai-fix"><div class="row" style="align-items:flex-start"><span class="n">${i + 1}</span>
        <div class="grow"><b>${esc(f.title)}</b><div class="md">${md(f.detail)}</div>
        ${f.action ? `<button class="btn sm primary mt-s" data-fix="${i}" ${f.applied ? "disabled" : ""}>${icon(f.action.type === "open" ? "external" : "bolt")} ${esc(actionLabel(f.action))}${f.applied ? " ✓" : ""}</button>` : ""}
        </div></div></div>`).join("") || `<div class="ai-fix muted small">No specific fix found - ask a follow-up question below.</div>`}`;
  }
  function actionLabel(a) {
    if (a.type === "open") return `Open ${a.page[0].toUpperCase() + a.page.slice(1)}`;
    if (a.type === "resume_download") return "Retry the download";
    const c = a.changes || {}, parts = [];
    if (c.model) parts.push(c.model);
    if (c.gpu_id) parts.push(`${c.gpu_count ? `${c.gpu_count}× ` : ""}${c.gpu_id.replace("NVIDIA ", "")}`);
    else if (c.gpu_count) parts.push(`${c.gpu_count} GPUs`);
    if (c.max_model_len) parts.push(`context ${c.max_model_len}`);
    if (c.ctx) parts.push(`context ${c.ctx}`);
    if ("quantization" in c) parts.push(c.quantization ? `${c.quantization} quantization` : "no quantization");
    if (c.backend) parts.push(c.backend);
    return `Relaunch with ${parts.join(", ")}`;
  }
  function wireDiag(el, g) {
    wireLinks(el);
    $$("[data-fix]", el).forEach((b) => (b.onclick = async () => {
      const f = g.fixes[+b.dataset.fix], a = f.action, item = g.item;
      try {
        if (a.type === "open") { go(a.page); return; }
        if (a.type === "resume_download") {
          await api(`/api/downloads/${item.id}/resume`, { method: "POST" });
          toast("Download resumed", "ok");
        } else if (a.type === "relaunch") {
          const paid = item.kind === "endpoint" && !item.local;
          if (!(await confirmModal("Relaunch with these changes?", `${esc(actionLabel(a))}.<br><br>${paid
            ? "The current pods are <b>terminated</b> and new ones are created - they boot in 5-20 minutes and are billed from now."
            : "The local server is stopped and started again."}`, "Relaunch", paid))) return;
          const ep = await api(`/api/endpoints/${item.id}/relaunch`, { method: "POST", body: { changes: a.changes } });
          toast(`Relaunching as ${ep.name}`, "ok", 6000);
          g.item = { ...item, id: ep.id };
          setFocus({ kind: "endpoint", id: ep.id, title: ep.name });
        }
        f.applied = true; save(); render();
        fixedCb?.();
      } catch (e) { toastErr(e); }
    }));
  }

  // ------------------------------------------------------------ actions
  async function diagnose({ kind, id, title, onFixed }) {
    fixedCb = onFixed || null;
    await open(true);
    setFocus({ kind, id, title });
    msgs.push({ role: "user", content: `${title ? `"${title}"` : `This ${kind}`} has a problem - what's wrong and how do I fix it?` });
    const wait = { role: "assistant", content: "", pending: true };
    msgs.push(wait); render();
    try {
      const g = await api("/api/helper/diagnose", { method: "POST", body: { kind, id, provider: $("#aiProv", panel).value } });
      g.item = { kind, id, title, local: g.context?.includes('"kind": "local"') };
      msgs.splice(msgs.indexOf(wait), 1, { type: "diag", diag: g, content: diagText(g) });
    } catch (e) {
      msgs.splice(msgs.indexOf(wait), 1, { role: "assistant", content: e.message, error: true });
    }
    save(); render();
  }
  const diagText = (g) => `Diagnosis: ${g.summary}\nCause: ${g.cause}\n${(g.fixes || []).map((f, i) => `${i + 1}. ${f.title}: ${f.detail}`).join("\n")}`;

  async function send(text) {
    text = (text ?? input.value).trim();
    if (busy) { ctrl?.abort(); return; }
    if (!text) return;
    input.value = "";
    msgs.push({ role: "user", content: text });
    const bot = { role: "assistant", content: "" };
    msgs.push(bot); render();
    const el = log.lastElementChild;
    busy = true; $("#aiSend", panel).innerHTML = icon("stop");
    ctrl = new AbortController();
    const history = msgs.filter((m) => m !== bot && !m.error && !m.pending)
      .map((m) => ({ role: m.type === "diag" ? "assistant" : m.role, content: m.content })).slice(-20);
    try {
      const res = await fetch("/api/helper/chat", { method: "POST", signal: ctrl.signal,
        headers: { "content-type": "application/json", "x-modeler-token": TOKEN },
        body: JSON.stringify({ messages: history, page: page(), provider: $("#aiProv", panel).value, focus }) });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
      const reader = res.body.getReader(), dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n"); buf = parts.pop();
        for (const p of parts) {
          const data = p.replace(/^data:\s?/, "").trim();
          if (!data || data === "[DONE]") continue;
          let j; try { j = JSON.parse(data); } catch { continue; }
          if (j.error) throw new Error(j.error);
          if (j.t) {
            bot.content += j.t;
            el.innerHTML = md(bot.content);
            const stick = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
            if (stick) log.scrollTop = log.scrollHeight;
          }
        }
      }
      wireLinks(el);
    } catch (e) {
      if (e.name !== "AbortError") { bot.content = e.message; bot.error = true; el.className = "ai-msg bot err"; el.textContent = e.message; }
    }
    busy = false; $("#aiSend", panel).innerHTML = icon("send");
    if (!bot.content) msgs.splice(msgs.indexOf(bot), 1);
    save();
  }
  $("#aiSend", panel).onclick = () => send();
  input.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } };
  input.oninput = () => { input.style.height = "auto"; input.style.height = `${Math.min(140, input.scrollHeight)}px`; };

  window.addEventListener("modeler:ai", (e) => diagnose(e.detail || {}));

  function load() { try { return JSON.parse(localStorage.getItem(STORE) || "[]").slice(-40); } catch { return []; } }
  function save() { localStorage.setItem(STORE, JSON.stringify(msgs.filter((m) => !m.pending).slice(-40))); }
}
