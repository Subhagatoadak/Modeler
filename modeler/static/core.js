// Shared helpers: API client, formatting, icons, toasts, modals, markdown, live console.

const params = new URLSearchParams(location.search);
if (params.get("t")) {
  sessionStorage.setItem("modeler-token", params.get("t"));
  history.replaceState(null, "", location.pathname + location.hash);
}
export const TOKEN = sessionStorage.getItem("modeler-token") || "";

export async function api(path, { method = "GET", body, raw = false } = {}) {
  const res = await fetch(path, {
    method,
    headers: { "x-modeler-token": TOKEN, ...(body !== undefined ? { "content-type": "application/json" } : {}) },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (raw) return res;
  let data = null;
  try { data = await res.json(); } catch { /* empty */ }
  if (!res.ok) {
    let msg = data?.detail ?? `HTTP ${res.status}`;
    if (Array.isArray(msg)) msg = msg.map((d) => d.msg || JSON.stringify(d)).join("; ");
    const err = new Error(typeof msg === "string" ? msg : msg?.msg || JSON.stringify(msg));
    err.status = res.status;
    if (msg && typeof msg === "object" && !Array.isArray(msg)) err.data = msg;  // structured detail, e.g. {msg, suggested}
    throw err;
  }
  return data;
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

export function fmtBytes(n, d = 1) {
  if (n == null || isNaN(n)) return "—";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1000 && i < u.length - 1) { n /= 1000; i++; }
  return `${n.toFixed(i === 0 ? 0 : d)} ${u[i]}`;
}
export const fmtGB = (gb) => (gb == null ? "—" : gb >= 100 ? `${gb.toFixed(0)} GB` : `${gb.toFixed(1)} GB`);
export function fmtNum(n) {
  if (n == null) return "—";
  if (n >= 1e9) return (n / 1e9).toFixed(1) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(Math.round(n));
}
export function fmtDur(s) {
  if (s == null || !isFinite(s)) return "—";
  s = Math.max(0, Math.round(s));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
  return `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
}
export function ago(ts) {
  if (!ts) return "";
  const t = typeof ts === "number" ? ts * 1000 : Date.parse(ts);
  const s = (Date.now() - t) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  if (s < 86400 * 30) return `${Math.floor(s / 86400)}d ago`;
  return new Date(t).toLocaleDateString();
}
export const money = (v) => (v == null ? "—" : v >= 100 ? `$${v.toFixed(0)}` : `$${v.toFixed(2)}`);

const P = {
  home: '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/><path d="M10 20v-6h4v6"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>',
  download: '<path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M5 21h14"/>',
  library: '<rect x="3" y="4" width="6" height="16" rx="1.5"/><rect x="11" y="4" width="4" height="16" rx="1.5"/><path d="M17.5 5.5l3.5 14"/>',
  chart: '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 6-7"/>',
  sparkles: '<path d="M12 3l1.8 4.7L18.5 9.5l-4.7 1.8L12 16l-1.8-4.7L5.5 9.5l4.7-1.8z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
  code: '<path d="M8 6l-6 6 6 6"/><path d="M16 6l6 6-6 6"/><path d="M14 4l-4 16"/>',
  layers: '<path d="M12 2l10 5-10 5L2 7z"/><path d="M2 12l10 5 10-5"/><path d="M2 17l10 5 10-5"/>',
  database: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  brain: '<path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 3 3h0a3 3 0 0 0 3-3V7a3 3 0 0 0-3-3z"/><path d="M15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-3 3h0a3 3 0 0 1-3-3"/><path d="M9 10h2M13 14h2"/>',
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  rocket: '<path d="M5 15c-1.5 1.5-2 5-2 5s3.5-.5 5-2"/><path d="M9 15l-3-3c1-4 4.5-9 13-9 0 8.5-5 12-9 13z"/><circle cx="15" cy="9" r="1.6"/>',
  chat: '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 21l1.9-5.4A8 8 0 1 1 21 12z"/>',
  flow: '<rect x="2" y="3" width="7" height="6" rx="1.5"/><rect x="15" y="15" width="7" height="6" rx="1.5"/><rect x="15" y="3" width="7" height="6" rx="1.5"/><path d="M9 6h6"/><path d="M18.5 9v6"/>',
  settings: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>',
  pause: '<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>',
  play: '<path d="M6 4l14 8-14 8z"/>',
  x: '<path d="M18 6L6 18M6 6l12 12"/>',
  trash: '<path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M19 6l-1 14H6L5 6"/>',
  folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  heart: '<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8L12 21l8.8-8.6a5.5 5.5 0 0 0 0-7.8z"/>',
  cpu: '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
  disk: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  bolt: '<path d="M13 2L3 14h8l-1 8 10-12h-8z"/>',
  link: '<path d="M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7"/><path d="M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7"/>',
  check: '<path d="M20 6L9 17l-5-5"/>',
  refresh: '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
  wifi: '<path d="M5 12.5a10 10 0 0 1 14 0"/><path d="M8.5 16a5 5 0 0 1 7 0"/><path d="M2 9a15 15 0 0 1 20 0"/><circle cx="12" cy="19.5" r="1"/>',
  copy: '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/>',
  cube: '<path d="M12 2l8.7 5v10L12 22l-8.7-5V7z"/><path d="M12 22V12M20.7 7L12 12 3.3 7"/>',
  send: '<path d="M22 2L11 13"/><path d="M22 2l-7 20-4-9-9-4z"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
  gauge: '<path d="M12 14l4-4"/><path d="M3.3 19a10 10 0 1 1 17.4 0"/>',
  cloud: '<path d="M17.5 19a4.5 4.5 0 1 0-1.4-8.8A6 6 0 0 0 4.5 12 3.5 3.5 0 0 0 5 19z"/>',
  wand: '<path d="M15 4V2M15 16v-2M8 9h2M20 9h2M17.8 11.8l1.4 1.4M17.8 6.2l1.4-1.4M12.2 6.2l-1.4-1.4"/><path d="M3 21l9-9"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  zoomin: '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3M11 8v6M8 11h6"/>',
  zoomout: '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3M8 11h6"/>',
  fit: '<path d="M3 9V3h6M21 9V3h-6M3 15v6h6M21 15v6h-6"/>',
  file: '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/>',
  external: '<path d="M14 3h7v7"/><path d="M10 14L21 3"/><path d="M21 14v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5"/>',
  lock: '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
  update: '<path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8z"/>',
  bot: '<rect x="4" y="8" width="16" height="12" rx="4"/><path d="M12 4v4M9 14h.01M15 14h.01M2 13v2M22 13v2"/><circle cx="12" cy="3" r="1"/>',
  palette: '<circle cx="13.5" cy="6.5" r="1.5"/><circle cx="17.5" cy="10.5" r="1.5"/><circle cx="8.5" cy="7.5" r="1.5"/><circle cx="6.5" cy="12.5" r="1.5"/><path d="M12 2a10 10 0 0 0 0 20c1.1 0 2-.9 2-2 0-.5-.2-1-.5-1.3-.3-.4-.5-.8-.5-1.3 0-1.1.9-2 2-2h2.4A5.6 5.6 0 0 0 22 10c0-4.4-4.5-8-10-8z"/>',
};

/** Ask the AI helper (helper.js) to diagnose something: {kind: "job"|"endpoint"|"download", id, title}. */
export function askAI(detail) { window.dispatchEvent(new CustomEvent("modeler:ai", { detail })); }
export const icon = (name, cls = "") =>
  `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">${P[name] || ""}</svg>`;

export function toast(msg, kind = "info", ms = 4200) {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.innerHTML = `<span class="t-ic"></span><div>${esc(msg)}</div>`;
  $("#toasts").appendChild(el);
  setTimeout(() => { el.style.transition = "all .3s"; el.style.opacity = "0"; el.style.transform = "translateY(8px)"; }, ms);
  setTimeout(() => el.remove(), ms + 350);
}
export const toastErr = (e) => toast(e?.message || String(e), "err", 6500);

export function openModal(html, { onClose } = {}) {
  const m = $("#modal"), bg = $("#modalBg");
  m.innerHTML = html;
  m.classList.add("show"); bg.classList.add("show");
  const close = () => { m.classList.remove("show"); bg.classList.remove("show"); onClose?.(); };
  bg.onclick = close;
  $$("[data-close]", m).forEach((b) => (b.onclick = close));
  return { el: m, close };
}
export function confirmModal(title, body, okLabel = "Confirm", danger = false) {
  return new Promise((resolve) => {
    const { el, close } = openModal(`
      <h2>${esc(title)}</h2><div class="muted mt-s">${body}</div>
      <div class="row mt" style="justify-content:flex-end">
        <button class="btn ghost" data-close>Cancel</button>
        <button class="btn ${danger ? "warm" : "primary"}" id="cmOk">${esc(okLabel)}</button>
      </div>`, { onClose: () => resolve(false) });
    $("#cmOk", el).onclick = () => { resolve(true); el.classList.remove("show"); $("#modalBg").classList.remove("show"); };
  });
}
export function openDrawer(html) {
  const d = $("#drawer"), bg = $("#drawerBg");
  d.innerHTML = html;
  d.scrollTop = 0;
  d.classList.add("show"); bg.classList.add("show");
  const close = () => { d.classList.remove("show"); bg.classList.remove("show"); };
  bg.onclick = close;
  $$("[data-close]", d).forEach((b) => (b.onclick = close));
  return { el: d, close };
}

export async function pickPath(kind = "folder") {
  try {
    const r = await api("/api/pick", { method: "POST", body: { kind } });
    return r.path || null;
  } catch (e) { toastErr(e); return null; }
}
export function bindPicker(btn, input, kind = "folder") {
  btn.onclick = async () => { const p = await pickPath(kind); if (p) { input.value = p; input.dispatchEvent(new Event("change")); } };
}

export async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast("Copied to clipboard", "ok", 1800); }
  catch { toast("Copy failed", "err"); }
}

// ---------------------------------------------------------------- markdown
function inline(s) {
  return s
    .replace(/```(?:[\w-]+\s)?\s*([\s\S]+?)```/g, (_, c) => `<code>${c.trim()}</code>`)  // ```inline fences```
    .replace(/`([^`]+)`/g, (_, c) => `<code>${c}</code>`)
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
    .replace(/\[([^\]]+)\]\((#\/[\w-]+)\)/g, '<a href="$2">$1</a>');  // in-app page links
}
export function md(text) {
  const lines = String(text || "").split("\n");
  let out = "", i = 0;
  while (i < lines.length) {
    let line = lines[i];
    // fenced code: allows indentation (inside lists) and code on the opening line ("```bash uv run …")
    const fence = line.match(/^\s*```\s*([\w-]*)\s*(.*)$/);
    if (fence && !(fence[2] && /```\s*$/.test(fence[2]))) {
      const buf = fence[2] ? [fence[2]] : [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) {
        const l = lines[i++];
        if (/```\s*$/.test(l)) { buf.push(l.replace(/```\s*$/, "")); i--; lines[i] = "```"; continue; }
        buf.push(l);
      }
      i++;
      const ind = line.match(/^\s*/)[0].length;
      const code = esc(buf.map((l) => l.replace(new RegExp(`^\\s{0,${ind}}`), "")).join("\n"));
      out += `<pre data-lang="${esc(fence[1])}"><button class="btn sm ghost copy-btn" data-copy>${icon("copy")}</button><code>${code}</code></pre>`;
      continue;
    }
    if (/^\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      const row = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(esc(c.trim())));
      const head = row(line);
      i += 2;
      let body = "";
      while (i < lines.length && /^\|.*\|\s*$/.test(lines[i])) body += `<tr>${row(lines[i++]).map((c) => `<td>${c}</td>`).join("")}</tr>`;
      out += `<div class="table-wrap"><table><thead><tr>${head.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
      continue;
    }
    const h = line.match(/^(#{1,4})\s+(.*)/);
    if (h) { out += `<h${h[1].length}>${inline(esc(h[2]))}</h${h[1].length}>`; i++; continue; }
    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const ordered = /^\s*\d+\./.test(line);
      let items = "";
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) {
        items += `<li>${inline(esc(lines[i].replace(/^\s*([-*]|\d+\.)\s+/, "")))}</li>`;
        i++;
      }
      out += ordered ? `<ol>${items}</ol>` : `<ul>${items}</ul>`;
      continue;
    }
    if (line.startsWith(">")) { out += `<blockquote>${inline(esc(line.replace(/^>\s?/, "")))}</blockquote>`; i++; continue; }
    if (!line.trim()) { i++; continue; }
    const para = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|\s*```|\s*([-*]|\d+\.)\s|\|)/.test(lines[i])) para.push(lines[i++]);
    if (!para.length) { para.push(lines[i++]); }
    out += `<p>${inline(esc(para.join(" ")))}</p>`;
  }
  return out;
}
export function wireMarkdown(root) {
  $$("[data-copy]", root).forEach((b) => (b.onclick = () => copyText(b.parentElement.querySelector("code").innerText)));
}

// ---------------------------------------------------------------- live console
function classify(line) {
  if (line.startsWith("$ ")) return "l-cmd";
  if (/^(⚙|◆)/.test(line)) return "l-tool";
  if (/^(✔|──.*succeeded)|✔/.test(line)) return "l-ok";
  if (/(✖|error|Error|Traceback|failed)/.test(line)) return "l-err";
  if (/^\s+↳/.test(line)) return "l-dim";
  if (/^\[\d\d:\d\d/.test(line) || /WARNING/.test(line)) return "l-info";
  return "";
}
export function consoleHTML(title = "Output") {
  return `<div class="console"><div class="console-head"><span class="lights"><i></i><i></i><i></i></span>
    <b class="grow ellipsis" data-title>${esc(title)}</b><span data-status></span>
    <button class="btn sm ai" data-askai style="display:none">${icon("sparkles")} Fix with AI</button>
    <button class="btn sm ghost" data-cancel style="display:none">${icon("stop")} Stop</button>
    <button class="btn sm ghost" data-copylog>${icon("copy")}</button></div>
    <div class="console-body" data-body><span class="l-dim">Waiting for a job…</span></div></div>`;
}
const STATUS_PILL = {
  running: '<span class="pill violet live"><span class="d"></span>running</span>',
  succeeded: '<span class="pill green"><span class="d"></span>succeeded</span>',
  failed: '<span class="pill red"><span class="d"></span>failed</span>',
  cancelled: '<span class="pill"><span class="d"></span>cancelled</span>',
};
export function attachConsole(root, jobId, { title, onDone, onLine } = {}) {
  const body = $("[data-body]", root), status = $("[data-status]", root), cancel = $("[data-cancel]", root);
  if (title) $("[data-title]", root).textContent = title;
  body.innerHTML = "";
  let since = 0, stopped = false, all = [];
  $("[data-copylog]", root).onclick = () => copyText(all.join("\n"));
  cancel.style.display = "";
  cancel.onclick = () => api(`/api/jobs/${jobId}/cancel`, { method: "POST" }).catch(toastErr);
  const tick = async () => {
    if (stopped || !document.body.contains(root)) return;
    try {
      const r = await api(`/api/jobs/${jobId}/logs?since=${since}`);
      if (r.lines.length) {
        const stick = body.scrollHeight - body.scrollTop - body.clientHeight < 40;
        const frag = document.createDocumentFragment();
        for (const l of r.lines) {
          onLine?.(l);
          if (l.startsWith("PROGRESS ")) continue;  // machine-readable progress for charts, not for people
          all.push(l);
          const div = document.createElement("div");
          const c = classify(l);
          if (c) div.className = c;
          div.textContent = l;
          frag.appendChild(div);
        }
        body.appendChild(frag);
        if (stick) body.scrollTop = body.scrollHeight;
      }
      since = r.next;
      status.innerHTML = STATUS_PILL[r.status] || "";
      if (r.status !== "running") {
        cancel.style.display = "none";
        const ai = $("[data-askai]", root);
        if (ai && r.status === "failed") {
          ai.style.display = "";
          ai.onclick = () => askAI({ kind: "job", id: jobId, title: $("[data-title]", root)?.textContent || "this job" });
        }
        onDone?.(r.status); return;
      }
    } catch (e) { status.innerHTML = STATUS_PILL.failed; return; }
    setTimeout(tick, 600);
  };
  tick();
  return () => { stopped = true; };
}
