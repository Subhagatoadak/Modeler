import {
  api, TOKEN, $, $$, esc, icon, toast, toastErr, openModal, confirmModal, openDrawer, bindPicker, pickPath, copyText,
  fmtBytes, fmtGB, fmtNum, fmtDur, ago, money, md, wireMarkdown, consoleHTML, attachConsole, askAI,
} from "./core.js";
import { renderDesigner } from "./pipeline.js";
import { initHelper } from "./helper.js";
import { renderData } from "./data.js";
import { renderTrain } from "./train.js";

// ======================================================================= state
const S = { system: null, settings: null, library: [], handoff: null, timers: [], cleanups: [] };
const every = (ms, fn) => { const id = setInterval(fn, ms); S.timers.push(id); return id; };
const go = (view, handoff = null) => { S.handoff = handoff; location.hash = `#/${view}`; };
const take = () => { const h = S.handoff; S.handoff = null; return h; };

async function loadLibrary() {
  try { S.library = await api("/api/library"); } catch { S.library = []; }
  return S.library;
}

const NAV = [
  { group: "Workspace" },
  { id: "home", label: "Home", icon: "home", sub: "Overview of your machine and work" },
  { id: "discover", label: "Discover", icon: "search", sub: "Search Hugging Face and pick files" },
  { id: "downloads", label: "Downloads", icon: "download", sub: "Pause, resume - survives offline and restarts" },
  { id: "library", label: "Library", icon: "library", sub: "Models on this machine" },
  { group: "Intelligence" },
  { id: "analyze", label: "Analyze & Plan", icon: "chart", sub: "Gemini analysis · capacity planning · RunPod sizing" },
  { id: "assistant", label: "Code Assistant", icon: "code", sub: "Claude Code / Codex / Gemini CLI edit model code in place" },
  { group: "Data & Training" },
  { id: "data", label: "Data Studio", icon: "database", sub: "Datasets · knowledge curation · synthetic data · data-generation code" },
  { id: "train", label: "Train", icon: "brain", sub: "Fine-tune (SFT · DPO · pre-training) and neural-network heads - here or on RunPod" },
  { group: "Build & Ship" },
  { id: "quantize", label: "Quantize", icon: "layers", sub: "MLX · GGUF · GPTQ · AWQ · FP8 · NF4" },
  { id: "designer", label: "Distill Designer", icon: "flow", sub: "Design a knowledge-distillation pipeline visually" },
  { id: "deploy", label: "Deploy", icon: "rocket", sub: "One-click local servers and RunPod GPU pods" },
  { id: "playground", label: "Playground", icon: "chat", sub: "One-click inference against any endpoint" },
  { group: "" },
  { id: "settings", label: "Settings", icon: "settings", sub: "Keys, folders, tools and updates" },
];

// A deployment needs help when it failed, or a pod is still not up long after launch.
function needsHelp(e) {
  if (e.status === "error" || (e.replicas || []).some((m) => m.status === "error")) return true;
  const mins = (Date.now() / 1000 - (e.created || 0)) / 60;
  return e.status === "starting" && mins > (e.kind === "local" ? 5 : 25);
}

// ======================================================================= theme
// Each section has its own colour pair (RGB triples) in the "vivid" palette.
const SECTION = {
  home: ["124,58,237", "236,72,153"], discover: ["2,132,199", "6,182,212"], downloads: ["37,99,235", "14,165,233"],
  library: ["5,150,105", "20,184,166"], analyze: ["217,119,6", "234,88,12"], assistant: ["219,39,119", "147,51,234"],
  quantize: ["234,88,12", "225,29,72"], designer: ["147,51,234", "79,70,229"], deploy: ["225,29,72", "249,115,22"],
  playground: ["13,148,136", "101,163,13"], data: ["8,145,178", "79,70,229"], train: ["192,38,211", "234,88,12"], settings: ["71,85,105", "99,102,241"],
};
const PALETTES = {
  vivid: { label: "Vivid", hint: "a colour per section" }, aurora: { label: "Aurora", c: ["124,58,237", "6,182,212"] },
  sunset: { label: "Sunset", c: ["234,88,12", "219,39,119"] }, ocean: { label: "Ocean", c: ["37,99,235", "13,148,136"] },
  forest: { label: "Forest", c: ["5,150,105", "101,163,13"] },
};
const darkMQ = matchMedia("(prefers-color-scheme: dark)");
function uiPrefs() {
  try { return { mode: "light", palette: "vivid", ...JSON.parse(localStorage.getItem("modeler-ui") || "{}") }; } catch { return { mode: "light", palette: "vivid" }; }
}
function applyTheme(page = S.page || "home") {
  const t = uiPrefs();
  const html = document.documentElement;
  html.dataset.mode = t.mode === "auto" ? (darkMQ.matches ? "dark" : "light") : t.mode;
  const [a1, a2] = PALETTES[t.palette]?.c || SECTION[page] || SECTION.home;
  html.style.setProperty("--a1", a1); html.style.setProperty("--a2", a2);
  $$("#nav a").forEach((a) => {
    const c = PALETTES[t.palette]?.c || SECTION[a.dataset.v] || SECTION.home;
    a.style.setProperty("--a1", c[0]); a.style.setProperty("--a2", c[1]);
  });
}
function setUiPrefs(patch, save = true) {
  const t = { ...uiPrefs(), ...patch };
  localStorage.setItem("modeler-ui", JSON.stringify(t));
  applyTheme();
  if (save) api("/api/settings", { method: "POST", body: { ui_mode: t.mode, ui_palette: t.palette } }).catch(() => {});
}
darkMQ.addEventListener?.("change", () => applyTheme());

// ======================================================================= shared bits
function statusPill(status) {
  const map = {
    downloading: ["violet live", "downloading"], queued: ["", "queued"], paused: ["", "paused"],
    waiting_network: ["amber live", "waiting for network"], verifying: ["cyan live", "verifying"],
    completed: ["green", "completed"], error: ["red", "error"], cancelled: ["", "cancelled"],
    ready: ["green", "ready"], starting: ["amber live", "starting"], stopped: ["", "stopped"],
  };
  const [cls, label] = map[status] || ["", status];
  return `<span class="pill ${cls}"><span class="d"></span>${esc(label)}</span>`;
}
const fmtBadge = (f) => `<span class="pill ${{ gguf: "cyan", mlx: "violet", safetensors: "green" }[f] || ""}">${esc(f)}</span>`;

function modelSourceHTML(id, { allowRepo = true, label = "Model" } = {}) {
  const opts = S.library.map((m) => `<option value="${esc(m.path)}">${esc(m.name)} · ${fmtBytes(m.size)}</option>`).join("");
  return `<label class="field">${esc(label)}
    <div class="input-group">
      <select id="${id}-sel" class="grow">
        ${allowRepo ? '<option value="__repo">Hugging Face repo…</option>' : ""}
        ${opts}<option value="__other">Other folder or file…</option>
      </select>
    </div>
    <div class="input-group" id="${id}-repo-row" style="display:none">
      <input id="${id}-repo" placeholder="org/model  or  https://huggingface.co/org/model">
    </div>
    <div class="input-group" id="${id}-path-row" style="display:none">
      <input id="${id}-path" placeholder="/path/to/model">
      <button class="btn" id="${id}-pick">${icon("folder")}</button>
    </div></label>`;
}
function wireModelSource(root, id, preset) {
  const sel = $(`#${id}-sel`, root);
  const update = () => {
    $(`#${id}-repo-row`, root).style.display = sel.value === "__repo" ? "" : "none";
    $(`#${id}-path-row`, root).style.display = sel.value === "__other" ? "" : "none";
  };
  sel.onchange = update;
  bindPicker($(`#${id}-pick`, root), $(`#${id}-path`, root), "folder");
  if (preset?.path) {
    if ([...sel.options].some((o) => o.value === preset.path)) sel.value = preset.path;
    else { sel.value = "__other"; $(`#${id}-path`, root).value = preset.path; }
  } else if (preset?.repo && $(`#${id}-repo`, root)) {
    sel.value = "__repo"; $(`#${id}-repo`, root).value = preset.repo;
  } else if (S.library.length) {
    sel.value = S.library[0].path;
  }
  update();
}
function readModelSource(root, id) {
  const v = $(`#${id}-sel`, root).value;
  if (v === "__repo") { const r = $(`#${id}-repo`, root).value.trim(); return r ? { repo: r } : null; }
  if (v === "__other") { const p = $(`#${id}-path`, root).value.trim(); return p ? { path: p } : null; }
  return v ? { path: v } : null;
}

function empty(ic, title, text, action = "") {
  return `<div class="empty"><div class="big">${icon(ic)}</div><h3 style="margin:0 0 6px;color:var(--text)">${esc(title)}</h3><div>${text}</div>${action ? `<div class="mt">${action}</div>` : ""}</div>`;
}

// ======================================================================= HOME
async function viewHome(root) {
  const [sys, downloads, endpoints] = await Promise.all([api("/api/system"), api("/api/downloads"), api("/api/endpoints")]);
  await loadLibrary();
  const acc = sys.accelerator || {};
  const active = downloads.filter((d) => ["downloading", "waiting_network", "verifying", "queued"].includes(d.status));
  const hour = new Date().getHours();
  const greet = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
  root.innerHTML = `
    <div class="hero">
      <div class="orb"></div>
      <h2>${greet}. <span class="gradient-text">Let's ship a model.</span></h2>
      <p>Download from Hugging Face or any link, let Gemini size it for your ${esc(acc.name || "machine")}, quantize or distill it,
      then serve it locally or on a RunPod GPU, all from one place.</p>
      <div class="row wrap">
        <button class="btn primary lg" data-go="discover">${icon("search")} Find a model</button>
        <button class="btn lg" id="pasteLink">${icon("link")} Paste a download link</button>
        <button class="btn lg" data-go="analyze">${icon("sparkles")} Plan capacity</button>
      </div>
    </div>

    <div class="grid g4 mt">
      <div class="card stat"><div class="k">${icon("cpu")} Machine</div><div class="v">${esc((sys.cpu || "").replace("Apple ", ""))}</div>
        <div class="s">${esc(acc.name || "")}</div></div>
      <div class="card stat"><div class="k">${icon("gauge")} Model memory</div><div class="v">${acc.usable_gb ?? "—"}<small>GB usable</small></div>
        <div class="s">${sys.ram_gb} GB total · ${sys.ram_available_gb} GB free now</div></div>
      <div class="card stat"><div class="k">${icon("disk")} Disk free</div><div class="v">${sys.disk ? sys.disk.free_gb.toFixed(0) : "—"}<small>GB</small></div>
        <div class="s ellipsis">${esc(sys.disk?.path || "")}</div></div>
      <div class="card stat"><div class="k">${icon("bolt")} Activity</div><div class="v">${active.length}<small>downloads</small></div>
        <div class="s">${endpoints.filter((e) => e.status === "ready").length} endpoints live · ${S.library.length} local models</div></div>
    </div>

    <div class="section-title">Quick actions</div>
    <div class="grid g4">
      ${[
        ["discover", "search", "", "Download from Hugging Face", "Search, choose exact files (e.g. one GGUF quant), resumable."],
        ["analyze", "sparkles", "cyan", "Will it run here?", "Gemini reads the code and tells you exactly what to change."],
        ["assistant", "code", "pink", "Edit with Claude / Codex / Gemini", "Let a coding agent apply the changes for you."],
        ["deploy", "rocket", "green", "One-click deploy", "MLX / llama.cpp / vLLM locally, or vLLM on RunPod."],
        ["quantize", "layers", "amber", "Quantize", "Shrink models to fit: MLX 4-bit, GGUF Q4_K_M, AWQ, FP8…"],
        ["designer", "flow", "", "Distillation designer", "Drag teacher → student pipelines, compile to code."],
        ["playground", "chat", "cyan", "Playground", "Chat with any endpoint, see tokens/sec live."],
        ["settings", "settings", "pink", "Keys & tools", "HF, Gemini and RunPod keys; updates folder."],
      ].map(([v, ic, c, t, d]) => `<div class="card hover action-card" data-go="${v}"><div class="ic ${c}">${icon(ic)}</div><h3>${t}</h3><div class="desc" style="margin:0">${d}</div></div>`).join("")}
    </div>

    <div class="grid g2 mt">
      <div class="card"><div class="row between"><h3>Recent downloads</h3><button class="btn sm ghost" data-go="downloads">View all</button></div>
        <div class="col mt-s">${downloads.slice(0, 5).map((d) => {
          const pct = d.total ? (100 * d.downloaded) / d.total : 0;
          return `<div><div class="row between small"><span class="ellipsis grow">${esc(d.name)}</span>${statusPill(d.status)}</div>
          <div class="progress thin mt-s ${d.status === "completed" ? "done" : d.status === "downloading" ? "active" : ""}"><i style="width:${pct}%"></i></div></div>`;
        }).join("") || '<div class="muted small">No downloads yet.</div>'}</div></div>
      <div class="card"><div class="row between"><h3>Tools on this machine</h3><button class="btn sm ghost" data-go="settings">Configure</button></div>
        <div class="chips mt-s">${Object.entries(sys.tools).map(([t, ok]) => `<span class="pill ${ok ? "green" : ""}">${ok ? icon("check") : ""}${esc(t)}</span>`).join("")}</div>
        <div class="muted small mt">Missing tools are installed on demand where possible (MLX, vLLM via <span class="kbd">uvx</span>; llama.cpp converter via git).</div></div>
    </div>`;
  $$("[data-go]", root).forEach((b) => (b.onclick = () => go(b.dataset.go)));
  $("#pasteLink", root).onclick = () => openUrlDownload();
}

// ======================================================================= DISCOVER
async function viewDiscover(root) {
  root.innerHTML = `
    <div class="search">${icon("search")}<input id="q" placeholder="Search models - e.g. qwen 2.5 instruct, llama gguf, whisper…  or paste org/name" autofocus></div>
    <div class="row between mt-s wrap">
      <div class="chips" id="filters">
        ${[["", "All"], ["text-generation", "Text generation"], ["gguf", "GGUF"], ["mlx", "MLX"], ["text-to-image", "Image"], ["automatic-speech-recognition", "Speech"], ["feature-extraction", "Embeddings"]]
          .map(([v, l], i) => `<button class="chip ${i === 0 ? "on" : ""}" data-f="${v}">${l}</button>`).join("")}
      </div>
      <button class="btn sm" id="openRepo">${icon("external")} Open repo id</button>
    </div>
    <div class="grid auto mt" id="results"></div>`;
  let filter = "", timer;
  const run = async () => {
    const q = $("#q", root).value.trim();
    const box = $("#results", root);
    box.innerHTML = Array.from({ length: 8 }, () => '<div class="skeleton" style="height:140px"></div>').join("");
    try {
      const items = await api(`/api/hf/search?q=${encodeURIComponent(q)}&filter=${encodeURIComponent(filter)}`);
      box.innerHTML = items.map((m) => {
        const [org, name] = m.id.includes("/") ? m.id.split("/") : ["", m.id];
        return `<div class="card hover model-card" data-id="${esc(m.id)}">
          <div><div class="org">${esc(org)}</div><div class="name">${esc(name)}</div></div>
          <div class="chips">${m.pipeline_tag ? `<span class="pill violet">${esc(m.pipeline_tag)}</span>` : ""}
            ${m.tags.includes("gguf") ? '<span class="pill cyan">gguf</span>' : ""}${m.library === "mlx" ? '<span class="pill violet">mlx</span>' : ""}
            ${m.gated ? `<span class="pill amber">${icon("lock")}gated</span>` : ""}</div>
          <div class="meta"><span>${icon("download")}${fmtNum(m.downloads)}</span><span>${icon("heart")}${fmtNum(m.likes)}</span><span>${esc(ago(m.updated))}</span></div>
        </div>`;
      }).join("") || `<div style="grid-column:1/-1">${empty("search", "No models found", "Try a different search.")}</div>`;
      $$(".model-card", box).forEach((c) => (c.onclick = () => openModelDrawer(c.dataset.id)));
    } catch (e) {
      box.innerHTML = `<div style="grid-column:1/-1">${empty("wifi", "Can't reach Hugging Face", esc(e.message))}</div>`;
    }
  };
  $("#q", root).oninput = () => { clearTimeout(timer); timer = setTimeout(run, 350); };
  $("#q", root).onkeydown = (e) => { if (e.key === "Enter" && /\//.test(e.target.value) && !/\s/.test(e.target.value.trim())) openModelDrawer(e.target.value.trim()); };
  $$("#filters .chip", root).forEach((c) => (c.onclick = () => {
    $$("#filters .chip", root).forEach((x) => x.classList.remove("on")); c.classList.add("on"); filter = c.dataset.f; run();
  }));
  $("#openRepo", root).onclick = () => { const v = $("#q", root).value.trim(); if (v) openModelDrawer(v); else toast("Type a repo id like Qwen/Qwen2.5-0.5B-Instruct"); };
  const h = take();
  if (h?.repo) openModelDrawer(h.repo);
  run();
}

function fileKind(p) {
  if (/\.gguf$/i.test(p)) return "gguf";
  if (/\.safetensors$/i.test(p)) return "safetensors";
  if (/\.(bin|pt|pth)$/i.test(p)) return "pytorch";
  if (/\.onnx(_data)?$/i.test(p) || p.startsWith("onnx/")) return "onnx";
  if (/\.(json|txt|model|jinja|tiktoken|py|md)$/i.test(p)) return "config";
  return "other";
}

async function openModelDrawer(repo) {
  const { el, close } = openDrawer(`<div class="row"><div class="spinner"></div><span class="muted">Loading ${esc(repo)}…</span></div>`);
  let info;
  try { info = await api(`/api/hf/model?repo=${encodeURIComponent(repo)}`); }
  catch (e) { el.innerHTML = `<button class="btn sm ghost" data-close>${icon("x")}</button>${empty("lock", "Couldn't open repo", esc(e.message))}`; $("[data-close]", el).onclick = close; return; }
  const settings = S.settings || (S.settings = await api("/api/settings"));
  const files = info.files;
  const total = (sel) => files.filter((f) => sel.has(f.path)).reduce((a, f) => a + (f.size || 0), 0);
  const ggufs = files.filter((f) => fileKind(f.path) === "gguf");
  const presetSel = () => {
    const s = new Set();
    const hasST = files.some((f) => fileKind(f.path) === "safetensors");
    files.forEach((f) => {
      const k = fileKind(f.path);
      if (k === "config" || (hasST ? k === "safetensors" : k === "pytorch")) s.add(f.path);
    });
    if (!hasST && ggufs.length) {
      const pick = ggufs.find((f) => /q4_k_m/i.test(f.path)) || ggufs[0];
      s.add(pick.path);
    }
    return s;
  };
  let sel = presetSel();
  const name = info.id.split("/").pop();
  el.innerHTML = `
    <div class="row between"><div><div class="dim small">${esc(info.id.split("/")[0])}</div><h2>${esc(name)}</h2></div>
      <button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="chips mt-s">
      ${info.pipeline_tag ? `<span class="pill violet">${esc(info.pipeline_tag)}</span>` : ""}
      ${info.params ? `<span class="pill cyan">${(info.params / 1e9).toFixed(info.params > 1e10 ? 0 : 1)}B params</span>` : ""}
      ${info.license ? `<span class="pill">${esc(info.license)}</span>` : ""}
      ${info.gated ? `<span class="pill amber">${icon("lock")} gated - accept license on HF</span>` : ""}
      <span class="pill">${icon("download")} ${fmtNum(info.downloads)}</span><span class="pill">${icon("heart")} ${fmtNum(info.likes)}</span>
    </div>
    <div class="row wrap mt">
      <button class="btn sm" id="dAnalyze">${icon("sparkles")} Will it run on my machine?</button>
      <button class="btn sm" id="dPlan">${icon("chart")} Plan capacity</button>
      <button class="btn sm" id="dRunpod">${icon("cloud")} Deploy on RunPod</button>
      <a class="btn sm ghost" href="https://huggingface.co/${esc(info.id)}" target="_blank">${icon("external")} huggingface.co</a>
    </div>
    <div class="section-title">Will it work here?</div>
    <div id="dInsight"></div>
    <div class="section-title">Files</div>
    <div class="chips" id="presets">
      <button class="chip" data-p="rec">Recommended</button><button class="chip" data-p="all">Everything</button>
      <button class="chip" data-p="none">None</button>
      ${ggufs.length ? '<button class="chip" data-p="cfg">Configs only</button>' : ""}
    </div>
    <div class="table-wrap file-table mt-s"><table><thead><tr><th></th><th>File</th><th>Type</th><th style="text-align:right">Size</th></tr></thead>
    <tbody>${files.map((f) => `<tr><td><input type="checkbox" data-f="${esc(f.path)}"></td><td class="mono">${esc(f.path)}</td><td>${fmtBadge(fileKind(f.path))}</td><td style="text-align:right" class="muted">${fmtBytes(f.size)}</td></tr>`).join("")}</tbody></table></div>
    <div class="section-title">Save to</div>
    <div class="input-group"><input id="dDest" value="${esc((settings.download_dir || "~/Models").replace(/\/$/, "") + "/" + name)}"><button class="btn" id="dPick">${icon("folder")} Choose…</button></div>
    <div class="row between mt">
      <div class="muted"><b id="selCount" style="color:var(--text)"></b> selected · <b id="selSize" style="color:var(--text)"></b></div>
      <button class="btn primary lg" id="dGo">${icon("download")} Download</button>
    </div>`;
  const sync = () => {
    $$("[data-f]", el).forEach((c) => (c.checked = sel.has(c.dataset.f)));
    $("#selCount", el).textContent = `${sel.size} file${sel.size === 1 ? "" : "s"}`;
    $("#selSize", el).textContent = fmtBytes(total(sel));
  };
  $$("[data-f]", el).forEach((c) => (c.onchange = () => { c.checked ? sel.add(c.dataset.f) : sel.delete(c.dataset.f); sync(); }));
  $$("#presets .chip", el).forEach((c) => (c.onclick = () => {
    const p = c.dataset.p;
    sel = p === "rec" ? presetSel() : p === "all" ? new Set(files.map((f) => f.path)) : p === "none" ? new Set()
      : new Set(files.filter((f) => fileKind(f.path) === "config").map((f) => f.path));
    sync();
  }));
  $("[data-close]", el).onclick = close;
  bindPicker($("#dPick", el), $("#dDest", el));
  $("#dAnalyze", el).onclick = () => { close(); go("analyze", { tab: "run", repo: info.id }); };
  $("#dPlan", el).onclick = () => { close(); go("analyze", { tab: "capacity", repo: info.id }); };
  $("#dRunpod", el).onclick = () => { close(); go("deploy", { runpodRepo: info.id }); };
  mountInsight($("#dInsight", el), { repo: info.id });
  $("#dGo", el).onclick = async () => {
    if (!sel.size) return toast("Select at least one file");
    try {
      await api("/api/downloads", { method: "POST", body: { source: "hf", repo: info.id, files: [...sel], dest_dir_exact: $("#dDest", el).value.trim() } });
      toast(`Downloading ${name} (${fmtBytes(total(sel))})`, "ok");
      close(); go("downloads");
    } catch (e) { toastErr(e); }
  };
  sync();
}

function openUrlDownload() {
  const dir = S.settings?.download_dir || "~/Models";
  const { el, close } = openModal(`
    <h2>Download from links</h2><div class="muted">Paste one or more direct download URLs (one per line). Downloads resume automatically after network drops.</div>
    <label class="field mt">URLs<textarea id="uUrls" rows="5" placeholder="https://example.com/model.gguf"></textarea></label>
    <label class="field mt-s">Save to<div class="input-group"><input id="uDest" value="${esc(dir)}"><button class="btn" id="uPick">${icon("folder")}</button></div></label>
    <div class="row mt" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="uGo">${icon("download")} Start download</button></div>`);
  bindPicker($("#uPick", el), $("#uDest", el));
  $("#uGo", el).onclick = async () => {
    const urls = $("#uUrls", el).value.split(/\s+/).filter(Boolean);
    if (!urls.length) return toast("Paste at least one URL");
    try {
      await api("/api/downloads", { method: "POST", body: { source: "url", urls, dest_dir: $("#uDest", el).value.trim() } });
      toast(`Started ${urls.length} download${urls.length > 1 ? "s" : ""}`, "ok"); close(); go("downloads");
    } catch (e) { toastErr(e); }
  };
}

// ======================================================================= DOWNLOADS
async function viewDownloads(root, ctx) {
  ctx.actions(`<button class="btn" id="addUrl">${icon("link")} Add links</button><button class="btn primary" id="addHF">${icon("search")} From Hugging Face</button>`);
  $("#addUrl").onclick = openUrlDownload;
  $("#addHF").onclick = () => go("discover");
  root.innerHTML = `<div id="dlNet"></div><div class="col" id="dlList" style="gap:14px"></div>`;
  const open = new Set();
  const render = async () => {
    let jobs;
    try { jobs = await api("/api/downloads"); } catch { return; }
    const waiting = jobs.some((j) => j.status === "waiting_network");
    $("#dlNet", root).innerHTML = waiting
      ? `<div class="card mb" style="border-color:rgba(245,158,11,.45);background:rgba(245,158,11,.08)"><div class="row">${icon("wifi")}<div><b>Connection lost.</b> <span class="muted">Downloads are parked and will resume automatically when the network is back. Partial files are kept.</span></div></div></div>` : "";
    const list = $("#dlList", root);
    if (!jobs.length) { list.innerHTML = empty("download", "No downloads yet", "Find a model in Discover, or paste a direct link.", `<button class="btn primary" id="e1">${icon("search")} Discover models</button>`); $("#e1", list)?.addEventListener("click", () => go("discover")); return; }
    list.innerHTML = jobs.map((j) => {
      const pct = j.total ? (100 * j.downloaded) / j.total : 0;
      const cls = { downloading: "active", completed: "done", error: "err", waiting_network: "waiting", paused: "paused", cancelled: "paused" }[j.status] || "";
      const running = ["downloading", "waiting_network", "verifying", "queued"].includes(j.status);
      const retry = j.retry_at ? Math.max(0, j.retry_at - Date.now() / 1000) : null;
      return `<div class="card dl ${open.has(j.id) ? "open" : ""}" data-id="${j.id}">
        <div class="ic">${icon(j.source === "hf" ? "cube" : "link")}</div>
        <div class="grow">
          <div class="row between"><div class="title ellipsis">${esc(j.name)}</div>${statusPill(j.status)}</div>
          <div class="progress mt-s ${cls}"><i style="width:${pct.toFixed(2)}%"></i></div>
          <div class="stats">
            <span><b>${pct.toFixed(1)}%</b></span>
            <span><b>${fmtBytes(j.downloaded)}</b> / ${j.total_known ? fmtBytes(j.total) : "?"}</span>
            ${j.status === "downloading" ? `<span>${icon("bolt", "")}<b>${fmtBytes(j.speed)}/s</b></span><span>ETA <b>${fmtDur(j.eta)}</b></span>` : ""}
            <span>${j.files_done}/${j.files.length} files</span>
            ${retry != null ? `<span style="color:var(--amber)">retrying in ${Math.ceil(retry)}s</span>` : ""}
            ${j.error && j.status !== "completed" ? `<span style="color:${j.status === "error" ? "var(--red)" : "var(--dim)"}" class="ellipsis">${esc(j.error)}</span>` : ""}
          </div>
        </div>
        <div class="row">
          ${running ? `<button class="btn icon" data-a="pause" title="Pause">${icon("pause")}</button>` : ""}
          ${j.status === "error" ? `<button class="btn sm ai" data-a="ai">${icon("sparkles")} Fix with AI</button>` : ""}
          ${["paused", "error", "cancelled"].includes(j.status) ? `<button class="btn icon" data-a="resume" title="Resume">${icon("play")}</button>` : ""}
          ${running || j.status === "paused" ? `<button class="btn icon danger" data-a="cancel" title="Cancel">${icon("x")}</button>` : ""}
          ${j.status === "completed" ? `<button class="btn sm" data-a="use">${icon("sparkles")} Use</button>` : ""}
          <button class="btn icon ghost" data-a="reveal" title="Show in folder">${icon("folder")}</button>
          <button class="btn icon ghost" data-a="files" title="Files">${icon("file")}</button>
          <button class="btn icon ghost danger" data-a="remove" title="Remove">${icon("trash")}</button>
        </div>
        <div class="dl-files">${j.files.map((f) => {
          const fp = f.size ? (100 * f.downloaded) / f.size : f.status === "done" ? 100 : 0;
          return `<div class="dl-file"><span class="mono ellipsis">${esc(f.rel_path)}</span>
            <div class="progress thin ${f.status === "done" ? "done" : f.status === "error" ? "err" : ""}"><i style="width:${fp}%"></i></div>
            <span style="text-align:right">${f.status === "error" ? `<span style="color:var(--red)">${esc(f.error || "error")}</span>` : f.reused ? '<span class="pill green" title="Linked from your Hugging Face cache - no download needed">from HF cache</span>' : `${f.segments ? `<span class="dim">${f.segments.length} connections · </span>` : ""}${fmtBytes(f.size)}`}</span></div>`;
        }).join("")}</div>
      </div>`;
    }).join("");
    $$(".dl", list).forEach((card) => {
      const id = card.dataset.id, job = jobs.find((x) => x.id === id);
      $$("[data-a]", card).forEach((b) => (b.onclick = async () => {
        const a = b.dataset.a;
        try {
          if (a === "files") { open.has(id) ? open.delete(id) : open.add(id); card.classList.toggle("open"); return; }
          if (a === "ai") return askAI({ kind: "download", id, title: job.name, onFixed: render });
          if (a === "reveal") return api("/api/reveal", { method: "POST", body: { path: job.dest_dir } });
          if (a === "use") return openUseMenu({ path: job.dest_dir, repo: job.repo, name: job.name });
          if (a === "remove") {
            const del = job.status === "completed" ? false : true;
            if (!(await confirmModal("Remove download?", `Removes <b>${esc(job.name)}</b> from the list${del ? " and deletes its partial files" : ". Downloaded files are kept"}.`, "Remove", true))) return;
            await api(`/api/downloads/${id}?delete_files=false`, { method: "DELETE" });
          } else await api(`/api/downloads/${id}/${a}`, { method: "POST" });
          render();
        } catch (e) { toastErr(e); }
      }));
    });
  };
  await render();
  every(1000, render);
}

// ======================================================================= MODEL INSIGHT (will it work? how to use it?)
const ENGINE_LABEL = { mlx: "MLX", llamacpp: "llama.cpp", ollama: "Ollama", vllm: "vLLM", tasks: "Task server", runpod: "RunPod" };
const TASK_TONE = { chat: "green", embeddings: "cyan", reranker: "cyan", classifier: "amber", seq2seq: "violet", "vision-chat": "pink", speech: "violet", "image-gen": "red", unknown: "" };
const CHAT_TASKS = new Set(["chat", "seq2seq", "vision-chat", "classifier"]);
const TRY_ROUTE = { embeddings: "embeddings", reranker: "rerank", classifier: "classify" };
const verdictMark = (ok) => `<span class="iv ${ok === true ? "ok" : ok === false ? "no" : "maybe"}">${ok === true ? "✔" : ok === false ? "✖" : "?"}</span>`;
const num1 = (v) => (typeof v === "number" ? v.toFixed(1) : v ?? "?");

function insightHTML(info, { useLabel } = {}) {
  const rec = info.recommended;
  const rank = (v) => (v.ok === true ? 0 : v.ok == null ? 1 : 2);
  const engines = Object.entries(info.engines || {}).sort(([, a], [, b]) => rank(a) - rank(b));
  const fit = info.fit;
  const fitLine = fit ? (fit.fits
    ? `<span class="pill green">fits in memory</span> <span class="small muted">best as <b>${esc(fit.precision || "")}</b> · ~${num1(fit.need_gb)} GB of ${num1(fit.usable_gb)} GB usable${fit.tps ? ` · ~${Math.round(fit.tps)} tok/s` : ""}</span>`
    : `<span class="pill red">too big for this machine</span> <span class="small muted">${esc(fit.verdict || "Quantize it or deploy on RunPod.")}</span>`) : "";
  return `<div class="insight">
    <div class="row between wrap" style="gap:8px">
      <div class="row wrap" style="gap:6px"><span class="pill ${TASK_TONE[info.task] || ""}">${esc(info.task_label || info.task)}</span>
        ${info.model_type ? `<span class="pill mono">${esc(info.model_type)}</span>` : ""}
        ${(info.formats || []).map(fmtBadge).join("")}</div>
      ${rec ? `<div class="row wrap" style="gap:8px"><span class="small muted">Best engine</span><span class="pill green">${esc(ENGINE_LABEL[rec] || rec)}</span>
        ${useLabel ? `<button class="btn sm primary" data-ins-use="${esc(rec)}">${icon("rocket")} ${esc(useLabel)}</button>` : ""}</div>`
        : `<span class="pill red">no engine can run it here</span>`}
    </div>
    ${fitLine ? `<div class="mt-s">${fitLine}</div>` : ""}
    <div class="ins-engines mt-s">${engines.map(([k, v]) => `<div class="ins-eng ${v.ok === true ? "ok" : v.ok === false ? "no" : "maybe"}">${verdictMark(v.ok)}<b>${esc(ENGINE_LABEL[k] || k)}</b><span class="small muted">${esc(v.why)}</span></div>`).join("")}</div>
    ${info.usage ? `<div class="small mt-s">Once running, call it with <code>${esc(info.usage)}</code>${CHAT_TASKS.has(info.task) ? " - the Playground works too." : " - or use the <b>Try</b> button on its endpoint card."}</div>` : ""}
    ${(info.tips || []).length ? `<ul class="ins-tips">${info.tips.map((t) => `<li>${md(t).replace(/^\s*<p>|<\/p>\s*$/g, "")}</li>`).join("")}</ul>` : ""}
    <div class="ins-ai mt-s"><div class="row between"><b class="small">${icon("sparkles")} AI tips</b><button class="btn sm ghost" data-ins-refresh title="Ask again">${icon("refresh")}</button></div><div data-ins-ai class="mt-s"></div></div>
  </div>`;
}

/** Render the rule-based verdict for a model, then fill in AI tips (cached on the server). src = {path} or {repo}. */
async function mountInsight(box, src, { useLabel, onUse, onInfo, aiTips = true } = {}) {
  box.innerHTML = `<div class="row small muted"><span class="spinner"></span> Checking what this model is and which engines can run it…</div>`;
  let info;
  try { info = await api("/api/model/insight", { method: "POST", body: src }); }
  catch (e) { if (box.isConnected) box.innerHTML = `<div class="small muted">Couldn't inspect this model: ${esc(e.message)}</div>`; return null; }
  if (!box.isConnected) return info;
  box.innerHTML = insightHTML(info, { useLabel });
  onInfo?.(info);
  $$("[data-ins-use]", box).forEach((b) => (b.onclick = () => onUse?.(b.dataset.insUse, info)));
  const ai = $("[data-ins-ai]", box);
  const loadTips = async (refresh = false) => {
    ai.innerHTML = `<div class="row small muted"><span class="spinner"></span> Asking AI how to run and use it…</div>`;
    try {
      const t = await api("/api/model/tips", { method: "POST", body: { ...src, refresh } });
      if (!ai.isConnected) return;
      ai.innerHTML = `<div class="md small">${md(t.markdown)}</div><div class="dim small mt-s">${t.cached ? "Saved answer" : "Fresh answer"} · ${esc(String(t.provider || "").replace(/^endpoint:.*/, "your endpoint"))}</div>`;
      wireMarkdown(ai);
    } catch (e) {
      if (!ai.isConnected) return;
      ai.innerHTML = /Gemini API key|no AI provider|provider/i.test(e.message)
        ? `<div class="small muted">Add a Gemini API key in <a href="#/settings">Settings</a> (or start a chat model on Deploy) to get AI tips about using this model.</div>`
        : `<div class="small muted">${esc(e.message)}</div>`;
    }
  };
  $("[data-ins-refresh]", box).onclick = () => loadTips(true);
  if (aiTips) loadTips(); else ai.innerHTML = `<button class="btn sm ai" data-ins-ask>${icon("sparkles")} Ask AI how to use it</button>`;
  $("[data-ins-ask]", box)?.addEventListener("click", () => loadTips());
  return info;
}

function openInsight(m) {
  const { el, close } = openModal(`<div class="row between"><div style="min-width:0"><h2>${icon("sparkles")} Will it work?</h2><div class="muted small mono ellipsis">${esc(m.path || m.repo)}</div></div><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div id="insBox" class="mt"></div>`);
  mountInsight($("#insBox", el), m.path ? { path: m.path } : { repo: m.repo }, {
    useLabel: m.path ? "Run it" : null,
    onUse: (backend) => { close(); go("deploy", { path: m.path, backend }); },
  });
}

/** Try a non-chat endpoint: embeddings → similarity matrix, reranker → ranking, classifier → labels. */
function openTry(e) {
  const route = TRY_ROUTE[e.task];
  const form = {
    embeddings: `<label class="field">Sentences (one per line)<textarea id="tIn" rows="5">A cat sits on the mat.\nA kitten is resting on a rug.\nThe stock market fell today.</textarea></label>`,
    rerank: `<label class="field">Query<input id="tQ" value="How do I make pasta?"></label>
      <label class="field mt-s">Documents (one per line)<textarea id="tIn" rows="5">Boil water, add salt and cook the pasta for 9 minutes.\nThe Eiffel Tower is in Paris.\nDrain the pasta and toss it with sauce.</textarea></label>`,
    classify: `<label class="field">Texts (one per line)<textarea id="tIn" rows="5">I love this product!\nThis was a waste of money.</textarea></label>`,
  }[route];
  const { el } = openModal(`<div class="row between"><h2>${icon("bolt")} Try ${esc(e.name)}</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="muted small">${esc(e.task)} · <code>POST ${esc(e.base_url)}/${route}</code></div>
    <div class="mt">${form}</div>
    <div class="row mt" style="justify-content:flex-end"><button class="btn primary" id="tGo">${icon("send")} Run</button></div>
    <div id="tOut" class="mt"></div>`);
  $("#tGo", el).onclick = async () => {
    const lines = $("#tIn", el).value.split("\n").map((s) => s.trim()).filter(Boolean);
    if (!lines.length) return toast("Enter some text");
    const payload = route === "embeddings" ? { input: lines } : route === "rerank" ? { query: $("#tQ", el).value, documents: lines } : { input: lines };
    const out = $("#tOut", el);
    out.innerHTML = `<div class="row small muted"><span class="spinner"></span> Running…</div>`;
    const t0 = performance.now();
    try {
      const r = await api(`/api/endpoints/${e.id}/try`, { method: "POST", body: { route, payload } });
      const ms = Math.round(performance.now() - t0);
      if (route === "embeddings") {
        const vecs = (r.data || []).sort((a, b) => a.index - b.index).map((d) => d.embedding);
        const norm = vecs.map((v) => Math.hypot(...v) || 1);
        const cos = (i, j) => vecs[i].reduce((s, x, k) => s + x * vecs[j][k], 0) / (norm[i] * norm[j]);
        out.innerHTML = `<div class="small muted">${vecs.length} vectors × ${vecs[0]?.length || 0} dims · ${ms} ms. Cosine similarity (1 = same meaning):</div>
          <div class="table-wrap mt-s"><table><thead><tr><th></th>${lines.map((_, i) => `<th>#${i + 1}</th>`).join("")}</tr></thead><tbody>
          ${lines.map((l, i) => `<tr><td class="ellipsis" style="max-width:260px" title="${esc(l)}">#${i + 1} ${esc(l)}</td>${lines.map((_, j) => { const c = cos(i, j); return `<td style="background:rgba(var(--a1),${Math.max(0, c) * 0.35})">${c.toFixed(2)}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div>`;
      } else if (route === "rerank") {
        const res = (r.results || []).slice().sort((a, b) => b.relevance_score - a.relevance_score);
        out.innerHTML = `<div class="small muted">${ms} ms · most relevant first</div><div class="col mt-s" style="gap:6px">${res.map((x) => `<div class="row" style="gap:10px"><span class="pill ${x.relevance_score > 0.5 ? "green" : ""}">${x.relevance_score.toFixed(3)}</span><span class="small">${esc(lines[x.index] ?? "")}</span></div>`).join("")}</div>`;
      } else {
        const res = r.results || r.data || [];
        out.innerHTML = `<div class="small muted">${ms} ms</div><div class="col mt-s" style="gap:6px">${res.map((x, i) => { const top = Array.isArray(x) ? x[0] : x.labels?.[0] || x; return `<div class="row" style="gap:10px"><span class="pill violet">${esc(top.label ?? "?")}</span><span class="dim small">${top.score != null ? top.score.toFixed(3) : ""}</span><span class="small">${esc(lines[i] ?? "")}</span></div>`; }).join("")}</div>`;
      }
    } catch (err) { out.innerHTML = `<div class="small" style="color:var(--red)">${esc(err.message)}</div>`; }
  };
}

function openUseMenu(m) {
  const { el, close } = openModal(`
    <h2>${esc(m.name)}</h2><div class="muted mono small">${esc(m.path)}</div>
    <div class="grid g3 mt">
      ${[["insight", "sparkles", "green", "Will it work?", "Engines, tips, how to use it"], ["analyze", "chart", "", "Analyze", "Gemini: deep analysis"], ["assistant", "code", "pink", "Edit code", "Claude Code / Codex / Gemini"],
         ["quantize", "layers", "amber", "Quantize", "MLX / GGUF / AWQ…"], ["deploy", "rocket", "green", "Deploy", "Serve locally"],
         ["capacity", "chart", "cyan", "Plan capacity", "RunPod sizing"], ["quality", "gauge", "cyan", "Check quality", "Compare with the original"],
         ["reveal", "folder", "", "Show in folder", "Open in Finder"], ...(m.library ? [["trash", "trash", "red", "Move to Trash", "Frees " + fmtBytes(m.size)]] : [])]
        .map(([a, ic, c, t, d]) => `<div class="card hover action-card" data-u="${a}"><div class="ic ${c}">${icon(ic)}</div><h3>${t}</h3><div class="desc" style="margin:0">${d}</div></div>`).join("")}
    </div>`);
  $$("[data-u]", el).forEach((c) => (c.onclick = () => {
    const a = c.dataset.u; close();
    if (a === "reveal") return api("/api/reveal", { method: "POST", body: { path: m.path } });
    if (a === "quality") return openQualityCheck({ candidate: m.path });
    if (a === "insight") return openInsight(m);
    if (a === "trash") return trashModel(m, m.onChange);
    if (a === "analyze") return go("analyze", { tab: "run", path: m.path });
    if (a === "capacity") return go("analyze", { tab: "capacity", path: m.path });
    go(a, { path: m.path, repo: m.repo });
  }));
}

// ======================================================================= LIBRARY
async function viewLibrary(root, ctx) {
  ctx.actions(`<button class="btn" id="libRefresh">${icon("refresh")} Rescan</button>`);
  const render = async () => {
    root.innerHTML = `<div class="grid auto">${Array.from({ length: 6 }, () => '<div class="skeleton" style="height:150px"></div>').join("")}</div>`;
    const [items, disk] = await Promise.all([loadLibrary(), api("/api/library/disk").catch(() => null)]);
    if (!items.length) { root.innerHTML = empty("library", "Your library is empty", `Models downloaded to <span class="mono">${esc(S.settings?.download_dir || "")}</span> appear here.`); return; }
    const q = disk?.quality || {};
    const drives = (disk?.drives || []).map((d) => {
      const used = d.total - d.free, pctModels = (100 * d.models_bytes) / d.total, pctOther = (100 * (used - d.models_bytes)) / d.total;
      return `<div class="grow" style="min-width:260px"><div class="row between small"><span class="mono ellipsis dim">${esc(d.roots.join(", "))}</span><span><b>${fmtBytes(d.free)}</b> free of ${fmtBytes(d.total)}</span></div>
        <div class="membar mt-s" style="height:12px"><i style="width:${pctModels}%;background:#8b5cf6"></i><i style="width:${Math.max(0, pctOther)}%;background:var(--track2)"></i></div>
        <div class="legend"><span style="--c:#8b5cf6">Models ${fmtBytes(d.models_bytes)}</span><span style="--c:var(--track2)">Everything else ${fmtBytes(Math.max(0, used - d.models_bytes))}</span><span style="--c:var(--track)">Free ${fmtBytes(d.free)}</span></div></div>`;
    }).join("");
    root.innerHTML = `${disk ? `<div class="card mb"><div class="row between"><h3>${icon("disk")} Disk usage</h3><span class="muted small">${disk.count} models · ${fmtBytes(disk.models_bytes)}</span></div><div class="row mt-s" style="gap:28px;align-items:flex-start">${drives}</div></div>` : ""}
    <div class="grid auto">${items.map((m, i) => `
      <div class="card hover model-card" data-i="${i}">
        <div class="row between"><div class="name">${esc(m.name)}</div><div class="row" style="gap:6px">${q[m.path]?.score != null ? `<span class="pill ${q[m.path].score >= 97 ? "green" : q[m.path].score >= 90 ? "amber" : "red"}" title="Perplexity ${q[m.path].candidate_ppl?.toFixed(2)} vs ${q[m.path].baseline_ppl?.toFixed(2)} for the original">${q[m.path].score}% quality</span>` : ""}${m.partial ? '<span class="pill amber">partial</span>' : ""}<button class="btn icon ghost sm" data-trash="${i}" title="Move to Trash">${icon("trash")}</button></div></div>
        <div class="dim small mono ellipsis">${esc(m.path)}</div>
        <div class="chips">${m.formats.map(fmtBadge).join("")}${m.has_code ? '<span class="pill pink">custom code</span>' : ""}${m.repo ? `<span class="pill">${esc(m.repo)}</span>` : ""}</div>
        <div class="meta"><span>${icon("disk")}${fmtBytes(m.size)}</span>${m.gguf_files.length ? `<span>${m.gguf_files.length} gguf</span>` : ""}<span>${esc(ago(m.modified))}</span></div>
      </div>`).join("")}</div>`;
    $$(".model-card", root).forEach((c) => (c.onclick = () => openUseMenu({ ...items[+c.dataset.i], library: true, onChange: render })));
    $$("[data-trash]", root).forEach((b) => (b.onclick = (e) => { e.stopPropagation(); trashModel(items[+b.dataset.trash], render); }));
  };
  $("#libRefresh").onclick = render;
  await render();
}

async function trashModel(m, after) {
  const ok = await confirmModal("Move to Trash?", `<b>${esc(m.name)}</b> (${fmtBytes(m.size)}) moves to the Trash. You can restore it from there until you empty the Trash.<div class="mono small dim mt-s">${esc(m.path)}</div>`, "Move to Trash", true);
  if (!ok) return;
  try { await api("/api/library/trash", { method: "POST", body: { path: m.path } }); toast(`${m.name} moved to the Trash - ${fmtBytes(m.size)} freed`, "ok"); after?.(); }
  catch (e) { toastErr(e); }
}

function qualityVerdict(r) {
  if (r?.score == null) return "";
  const tone = r.score >= 97 ? "green" : r.score >= 90 ? "amber" : "red";
  const words = r.score >= 97 ? "practically lossless" : r.score >= 90 ? "small, usually acceptable loss" : "noticeable loss - try a higher-bit quant";
  return `<div class="row mt" style="gap:16px;align-items:center"><div class="stat"><div class="v" style="color:var(--${tone})">${r.score}%</div><div class="s">of the original's quality</div></div>
    <div class="small muted">Perplexity <b style="color:var(--text)">${r.candidate_ppl.toFixed(3)}</b> vs <b style="color:var(--text)">${r.baseline_ppl.toFixed(3)}</b> for the original (+${r.ppl_increase_pct}%). Lower is better. <span class="pill ${tone}">${words}</span></div></div>`;
}

async function openQualityCheck({ baseline = "", candidate = "" } = {}) {
  const lib = await loadLibrary();
  const extra = (sel) => (sel && !lib.some((m) => m.path === sel) ? `<option value="${esc(sel)}" selected>${esc(sel.split("/").pop())}</option>` : "");
  const opts = (sel) => `<option value="">Choose…</option>${extra(sel)}${lib.map((m) => `<option value="${esc(m.path)}" ${m.path === sel ? "selected" : ""}>${esc(m.name)} · ${m.formats.join("/")} · ${fmtBytes(m.size)}</option>`).join("")}`;
  const { el } = openModal(`<div class="row between"><h2>${icon("gauge")} Quality check</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="desc">Measures perplexity (how surprised the model is by a fixed English text) for the original and the new model. Same text, same method, so the difference shows what quantizing or distilling cost. Takes 1-10 minutes; the first run installs the tools.</div>
    <div class="grid g2 mt"><label class="field">Original model<select id="qcBase">${opts(baseline)}</select></label>
      <label class="field">New model (quantized / distilled)<select id="qcCand">${opts(candidate)}</select></label></div>
    <div class="row mt" style="justify-content:flex-end"><button class="btn primary" id="qcGo">${icon("gauge")} Run check</button></div>
    <div id="qcNotes"></div><div id="qcRes"></div><div id="qcCon" class="mt" style="display:none">${consoleHTML("Quality check")}</div>`);
  $("#qcGo", el).onclick = async () => {
    const b = $("#qcBase", el).value, c = $("#qcCand", el).value;
    if (!b || !c) return toast("Choose both models");
    if (b === c) return toast("Choose two different models");
    try {
      const r = await api("/api/quality", { method: "POST", body: { baseline: b, candidate: c } });
      $("#qcGo", el).disabled = true;
      $("#qcNotes", el).innerHTML = r.notes.map((n) => `<div class="pill amber mt-s">${esc(n)}</div>`).join("");
      $("#qcCon", el).style.display = "";
      $("#qcCon .console-body", el).style.height = "220px";
      attachConsole($("#qcCon", el), r.job.id, { title: r.job.title, onDone: async (st) => {
        $("#qcGo", el).disabled = false;
        const res = await api(`/api/quality/${r.job.id}`).catch(() => null);
        if (st === "succeeded" && res?.score != null) { $("#qcRes", el).innerHTML = qualityVerdict(res); toast(`Quality: ${res.score}% of the original`, "ok"); }
        else toast("Quality check failed - see the log", "err");
      } });
    } catch (e) { toastErr(e); }
  };
}

// ======================================================================= ANALYZE & PLAN
const USAGE_PRESETS = {
  personal: { label: "Just me", desc: "Personal assistant, 1 user", use_case: "chat", concurrent_users: 1, context_tokens: 8192, prompt_tokens: 1000, output_tokens: 500, target_tokens_per_sec: 20, requests_per_day: 100, hours_per_day: 4 },
  team: { label: "Small team", desc: "5-20 people, chat & code", use_case: "chat", concurrent_users: 8, context_tokens: 8192, prompt_tokens: 1500, output_tokens: 600, target_tokens_per_sec: 25, requests_per_day: 2000, hours_per_day: 10 },
  rag: { label: "RAG / long context", desc: "Big prompts, short answers", use_case: "rag", concurrent_users: 4, context_tokens: 32768, prompt_tokens: 12000, output_tokens: 400, target_tokens_per_sec: 20, requests_per_day: 1500, hours_per_day: 10 },
  product: { label: "Production API", desc: "Many users, latency matters", use_case: "chat", concurrent_users: 32, context_tokens: 8192, prompt_tokens: 1000, output_tokens: 400, target_tokens_per_sec: 30, requests_per_day: 50000, hours_per_day: 24 },
  batch: { label: "Batch jobs", desc: "Throughput over latency", use_case: "batch", concurrent_users: 64, context_tokens: 4096, prompt_tokens: 1500, output_tokens: 500, target_tokens_per_sec: 5, requests_per_day: 200000, hours_per_day: 8 },
  finetune: { label: "Fine-tune (LoRA)", desc: "Train adapters on my data", workload: "lora", train_tokens_m: 20 },
};
const USAGE_FIELDS = [
  ["concurrent_users", "Concurrent users", "people/requests at the same time"],
  ["target_tokens_per_sec", "Target speed", "tokens/sec per user (reading speed ≈ 8-10)"],
  ["context_tokens", "Context window", "max tokens reserved per request"],
  ["prompt_tokens", "Avg prompt", "tokens"],
  ["output_tokens", "Avg answer", "tokens"],
  ["requests_per_day", "Requests / day", ""],
  ["hours_per_day", "Hours online / day", "for monthly cost"],
  ["budget_per_month", "Budget / month ($)", "optional"],
];

function usageFormHTML() {
  return `
    <div class="chips" id="presetChips">${Object.entries(USAGE_PRESETS).map(([k, p]) => `<button class="chip" data-preset="${k}" title="${esc(p.desc)}">${esc(p.label)}</button>`).join("")}</div>
    <div class="grid g4 mt">
      <label class="field">Workload<select id="u_workload"><option value="inference">Inference / serving</option><option value="lora">LoRA fine-tune</option><option value="qlora">QLoRA fine-tune (4-bit)</option><option value="full_finetune">Full fine-tune</option></select></label>
      <label class="field">Precision<select id="u_precision"><option value="auto">Auto (compare)</option><option value="bf16">BF16</option><option value="fp8">FP8</option><option value="int4">INT4 AWQ/GPTQ</option><option value="q8_0">8-bit</option><option value="q4_k_m">4-bit GGUF</option><option value="native">As stored</option></select></label>
      <label class="field">Use case<select id="u_use_case"><option value="chat">Chat assistant</option><option value="code">Coding</option><option value="rag">RAG / documents</option><option value="agents">Agents / tools</option><option value="batch">Batch processing</option></select></label>
      <label class="field">RunPod cloud<select id="u_cloud"><option value="secure">Secure cloud</option><option value="community">Community cloud (cheaper)</option></select></label>
      ${USAGE_FIELDS.map(([k, l, h]) => `<label class="field" data-inf>${l} <span class="hint">${h}</span><input type="number" id="u_${k}" min="0" step="any"></label>`).join("")}
      <label class="field" data-train>Training tokens (M) <span class="hint">dataset × epochs</span><input type="number" id="u_train_tokens_m" step="any"></label>
      <label class="field" data-train>Train seq length<input type="number" id="u_train_seq_len"></label>
      <label class="field" data-train>Micro-batch size<input type="number" id="u_train_batch_size"></label>
    </div>`;
}
function wireUsage(root, onChange) {
  const defaults = { workload: "inference", precision: "auto", use_case: "chat", cloud: "secure", ...USAGE_PRESETS.team, train_tokens_m: 10, train_seq_len: 2048, train_batch_size: 4, budget_per_month: "" };
  const saved = JSON.parse(localStorage.getItem("modeler-usage") || "null");
  const apply = (vals) => { for (const [k, v] of Object.entries(vals)) { const i = $(`#u_${k}`, root); if (i) i.value = v ?? ""; } toggle(); };
  const toggle = () => {
    const train = $("#u_workload", root).value !== "inference";
    $$("[data-train]", root).forEach((e) => (e.style.display = train ? "" : "none"));
    $$("[data-inf]", root).forEach((e) => (e.style.display = train && !/hours|budget/.test(e.textContent.toLowerCase()) ? "none" : ""));
    $("#u_precision", root).disabled = train;
  };
  apply({ ...defaults, ...(saved || {}) });
  $$("[data-preset]", root).forEach((c) => (c.onclick = () => {
    $$("[data-preset]", root).forEach((x) => x.classList.remove("on")); c.classList.add("on");
    const p = { ...USAGE_PRESETS[c.dataset.preset] }; delete p.label; delete p.desc;
    apply({ workload: "inference", ...p }); onChange?.();
  }));
  $$("input,select", root).forEach((i) => i.addEventListener("change", () => { toggle(); onChange?.(); }));
}
function readUsage(root) {
  const u = {};
  $$("[id^=u_]", root).forEach((i) => { const k = i.id.slice(2); if (i.value !== "") u[k] = i.type === "number" ? Number(i.value) : i.value; });
  localStorage.setItem("modeler-usage", JSON.stringify(u));
  return u;
}

async function viewAnalyze(root) {
  await loadLibrary();
  const h = take() || {};
  let tab = h.tab || "run";
  root.innerHTML = `
    <div class="tabs" id="aTabs"><button data-t="run">${icon("sparkles")} Will it run here?</button><button data-t="capacity">${icon("chart")} Capacity planner</button></div>
    <div id="aBody" class="mt"></div>`;
  const show = (t) => {
    tab = t;
    $$("#aTabs button", root).forEach((b) => b.classList.toggle("on", b.dataset.t === t));
    (t === "run" ? renderRunHere : renderCapacity)($("#aBody", root), h);
  };
  $$("#aTabs button", root).forEach((b) => (b.onclick = () => show(b.dataset.t)));
  show(tab);
}

function scalingCard(sc) {
  if (!sc || !sc.option) return "";
  const o = sc.option;
  const shapeLabel = (s) => `${s.replicas > 1 ? `${s.replicas} pods × ` : "1 pod × "}${s.gpus_per_replica > 1 ? `${s.gpus_per_replica}× ` : ""}${esc(s.gpu)}`;
  const shapes = [...(sc.shapes || [])].sort((a, b) => a.gpus_per_replica - b.gpus_per_replica);
  const maxCost = Math.max(...sc.curve.map((r) => r.price_hr), 0.01);
  return `<div class="card mt">
    <div class="row between"><h3>${icon("layers")} Horizontal scaling</h3><span class="pill cyan">${o.max_users_per_replica} users / replica</span></div>
    <div class="desc">One replica = ${o.gpus_per_replica > 1 ? `${o.gpus_per_replica}× ` : ""}${esc(o.gpu)} (${esc(o.precision.toUpperCase())}). Add identical replicas behind a round-robin load balancer as users grow; Modeler launches them together from the Deploy page.</div>
    ${shapes.length > 1 ? `<div class="dim small mt">SCALE UP vs SCALE OUT (same GPU, same precision, your user count)</div>
    <div class="table-wrap mt-s"><table><thead><tr><th>Shape</th><th>GPUs</th><th>Users / replica</th><th>Tok/s per user</th><th>$/hr</th><th>Monthly</th><th></th></tr></thead><tbody>
      ${shapes.map((s) => `<tr><td><b>${shapeLabel(s)}</b></td><td>${s.total_gpus}</td><td>${s.max_users_per_replica}</td><td>${s.per_user_tps.toFixed(0)}</td><td>${money(s.price_hr)}</td><td>${money(s.monthly_cost)}</td>
        <td>${s.gpus_per_replica === o.gpus_per_replica && s.replicas === o.replicas ? '<span class="pill green">picked</span>' : ""}</td></tr>`).join("")}
    </tbody></table></div>` : ""}
    <div class="dim small mt">COST AS USERS GROW</div>
    <div class="table-wrap mt-s"><table><thead><tr><th>Concurrent users</th><th>Replicas</th><th>GPUs</th><th>$/hr</th><th>Monthly</th><th style="width:30%"></th></tr></thead><tbody>
      ${sc.curve.map((r) => `<tr ${r.current ? 'style="background:rgba(var(--a1),.12)"' : ""}><td><b>${fmtNum(r.users)}</b>${r.current ? ' <span class="pill violet">you</span>' : ""}</td><td>${r.replicas}</td><td>${r.gpus}</td><td>${money(r.price_hr)}</td><td>${money(r.monthly_cost)}</td>
        <td><div class="membar"><i style="width:${Math.max(2, (100 * r.price_hr) / maxCost)}%;background:linear-gradient(90deg,#8b5cf6,#22d3ee)"></i></div></td></tr>`).join("")}
    </tbody></table></div>
  </div>`;
}

function fitTable(local) {
  if (!local?.rows?.length) return "";
  const max = Math.max(...local.rows.map((r) => r.need_gb), local.usable_gb);
  return `<div class="table-wrap"><table><thead><tr><th>Precision</th><th>Memory needed</th><th class="bar-cell"></th><th>Fits?</th><th>Speed</th><th>Quality</th></tr></thead><tbody>
    ${local.rows.map((r) => `<tr class="fitrow" style="${local.recommended?.precision === r.precision ? "background:rgba(var(--a1),.1)" : ""}">
      <td>${esc(r.label)} ${local.recommended?.precision === r.precision ? '<span class="pill violet">best</span>' : ""}</td><td>${fmtGB(r.need_gb)}</td>
      <td class="bar-cell"><div class="progress thin ${r.fits ? "done" : "err"}"><i style="width:${(100 * r.need_gb) / max}%"></i></div></td>
      <td>${r.fits ? '<span class="pill green">fits</span>' : '<span class="pill red">too big</span>'}</td>
      <td>${r.fits ? `~${r.tps.toFixed(0)} tok/s` : "—"}</td><td>${r.quality}%</td></tr>`).join("")}
  </tbody></table></div>`;
}

async function renderRunHere(box, h) {
  box.innerHTML = `
    <div class="grid" data-split="380" style="; align-items:start">
      <div class="card glow col" style="gap:14px">
        <h3>Quick analysis with Gemini</h3>
        <div class="desc" style="margin:0">Reads the model's config and code, checks it against your hardware, and tells you exactly what to change, then hands the job to Claude Code, Codex or Gemini CLI.</div>
        ${modelSourceHTML("rh")}
        <label class="field">Anything specific? <span class="hint">optional</span><textarea id="rhQ" rows="3" placeholder="e.g. I want 30 tok/s with 16k context, or: make inference.py work on Apple Silicon"></textarea></label>
        <button class="btn primary lg" id="rhGo">${icon("sparkles")} Analyze</button>
        <div id="rhFit"></div>
      </div>
      <div class="card" id="rhOut" style="min-height:420px">${empty("sparkles", "No analysis yet", "Pick a model and press Analyze. The memory-fit table is computed instantly; Gemini adds the code-level advice.")}</div>
    </div>`;
  wireModelSource(box, "rh", h);
  $("#rhGo", box).onclick = async () => {
    const model = readModelSource(box, "rh");
    if (!model) return toast("Choose a model first");
    const out = $("#rhOut", box);
    out.innerHTML = `<div class="row"><div class="spinner"></div><b>Gemini is reading the model and your system…</b></div><div class="skeleton mt" style="height:24px;width:60%"></div><div class="skeleton mt-s" style="height:180px"></div>`;
    api("/api/capacity", { method: "POST", body: { model, usage: { concurrent_users: 1 } } })
      .then((p) => { $("#rhFit", box).innerHTML = `<div class="section-title" style="margin-top:6px">Memory fit on ${esc(p.local.machine)}</div><div class="small muted mb">${esc(p.local.verdict)} · runtime: ${esc(p.local.runtime)}</div>${fitTable(p.local)}`; })
      .catch(() => {});
    try {
      const r = await api("/api/analyze", { method: "POST", body: { kind: "run_here", model, question: $("#rhQ", box).value } });
      out.innerHTML = `<div class="row between"><span class="pill violet">${icon("sparkles")} ${esc(r.model)}</span>
        <div class="row">${r.agent_prompt ? `<button class="btn primary" id="handoff">${icon("code")} Apply with coding agent</button>` : ""}<button class="btn sm ghost" id="cpMd">${icon("copy")}</button></div></div>
        <div class="md mt-s">${md(r.markdown)}</div>`;
      wireMarkdown(out);
      $("#cpMd", out).onclick = () => copyText(r.markdown);
      if (r.agent_prompt) $("#handoff", out).onclick = () => go("assistant", { prompt: r.agent_prompt, path: model.path });
    } catch (e) {
      out.innerHTML = empty("sparkles", "Analysis failed", esc(e.message), /API key/.test(e.message) ? `<button class="btn primary" id="toSet">Open Settings</button>` : "");
      $("#toSet", out)?.addEventListener("click", () => go("settings"));
    }
  };
}

async function renderCapacity(box, h) {
  box.innerHTML = `
    <div class="card glow">
      <div class="row between wrap"><div><h3>1 · Model</h3><div class="desc" style="margin:0">Architecture is read from config.json / safetensors / GGUF headers.</div></div>
        <button class="btn sm" id="cRefresh">${icon("refresh")} Refresh RunPod prices</button></div>
      <div class="grid g2 mt">${modelSourceHTML("cp")}<div id="cpSpec" class="small muted" style="align-self:end"></div></div>
      <div class="section-title">2 · How will you use it?</div>
      ${usageFormHTML()}
      <div class="row mt" style="justify-content:flex-end"><button class="btn primary lg" id="cGo">${icon("gauge")} Calculate</button></div>
    </div>
    <div id="cOut" class="mt"></div>`;
  wireModelSource(box, "cp", h);
  wireUsage(box);
  $("#cRefresh", box).onclick = async () => {
    try { const r = await api("/api/gpus/refresh", { method: "POST" }); toast(`Updated live prices for ${r.updated} GPU types`, "ok"); }
    catch (e) { toastErr(e); }
  };
  $("#cGo", box).onclick = async () => {
    const model = readModelSource(box, "cp");
    if (!model) return toast("Choose a model first");
    const out = $("#cOut", box);
    out.innerHTML = '<div class="skeleton" style="height:220px"></div>';
    try {
      const plan = await api("/api/capacity", { method: "POST", body: { model, usage: readUsage(box) } });
      renderPlan(out, plan, model);
    } catch (e) { out.innerHTML = `<div class="card">${empty("chart", "Couldn't size this model", esc(e.message))}</div>`; }
  };
  if (h.repo || h.path) $("#cGo", box).click();
}

function renderPlan(out, plan, model) {
  const m = plan.model, mem = plan.memory, u = plan.usage, training = u.workload !== "inference";
  const pickCard = (key, label, color) => {
    const o = plan.picks[key];
    if (!o) return "";
    return `<div class="card pick ${key === "best_value" ? "glow" : ""}">
      <div class="label" style="color:${color}">${label}</div>
      <div class="gpu">${o.replicas > 1 ? `${o.replicas} pods × ` : ""}${o.count > 1 ? `${o.count}× ` : ""}${esc(o.gpu)}</div>
      <div class="muted small">${o.vram_gb} GB VRAM · ${esc(o.precision.toUpperCase())}${!training && o.replicas ? ` · ${esc(o.strategy || "")}` : ""}</div>
      <div class="row between mt" style="align-items:flex-end">
        <div class="price">${money(o.price_hr)}<small>/hr</small></div>
        <div style="text-align:right" class="small muted">${training ? `${fmtDur(o.train_hours * 3600)} · <b style="color:var(--text)">${money(o.job_cost)}</b> total` : `${o.per_user_tps.toFixed(0)} tok/s/user<br><b style="color:var(--text)">${money(o.monthly_cost)}</b>/mo`}</div>
      </div>
      <button class="btn sm mt" data-deploy="${key}" style="width:100%">${icon("cloud")} ${training ? "Use for training" : "Deploy on RunPod"}</button>
    </div>`;
  };
  const total = mem.total_gb;
  const segs = training
    ? [["Weights", mem.weights_gb, "#8b5cf6"], ["Optimizer/LoRA", mem.optimizer_gb, "#f472b6"], ["Activations", mem.activations_gb, "#22d3ee"], ["Overhead", mem.overhead_gb, "#6b7099"]]
    : [["Weights", mem.weights_gb, "#8b5cf6"], ["KV cache", mem.kv_cache_gb, "#22d3ee"], ["Overhead", mem.overhead_gb, "#6b7099"]];
  out.innerHTML = `
    <div class="grid g3">
      <div class="card"><div class="dim small">MODEL</div><h3 class="mt-s">${esc(m.name)}</h3>
        <div class="chips mt-s"><span class="pill cyan">${m.params_b}B params</span>${m.is_moe ? `<span class="pill pink">MoE · ${m.active_params_b}B active</span>` : ""}<span class="pill">${m.layers} layers</span><span class="pill">${m.kv_heads} KV heads</span><span class="pill">ctx ${fmtNum(m.max_context)}</span></div>
        <div class="dim small mt-s">${esc(m.source)}</div></div>
      <div class="card" style="grid-column: span 2"><div class="row between"><div class="dim small">MEMORY NEEDED ${training ? `(${esc(u.workload)})` : `(${esc((mem.precision || "").toUpperCase())}, ${u.concurrent_users} users × ${fmtNum(mem.context)} ctx)`}</div><b style="font-size:20px">${fmtGB(total)}</b></div>
        <div class="membar mt-s">${segs.map(([, v, c]) => `<i style="width:${(100 * v) / total}%;background:${c}"></i>`).join("")}</div>
        <div class="legend">${segs.map(([l, v, c]) => `<span style="--c:${c}">${l} ${fmtGB(v)}</span>`).join("")}${!training ? `<span>KV ${mem.kv_per_token_kb.toFixed(0)} KB/token</span>` : ""}</div></div>
    </div>
    ${plan.local ? `<div class="card mt"><div class="row between"><h3>${icon("cpu")} On your ${esc(plan.local.machine || "machine")}</h3><span class="pill ${plan.local.recommended ? "green" : "red"}">${esc(plan.local.verdict)}</span></div>
      ${plan.local.training ? `<div class="muted mt-s">Training needs ${fmtGB(plan.local.training.need_gb)} - ${plan.local.training.fits ? "fits locally" : `you have ~${fmtGB(plan.local.usable_gb)} usable; train in the cloud`}.</div>` : `<div class="mt-s">${fitTable(plan.local)}</div>`}</div>` : ""}
    <div class="section-title">RunPod recommendation</div>
    <div class="grid g3">${pickCard("best_value", "★ Best value", "var(--green)")}${pickCard("best_quality", "◆ Best quality (BF16)", "var(--violet)")}${pickCard("fastest", "⚡ Fastest", "var(--cyan)")}${pickCard("closest", "Closest match (misses target)", "var(--amber)")}</div>
    ${!Object.keys(plan.picks).length ? `<div class="card">${empty("cloud", "Nothing fits", "Even 8 GPUs can't hold this config - lower the context/users or use quantization.")}</div>` : ""}
    ${scalingCard(plan.scaling)}
    <div class="card mt"><div class="row between"><h3>All options</h3><span class="dim small">sorted: meets target, then price</span></div>
      <div class="table-wrap mt-s" style="max-height:360px"><table><thead><tr><th>GPU</th><th>Precision</th><th>Need / VRAM</th>${training ? "<th>Train time</th><th>Job cost</th>" : "<th>Tok/s per user</th><th>TTFT</th><th>Monthly</th>"}<th>$/hr</th><th></th></tr></thead><tbody>
      ${plan.options.map((o) => `<tr><td><b>${o.replicas > 1 ? o.replicas + " pods × " : ""}${o.count > 1 ? o.count + "× " : ""}${esc(o.gpu)}</b></td><td>${esc(o.precision)}</td><td>${fmtGB(o.need_gb)} / ${o.vram_gb} GB</td>
        ${training ? `<td>${fmtDur(o.train_hours * 3600)}</td><td>${money(o.job_cost)}</td>` : `<td>${o.per_user_tps.toFixed(0)}</td><td>${(o.ttft_s * 1000).toFixed(0)} ms</td><td>${money(o.monthly_cost)}</td>`}
        <td>${money(o.price_hr)}</td><td>${o.meets_target ? '<span class="pill green">meets</span>' : '<span class="pill amber">slow</span>'}</td></tr>`).join("")}
      </tbody></table></div>
      <div class="dim small mt-s">${plan.assumptions.map(esc).join(" · ")}</div></div>
    <div class="card glow mt">
      <div class="row between"><h3>${icon("sparkles")} Ask Gemini for a full capacity plan</h3></div>
      <div class="desc">Gemini checks these numbers, picks the exact RunPod setup and vLLM flags, and writes a scaling and cost plan for your usage.</div>
      <div class="input-group"><input id="gq" placeholder="Optional question, e.g. can I serve 50 users under $500/month?"><button class="btn primary" id="gGo">${icon("sparkles")} Generate plan</button></div>
      <div id="gOut" class="md mt"></div>
    </div>`;
  $$("[data-deploy]", out).forEach((b) => (b.onclick = () => {
    const o = plan.picks[b.dataset.deploy];
    go("deploy", { runpodRepo: model.repo || "", gpu: o.gpu_id, count: o.count, precision: o.precision, price: o.price_hr, ctx: u.context_tokens, replicas: training ? 1 : o.replicas || 1,
      expected: training ? null : { per_user_tps: o.per_user_tps, ttft_s: o.ttft_s, users_per_replica: o.users_per_replica, max_users_per_replica: o.max_users_per_replica, precision: o.precision, gpu_id: o.gpu_id, prompt_tokens: u.prompt_tokens, output_tokens: u.output_tokens } });
  }));
  $("#gGo", out).onclick = async () => {
    const g = $("#gOut", out);
    g.innerHTML = '<div class="row"><div class="spinner"></div><span class="muted">Gemini is planning…</span></div>';
    try {
      const r = await api("/api/analyze", { method: "POST", body: { kind: "capacity", plan, question: $("#gq", out).value } });
      g.innerHTML = md(r.markdown); wireMarkdown(g);
    } catch (e) { g.innerHTML = `<div class="pill red">${esc(e.message)}</div>`; }
  };
}

// ======================================================================= ASSISTANT
async function viewAssistant(root) {
  await loadLibrary();
  const h = take() || {};
  const [agents, settings, jobs] = await Promise.all([api("/api/agents"), api("/api/settings"), api("/api/jobs?kind=agent")]);
  const def = agents.find((a) => a.id === settings.default_agent && a.installed) || agents.find((a) => a.installed) || agents[0];
  root.innerHTML = `
    <div class="grid" data-split="420" style="; align-items:start">
      <div class="col" style="gap:18px">
        <div class="card glow col" style="gap:14px">
          <h3>Coding agent</h3>
          <div class="col" style="gap:8px">${agents.map((a) => `<div class="card hover method ${a.id === def.id ? "on" : ""} ${a.installed ? "" : "off"}" data-agent="${a.id}" style="padding:12px 14px">
            <div class="row between"><b>${esc(a.label)}</b>${a.installed ? '<span class="pill green">ready</span>' : '<span class="pill">not installed</span>'}</div>
            ${a.installed ? "" : `<div class="dim small mt-s mono" style="white-space:normal">${esc(a.install)}</div>`}</div>`).join("")}</div>
          ${modelSourceHTML("as", { allowRepo: false, label: "Working folder (the model / project to edit)" })}
          <label class="field">What should it do?<textarea id="asPrompt" rows="8" placeholder="e.g. Make inference.py run on Apple Silicon: use MPS instead of CUDA, drop flash-attn, load in float16.">${esc(h.prompt || "")}</textarea></label>
          <div class="chips">${["Make it run on Apple Silicon (MPS)", "Add an OpenAI-compatible server script", "Write a README with run instructions", "Add 4-bit loading to reduce memory", "Fix the errors from the last run"].map((t) => `<button class="chip" data-tpl>${t}</button>`).join("")}</div>
          <div class="row wrap">
            <label class="check"><input type="checkbox" id="asCont"> Continue last session</label>
            <label class="check" id="permWrap" style="${def.id === "codex" ? "display:none" : ""}">Permissions <select id="asPerm" style="width:auto;padding:4px 8px">
              ${PERM_MODES.map(([m, l]) => `<option value="${m}" ${m === settings.claude_permission_mode ? "selected" : ""}>${l}</option>`).join("")}</select></label>
          </div>
          <button class="btn primary lg" id="asRun">${icon("send")} Run agent</button>
        </div>
        <div class="card"><h3>History</h3><div class="col mt-s" id="asHist">${jobs.map((j) => `<div class="row between small" style="cursor:pointer" data-job="${j.id}"><span class="ellipsis grow">${esc(j.meta.prompt || j.title)}</span><span class="dim">${ago(j.started)}</span></div>`).join("") || '<div class="muted small">No runs yet.</div>'}</div></div>
      </div>
      <div id="asConsole">${consoleHTML("Agent output")}</div>
    </div>`;
  let agent = def.id;
  wireModelSource(root, "as", h);
  $("#asConsole .console-body", root).style.height = "calc(100vh - 230px)";
  $$("[data-agent]", root).forEach((c) => (c.onclick = () => {
    const a = agents.find((x) => x.id === c.dataset.agent);
    if (!a.installed) return toast(`Install first: ${a.install}`, "err", 8000);
    agent = a.id; $$("[data-agent]", root).forEach((x) => x.classList.toggle("on", x === c));
    $("#permWrap", root).style.display = agent === "codex" ? "none" : "";
  }));
  $$("[data-tpl]", root).forEach((c) => (c.onclick = () => { const t = $("#asPrompt", root); t.value = (t.value ? t.value + "\n" : "") + c.textContent; }));
  $$("[data-job]", root).forEach((r) => (r.onclick = () => attachConsole($("#asConsole", root), r.dataset.job)));
  $("#asRun", root).onclick = async () => {
    const src = readModelSource(root, "as");
    if (!src?.path) return toast("Choose a working folder");
    try {
      const job = await api("/api/agents/run", { method: "POST", body: { agent, cwd: src.path, prompt: $("#asPrompt", root).value, continue: $("#asCont", root).checked, permission_mode: $("#asPerm", root).value } });
      attachConsole($("#asConsole", root), job.id, { title: job.title, onDone: (s) => toast(`Agent ${s}`, s === "succeeded" ? "ok" : "err") });
    } catch (e) { toastErr(e); }
  };
}

// shared by Claude Code (--permission-mode) and Gemini CLI (--approval-mode); Codex always runs --full-auto
const PERM_MODES = [["acceptEdits", "Edit files, no shell"], ["default", "Ask (Claude) / edit files (Gemini)"], ["plan", "Plan only, no changes"], ["bypassPermissions", "Everything, incl. shell (careful)"]];

// ======================================================================= QUANTIZE
// Run a GPU-only job (quantization or distillation) on a RunPod pod; the result downloads back automatically.
async function openCloudRun({ kind, method = "", repo = "", options = {}, pipeline = null, title, onJob, suggest = null, submit = null }) {
  const { el, close } = openModal(`
    <div class="row between"><h2>${icon("cloud")} ${esc(title || "Run on RunPod")}</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="muted small mt-s">Starts an NVIDIA GPU pod, runs the job there, streams its log here, downloads the result and then
      <b>terminates the pod</b>. You pay only while it runs.</div>
    <div class="col mt" style="gap:12px">
      ${kind === "quantize" ? `<label class="field">Hugging Face repo<input id="crRepo" value="${esc(repo)}" placeholder="org/model - the pod downloads it from the Hub"><span class="hint">Original (unquantized) weights. Gated models use your HF token from Settings.</span></label>` : ""}
      <div id="crBody"><div class="muted small row"><span class="spinner"></span> Estimating GPU memory and time…</div></div>
    </div>`);
  const repoInput = $("#crRepo", el);
  let sug = null;
  const load = async () => {
    const body = kind === "quantize" ? { kind, method, repo: repoInput.value.trim() } : suggest || { kind, pipeline };
    try { sug = await api("/api/cloudrun/suggest", { method: "POST", body }); }
    catch (e) { $("#crBody", el).innerHTML = `<div class="pill red">${esc(e.message)}</div>`; return; }
    render();
  };
  const price = (o, cloud) => (cloud === "COMMUNITY" && o.community_price_hr ? o.community_price_hr : o.price_hr);
  const render = () => {
    const o = sug.options;
    $("#crBody", el).innerHTML = `
      ${sug.has_key ? "" : `<div class="pill amber mb">Add your RunPod API key in Settings first</div>`}
      <div class="muted small mb">~${sug.params_b}B parameters → needs about <b>${sug.vram_gb} GB</b> of GPU memory · estimated <b>${sug.hours < 1 ? Math.round(sug.hours * 60) + " min" : sug.hours + " h"}</b> (rough)</div>
      <div class="grid g2" style="gap:12px">
        <label class="field">GPU<select id="crGpu">${o.map((g, i) => `<option value="${i}">${g.count > 1 ? g.count + "× " : ""}${esc(g.name)} · ${g.vram_gb} GB · $${g.price_hr.toFixed(2)}/hr</option>`).join("") || "<option disabled>No GPU in the catalogue is big enough</option>"}</select></label>
        <label class="field">Cloud<select id="crCloud"><option value="SECURE">Secure cloud</option><option value="COMMUNITY">Community cloud (cheaper)</option></select></label>
        <label class="field">Stop after at most (hours)<input id="crMax" type="number" min="0.25" step="0.25" value="${Math.max(1, Math.ceil(sug.hours * 2 + 0.5))}"><span class="hint">Safety limit: the pod is terminated even if the job hangs.</span></label>
        <label class="field">Download result to<div class="input-group"><input id="crDest" value="${esc(sug.dest)}"><button class="btn" id="crPick">${icon("folder")}</button></div></label>
      </div>
      <div class="row mt"><div class="muted small grow" id="crCost"></div><button class="btn" data-close>Cancel</button><button class="btn primary" id="crGo" ${o.length && sug.has_key ? "" : "disabled"}>${icon("rocket")} Start pod</button></div>`;
    bindPicker($("#crPick", el), $("#crDest", el));
    const cost = () => {
      const g = o[+$("#crGpu", el).value]; if (!g) return;
      const p = price(g, $("#crCloud", el).value), maxH = +$("#crMax", el).value || 0;
      $("#crCost", el).innerHTML = `$${p.toFixed(2)}/hr · expected ≈ <b>$${(p * sug.hours).toFixed(2)}</b> · never more than $${(p * maxH).toFixed(2)}`;
      $("#crGo", el).innerHTML = `${icon("rocket")} Start pod · $${p.toFixed(2)}/hr`;
    };
    ["#crGpu", "#crCloud", "#crMax"].forEach((x) => ($(x, el).oninput = cost));
    cost();
    $("#crGo", el).onclick = async () => {
      const g = o[+$("#crGpu", el).value], cloud = $("#crCloud", el).value;
      const body = { gpu_id: g.gpu_id, gpu_count: g.count, cloud_type: cloud, max_hours: +$("#crMax", el).value,
        price_hr: price(g, cloud), out_dir: $("#crDest", el).value.trim(), volume_gb: sug.volume_gb };
      $("#crGo", el).disabled = true;
      try {
        const r = submit ? await submit(body)
          : kind === "quantize"
            ? await api("/api/cloudrun/quantize", { method: "POST", body: { ...body, method, repo: repoInput.value.trim(), options } })
            : await api("/api/cloudrun/distill", { method: "POST", body: { ...body, pipeline } });
        close();
        toast("Pod starting - follow the log; the pod stops by itself when the result is downloaded", "ok", 6000);
        onJob?.(r.job);
      } catch (e) { $("#crGo", el).disabled = false; toastErr(e); }
    };
  };
  if (repoInput) {
    let t; repoInput.oninput = () => { clearTimeout(t); t = setTimeout(load, 600); };
    if (!repoInput.value.trim()) { $("#crBody", el).innerHTML = `<div class="muted small">Enter the repo to see GPU options.</div>`; return; }
  }
  load();
}

async function viewQuantize(root) {
  await loadLibrary();
  const h = take() || {};
  const [methods, sys] = await Promise.all([api("/api/quantize/methods"), api("/api/system")]);
  let method = sys.kind === "apple" ? "mlx" : sys.kind === "cuda" ? "awq" : "gguf";
  root.innerHTML = `
    <div class="grid" data-split="2" style="; align-items:start">
      <div class="col" style="gap:18px">
        <div class="card glow col" style="gap:14px">
          <h3>Source model</h3>
          ${modelSourceHTML("qz", { allowRepo: false })}
          <label class="field">Output folder<div class="input-group"><input id="qzOut" placeholder="defaults to the model's parent folder"><button class="btn" id="qzPick">${icon("folder")}</button></div></label>
        </div>
        <div class="grid g2" id="qzMethods">${Object.entries(methods).map(([k, m]) => {
          const ok = m.platforms.includes(sys.kind);
          return `<div class="card hover method ${ok ? "" : "off"}" data-m="${k}"><div class="row between"><b>${esc(m.label)}</b>${ok ? '<span class="pill green">runs here</span>' : '<span class="pill amber">NVIDIA GPU</span>'}</div>
            <div class="muted small mt-s">${esc(m.desc)}</div><div class="dim small mt-s">${esc(m.speed)}</div></div>`;
        }).join("")}</div>
        <div class="card col" style="gap:12px"><h3>Options</h3><div id="qzOpts" class="grid g2"></div>
          <div class="row"><button class="btn" id="qzPreview">${icon("file")} Preview script</button><div class="grow"></div><button class="btn lg" id="qzCloud" style="display:none">${icon("cloud")} Run on RunPod</button><button class="btn primary lg" id="qzRun">${icon("bolt")} Quantize</button></div>
          <div id="qzNote" class="small"></div></div>
      </div>
      <div id="qzConsole">${consoleHTML("Quantization log")}</div>
    </div>`;
  wireModelSource(root, "qz", h);
  bindPicker($("#qzPick", root), $("#qzOut", root));
  $("#qzConsole .console-body", root).style.height = "calc(100vh - 230px)";
  const renderOpts = () => {
    $$("[data-m]", root).forEach((c) => c.classList.toggle("on", c.dataset.m === method));
    const opts = methods[method].options;
    $("#qzOpts", root).innerHTML = Object.entries(opts).map(([k, vals]) => `<label class="field">${esc(k.replace(/_/g, " "))}<select data-opt="${k}">${vals.map((v) => `<option>${v}</option>`).join("")}</select></label>`).join("") || '<div class="muted small">No options - one click.</div>';
    const ok = methods[method].platforms.includes(sys.kind);
    $("#qzRun", root).innerHTML = ok ? `${icon("bolt")} Quantize` : `${icon("file")} Save script`;
    $("#qzRun", root).classList.toggle("primary", ok);
    $("#qzCloud", root).style.display = ok ? "none" : "";
    $("#qzCloud", root).classList.toggle("primary", !ok);
    $("#qzNote", root).innerHTML = ok ? "" : `<span class="pill amber">Needs an NVIDIA GPU</span> <span class="muted">Run it on a RunPod GPU pod - the quantized model downloads back here - or save the script.</span>`;
  };
  $$("[data-m]", root).forEach((c) => (c.onclick = () => { method = c.dataset.m; renderOpts(); }));
  renderOpts();
  const body = (extra) => {
    const src = readModelSource(root, "qz");
    if (!src?.path) { toast("Choose a source model"); return null; }
    const options = {};
    $$("[data-opt]", root).forEach((s) => (options[s.dataset.opt] = s.value));
    return { method, source: src.path, out_dir: $("#qzOut", root).value.trim() || undefined, options, ...extra };
  };
  $("#qzCloud", root).onclick = () => {
    const src = readModelSource(root, "qz");
    const item = src?.path && S.library.find((m) => m.path === src.path);
    const options = {};
    $$("[data-opt]", root).forEach((s) => (options[s.dataset.opt] = s.value));
    openCloudRun({ kind: "quantize", method, repo: item?.repo || "", options, title: `Quantize to ${methods[method].label} on RunPod`,
      onJob: (job) => attachConsole($("#qzConsole", root), job.id, { title: job.title, onDone: (s) => {
        toast(`RunPod quantization ${s}`, s === "succeeded" ? "ok" : "err");
        if (s !== "succeeded") return;
        loadLibrary();
        const out = job.meta.output;
        $("#qzNote", root).innerHTML = `<div class="row"><span class="pill green">downloaded</span><span class="muted grow ellipsis mono small">${esc(out)}</span>${src?.path ? `<button class="btn sm" id="qzQc">${icon("gauge")} Check quality vs original</button>` : ""}</div>`;
        if (src?.path) $("#qzQc", root).onclick = () => openQualityCheck({ baseline: src.path, candidate: out });
      } }) });
  };
  $("#qzPreview", root).onclick = async () => {
    const b = body({}); if (!b) return;
    try { const r = await api("/api/quantize", { method: "POST", body: b }); showFiles("Quantization script", r.plan.files, r.plan.notes); }
    catch (e) { toastErr(e); }
  };
  $("#qzRun", root).onclick = async () => {
    const ok = methods[method].platforms.includes(sys.kind);
    const b = body(ok ? { run: true } : { write: true }); if (!b) return;
    try {
      const r = await api("/api/quantize", { method: "POST", body: b });
      if (r.job) attachConsole($("#qzConsole", root), r.job.id, { title: r.job.title, onDone: (s) => {
        toast(`Quantization ${s}`, s === "succeeded" ? "ok" : "err");
        if (s !== "succeeded") return;
        loadLibrary();
        $("#qzNote", root).innerHTML = `<div class="row"><span class="pill green">done</span><span class="muted grow ellipsis mono small">${esc(r.plan.output)}</span><button class="btn sm" id="qzQc">${icon("gauge")} Check quality vs original</button></div>`;
        $("#qzQc", root).onclick = () => openQualityCheck({ baseline: b.source, candidate: r.plan.output });
      } });
      else toast(`Saved ${r.written.length} file(s) to ${r.plan.out_dir}`, "ok", 6000);
    } catch (e) { toastErr(e); }
  };
}

function showFiles(title, files, notes = []) {
  const names = Object.keys(files);
  const { el } = openModal(`<div class="row between"><h2>${esc(title)}</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    ${notes.map((n) => `<div class="pill amber mt-s">${esc(n)}</div>`).join("")}
    <div class="code-tabs">${names.map((n, i) => `<button class="chip ${i ? "" : "on"}" data-fn="${esc(n)}">${esc(n)}</button>`).join("")}<div class="grow"></div><button class="btn sm" id="fCopy">${icon("copy")} Copy</button></div>
    <pre class="code" id="fCode"></pre>`);
  let cur = names[0];
  const show = (n) => { cur = n; $("#fCode", el).textContent = files[n]; $$("[data-fn]", el).forEach((c) => c.classList.toggle("on", c.dataset.fn === n)); };
  $$("[data-fn]", el).forEach((c) => (c.onclick = () => show(c.dataset.fn)));
  $("#fCopy", el).onclick = () => copyText(files[cur]);
  show(cur);
}

// ======================================================================= DEPLOY
async function viewDeploy(root) {
  await loadLibrary();
  const h = take() || {};
  const [sys, gpus, settings] = await Promise.all([api("/api/system"), api("/api/gpus"), api("/api/settings")]);
  root.innerHTML = `
    <div id="costBar"></div>
    <div class="grid g2" style="align-items:start">
      <div class="card glow col" style="gap:14px">
        <div class="row"><div class="action-card"><div class="ic green">${icon("cpu")}</div></div><div><h3>Run locally</h3><div class="desc" style="margin:0">OpenAI-compatible server on this ${esc(sys.accelerator?.name || "machine")}.</div></div></div>
        ${modelSourceHTML("dl", { allowRepo: false })}
        <div class="grid g3">
          <label class="field">Engine<select id="dlBackend"><option value="auto">Auto-detect</option><option value="mlx">MLX (Apple)</option><option value="llamacpp">llama.cpp (GGUF)</option><option value="vllm">vLLM (NVIDIA)</option><option value="ollama">Ollama (GGUF)</option><option value="tasks">Task server (non-chat)</option></select></label>
          <label class="field">Context<input id="dlCtx" type="number" value="8192"></label>
          <label class="field">Port<input id="dlPort" type="number" placeholder="auto"></label>
        </div>
        <div id="dlInsight" class="ins-box"></div>
        <button class="btn primary lg" id="dlGo">${icon("rocket")} Launch locally</button>
      </div>
      <div class="card col" style="gap:14px">
        <div class="row"><div class="action-card"><div class="ic">${icon("cloud")}</div></div><div><h3>Deploy on RunPod</h3><div class="desc" style="margin:0">vLLM pod with a private API key. ${settings.runpod_api_key.set ? '<span class="pill green">key set</span>' : '<span class="pill amber">add RunPod key in Settings</span>'}</div></div></div>
        <label class="field">Hugging Face model<div class="input-group"><input id="rpModel" value="${esc(h.runpodRepo || "")}" placeholder="Qwen/Qwen2.5-7B-Instruct"><button class="btn" id="rpFind" title="Find a pre-quantized AWQ/GPTQ (INT4) version of this model">${icon("search")} INT4 version</button></div></label>
        <div id="rpAlt"></div>
        <div class="grid g3">
          <label class="field">GPU<select id="rpGpu">${gpus.map((g) => `<option value="${esc(g.id)}" data-price="${g.price_hr}" ${g.id === h.gpu ? "selected" : ""}>${esc(g.name)} · ${g.vram_gb}GB · $${g.price_hr}/h</option>`).join("")}</select></label>
          <label class="field">GPUs<select id="rpCount">${[1, 2, 4, 8].map((n) => `<option ${n === (h.count || 1) ? "selected" : ""}>${n}</option>`).join("")}</select></label>
          <label class="field">Max context<input id="rpCtx" type="number" value="${h.ctx || 8192}"></label>
          <label class="field">Quantization<select id="rpQuant"><option value="">None (as published)</option><option value="fp8" ${h.precision === "fp8" ? "selected" : ""}>FP8 (on the fly)</option><option value="awq">AWQ (pre-quantized repo)</option><option value="gptq">GPTQ (pre-quantized repo)</option></select></label>
          <label class="field">Cloud<select id="rpCloud"><option value="SECURE">Secure</option><option value="COMMUNITY">Community</option></select></label>
          <label class="field">Volume (GB)<input id="rpVol" type="number" value="100"></label>
          <label class="field">Replicas (horizontal scale)<input id="rpReps" type="number" min="1" max="32" value="${h.replicas || 1}"></label>
          <label class="field">Auto-stop when idle<select id="rpIdle">${[[0, "Never"], [15, "after 15 min"], [30, "after 30 min"], [60, "after 1 hour"], [120, "after 2 hours"], [240, "after 4 hours"]].map(([v, l]) => `<option value="${v}" ${v === (settings.idle_stop_minutes ?? 30) ? "selected" : ""}>${l}</option>`).join("")}</select></label>
          <div class="field small dim" style="align-self:end">Replicas are identical pods behind a round-robin load balancer. Idle = no requests, including ones sent straight to the pod URL.</div>
        </div>
        <div class="row between"><div class="muted">Estimated <b id="rpCost" style="color:var(--text)"></b></div><button class="btn warm lg" id="rpGo">${icon("cloud")} Deploy pod</button></div>
      </div>
    </div>
    <div class="row between mt"><div class="section-title grow" style="margin:0">Endpoints</div><button class="btn sm" id="epAdd">${icon("plus")} Add existing endpoint</button></div>
    <div id="epList" class="grid auto mt-s"></div>
    <div id="dConsole" class="mt" style="display:none">${consoleHTML("Server log")}</div>`;
  wireModelSource(root, "dl", h);
  let dlPicked = false;  // the user chose an engine by hand - don't override it
  $("#dlBackend", root).addEventListener("change", () => (dlPicked = true));
  if (h.backend && [...$("#dlBackend", root).options].some((o) => o.value === h.backend)) { $("#dlBackend", root).value = h.backend; dlPicked = true; }
  let dlSeq = 0;
  const dlInspect = () => {
    const src = readModelSource(root, "dl"); const box = $("#dlInsight", root);
    if (!src?.path) { box.innerHTML = ""; return; }
    const seq = ++dlSeq;
    mountInsight(box, { path: src.path }, {
      aiTips: false,
      onInfo: (info) => {
        if (seq !== dlSeq || dlPicked || !info.recommended) return;
        const sel = $("#dlBackend", root);
        if ([...sel.options].some((o) => o.value === info.recommended)) sel.value = info.recommended;
      },
    });
  };
  $("#dl-sel", root).addEventListener("change", () => { dlPicked = false; dlInspect(); });
  $("#dl-path", root)?.addEventListener("change", dlInspect);
  dlInspect();
  const cost = () => { const o = $("#rpGpu", root).selectedOptions[0]; const r = Math.max(1, +$("#rpReps", root).value || 1); $("#rpCost", root).textContent = `${money(o.dataset.price * $("#rpCount", root).value * r)}/hr${r > 1 ? ` (${r} pods)` : ""}`; };
  $("#rpGpu", root).onchange = cost; $("#rpCount", root).onchange = cost; $("#rpReps", root).oninput = cost; cost();
  const findInt4 = async (auto) => {
    const repo = $("#rpModel", root).value.trim(); if (!repo) return toast("Enter a Hugging Face model id first");
    const box = $("#rpAlt", root);
    box.innerHTML = `<div class="small muted row"><span class="spinner"></span> Looking for AWQ / GPTQ versions of ${esc(repo)}…</div>`;
    let found; try { found = await api(`/api/hf/quantized?repo=${encodeURIComponent(repo)}`); } catch (e) { box.innerHTML = ""; return toastErr(e); }
    if (!found.length) { box.innerHTML = `<div class="small"><span class="pill amber">none found</span> <span class="muted">No AWQ/GPTQ repo for ${esc(repo)}. Use FP8 (on Ada/Hopper GPUs) or quantize it yourself on the Quantize page.</span></div>`; return; }
    const pick = (m) => { $("#rpModel", root).value = m.id; $("#rpQuant", root).value = m.method; $$("[data-alt]", box).forEach((c) => c.classList.toggle("on", c.dataset.alt === m.id)); };
    box.innerHTML = `<div class="small muted">${auto ? "The plan uses INT4, which vLLM serves from a pre-quantized repo. " : ""}Pick one (official repos first):</div>
      <div class="chips mt-s">${found.map((m) => `<button class="chip" data-alt="${esc(m.id)}" title="${fmtNum(m.downloads)} downloads">${esc(m.id)} <span class="dim">${m.method.toUpperCase()}</span></button>`).join("")}</div>`;
    $$("[data-alt]", box).forEach((c) => (c.onclick = () => pick(found.find((m) => m.id === c.dataset.alt))));
    if (auto || !/awq|gptq/i.test(repo)) pick(found[0]);
  };
  $("#rpFind", root).onclick = () => findInt4(false);
  if (h.precision === "int4" && h.runpodRepo && !/awq|gptq/i.test(h.runpodRepo)) findInt4(true);
  const launchLocal = async (path, backend, force = false) => {
    try {
      const ep = await api("/api/deploy/local", { method: "POST", body: { path, backend, force, ctx: +$("#dlCtx", root).value, port: $("#dlPort", root).value || null } });
      toast(`Starting ${ep.name} with ${ENGINE_LABEL[ep.backend] || ep.backend}…`, "ok");
      $("#dConsole", root).style.display = "";
      attachConsole($("#dConsole", root), ep.job_id, { title: `Server · ${ep.name}` });
      renderEps();
    } catch (e) {
      if (e.data?.code !== "incompatible") return toastErr(e);
      const alt = e.data.suggested;
      const { el, close } = openModal(`<h2>${icon("x")} This engine can't run this model</h2>
        <div class="muted mt-s">${esc(e.data.msg)}</div>
        <div class="row mt wrap" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button>
          <button class="btn" id="incForce" title="Try anyway - it will most likely fail">Launch anyway</button>
          ${alt ? `<button class="btn primary" id="incAlt">${icon("rocket")} Use ${esc(ENGINE_LABEL[alt] || alt)}</button>` : ""}</div>`);
      $("#incForce", el).onclick = () => { close(); launchLocal(path, backend, true); };
      if (alt) $("#incAlt", el).onclick = () => { close(); $("#dlBackend", root).value = alt; launchLocal(path, alt); };
    }
  };
  $("#dlGo", root).onclick = () => {
    const src = readModelSource(root, "dl"); if (!src?.path) return toast("Choose a model");
    launchLocal(src.path, $("#dlBackend", root).value);
  };
  $("#rpGo", root).onclick = async () => {
    const model = $("#rpModel", root).value.trim(); if (!model) return toast("Enter a Hugging Face model id");
    const o = $("#rpGpu", root).selectedOptions[0], n = +$("#rpCount", root).value;
    const reps = Math.min(32, Math.max(1, Math.round(+$("#rpReps", root).value || 1)));
    const ok = await confirmModal(reps > 1 ? `Launch ${reps} paid RunPod pods?` : "Launch a paid RunPod pod?", `This creates <b>${reps > 1 ? `${reps} pods, each with ` : ""}${n}× ${esc(o.textContent.split(" · ")[0])}</b> serving <b>${esc(model)}</b>, billed to your RunPod account at about <b>${money(o.dataset.price * n * reps)}/hour</b> in total until you stop ${reps > 1 ? "them" : "it"} here or on runpod.io.`, reps > 1 ? `Launch ${reps} pods` : "Launch pod", true);
    if (!ok) return;
    try {
      const ep = await api("/api/deploy/runpod", { method: "POST", body: { model, gpu_id: o.value, gpu_count: n, max_model_len: +$("#rpCtx", root).value, quantization: $("#rpQuant", root).value, cloud_type: $("#rpCloud", root).value, volume_gb: +$("#rpVol", root).value, price_hr: o.dataset.price * n * reps, replicas: reps, idle_stop_min: +$("#rpIdle", root).value, expected: h.expected || null } });
      toast(reps > 1 ? `${reps} pods created - booting behind a load balancer` : `Pod ${ep.pod_id} created - booting`, "ok", 7000); renderEps();
    } catch (e) { toastErr(e); }
  };
  $("#epAdd", root).onclick = () => {
    const { el, close } = openModal(`<h2>Add an OpenAI-compatible endpoint</h2>
      <div class="grid g2 mt"><label class="field">Name<input id="eName" placeholder="My server"></label><label class="field">Base URL<input id="eUrl" placeholder="http://localhost:11434/v1"></label>
      <label class="field">Model id<input id="eModel" placeholder="auto-detected if blank"></label><label class="field">API key<input id="eKey" type="password" placeholder="optional"></label></div>
      <div class="row mt" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="eGo">Add</button></div>`);
    $("#eGo", el).onclick = async () => {
      try { await api("/api/endpoints", { method: "POST", body: { name: $("#eName", el).value, base_url: $("#eUrl", el).value, model: $("#eModel", el).value, api_key: $("#eKey", el).value } }); close(); renderEps(); }
      catch (e) { toastErr(e); }
    };
  };
  const renderEps = async () => {
    let eps; try { eps = await api("/api/endpoints"); } catch { return; }
    const box = $("#epList", root); if (!box) return;
    box.innerHTML = eps.map((e) => `<div class="card">
      <div class="row between"><b class="ellipsis">${esc(e.name)}</b>${statusPill(e.status)}</div>
      <div class="chips mt-s"><span class="pill ${e.kind === "runpod" || e.kind === "group" ? "pink" : e.kind === "local" ? "green" : ""}">${e.kind === "group" ? `${(e.replicas || []).length} replicas` : esc(e.kind)}</span><span class="pill">${esc(ENGINE_LABEL[e.backend] || e.backend)}</span>${e.task && e.task !== "chat" ? `<span class="pill ${TASK_TONE[e.task] || ""}">${esc(e.task)}</span>` : ""}${e.price_hr ? `<span class="pill amber">${money(e.price_hr)}/h</span>` : ""}</div>
      <div class="mono small muted mt-s ellipsis">${esc(e.base_url)}</div><div class="small dim ellipsis">${esc(e.model)}</div>
      ${e.detail ? `<div class="small dim mt-s">${esc(e.detail)}</div>` : ""}
      ${e.kind === "group" ? `<div class="chips mt-s">${(e.replicas || []).map((m) => `<span class="pill ${m.status === "ready" ? "green" : m.status === "failed" ? "red" : "amber"}" title="${esc(m.base_url)}">${esc(m.name)}</span>`).join("")}</div>` : ""}
      ${paid(e) ? deployControls(e) : ""}
      ${needsHelp(e) ? `<div class="row mt-s" style="padding:10px 12px;border-radius:12px;background:rgba(239,68,68,.07);border:1px solid rgba(239,68,68,.25)">
        <span class="small grow">${e.status === "error" ? "This deployment failed." : "Still starting after a long time."} Let AI read the logs and fix it.</span>
        <button class="btn sm ai" data-fix="${e.id}" data-name="${esc(e.name)}">${icon("sparkles")} Fix with AI</button></div>` : ""}
      <div class="row mt wrap">${TRY_ROUTE[e.task] ? `<button class="btn sm primary" data-try="${e.id}" ${e.status !== "ready" ? "disabled" : ""}>${icon("bolt")} Try</button>` : ""}
        ${CHAT_TASKS.has(e.task || "chat") ? `<button class="btn sm ${TRY_ROUTE[e.task] ? "" : "primary"}" data-chat="${e.id}" ${e.status !== "ready" ? "disabled" : ""}>${icon("chat")} Chat</button>` : ""}
        ${(e.task || "chat") === "chat" ? `<button class="btn sm" data-bench="${e.id}" ${e.status !== "ready" ? "disabled" : ""} title="Measure real speed under load">${icon("gauge")} Speed test</button>` : ""}
        ${e.job_id ? `<button class="btn sm" data-log="${e.job_id}">${icon("file")} Logs</button>` : ""}
        <button class="btn sm" data-cp="${esc(e.base_url)}">${icon("copy")}</button><div class="grow"></div>
        <button class="btn sm danger" data-stop="${e.id}" data-kind="${e.kind}">${icon("stop")} ${e.kind === "runpod" || e.kind === "group" ? "Terminate" : e.kind === "local" ? "Stop" : "Remove"}</button></div>
    </div>`).join("") || `<div style="grid-column:1/-1" class="card">${empty("rocket", "Nothing deployed yet", "Launch a model locally or on RunPod; it shows up here with a one-click chat.")}</div>`;
    $$("[data-chat]", box).forEach((b) => (b.onclick = () => go("playground", { endpoint: b.dataset.chat })));
    $$("[data-fix]", box).forEach((b) => (b.onclick = () => askAI({ kind: "endpoint", id: b.dataset.fix, title: b.dataset.name, onFixed: renderEps })));
    const byId = Object.fromEntries(eps.map((e) => [e.id, e]));
    $$("[data-bench]", box).forEach((b) => (b.onclick = () => openSpeedTest(byId[b.dataset.bench])));
    $$("[data-try]", box).forEach((b) => (b.onclick = () => openTry(byId[b.dataset.try])));
    $$("[data-scale]", box).forEach((b) => (b.onclick = async () => {
      const e = byId[b.dataset.scale], to = +b.dataset.to, now = replicaCount(e);
      const pod = podPrice(e);
      if (to > now && !(await confirmModal(`Add ${to - now} pod${to - now > 1 ? "s" : ""}?`, `Launches another identical pod for <b>${esc(e.name)}</b>${pod ? `, adding about <b>${money(pod * (to - now))}/hour</b>` : ""}. It joins the load balancer once it has booted (5-20 min).`, "Add pod", true))) return;
      try { await api(`/api/endpoints/${e.id}/scale`, { method: "POST", body: { replicas: to } }); toast(`Scaling ${e.name} to ${to} replica${to > 1 ? "s" : ""}`, "ok"); renderEps(); } catch (err) { toastErr(err); }
    }));
    $$("[data-auto]", box).forEach((b) => (b.onclick = () => openAutoscale(byId[b.dataset.auto], renderEps)));
    $$("[data-idle]", box).forEach((b) => (b.onclick = () => openIdle(byId[b.dataset.idle], renderEps)));
    $$("[data-cp]", box).forEach((b) => (b.onclick = () => copyText(b.dataset.cp)));
    $$("[data-log]", box).forEach((b) => (b.onclick = () => { $("#dConsole", root).style.display = ""; attachConsole($("#dConsole", root), b.dataset.log); }));
    $$("[data-stop]", box).forEach((b) => (b.onclick = async () => {
      if (b.dataset.kind === "runpod" && !(await confirmModal("Terminate pod?", "The pod and its volume are deleted on RunPod and billing stops.", "Terminate", true))) return;
      if (b.dataset.kind === "group" && !(await confirmModal("Terminate all replicas?", "Every pod in this deployment and its volume are deleted on RunPod and billing stops.", "Terminate all", true))) return;
      try { await api(`/api/endpoints/${b.dataset.stop}`, { method: "DELETE" }); renderEps(); } catch (e) { toastErr(e); }
    }));
  };
  const renderCost = async () => {
    let c; try { c = await api("/api/costs"); } catch { return; }
    const bar = $("#costBar", root); if (!bar) return;
    for (const ev of c.events || []) {
      if (ev.t > (S.lastCostEvent || 0)) { S.lastCostEvent = ev.t; if (Date.now() / 1000 - ev.t < 120) toast(ev.text, /stopped|failed|budget/.test(ev.text) ? "err" : "info", 9000); }
    }
    if (!c.running_pods && !c.spent && !c.budget) { bar.innerHTML = ""; return; }
    const pct = c.budget ? Math.min(100, (100 * c.spent) / c.budget) : 0;
    const tone = pct >= 90 ? "var(--red)" : pct >= 70 ? "var(--amber)" : "var(--green)";
    bar.innerHTML = `<div class="card mb"><div class="row between" style="flex-wrap:wrap;gap:10px">
      <div class="row" style="gap:22px;flex-wrap:wrap">
        <div class="stat"><div class="v" style="font-size:22px">${money(c.spent)}</div><div class="s">spent in ${esc(c.month)}${c.budget ? ` of ${money(c.budget)}` : ""}</div></div>
        <div class="stat"><div class="v" style="font-size:22px">${money(c.burn_hr)}<small class="dim">/hr</small></div><div class="s">${c.running_pods} pod${c.running_pods === 1 ? "" : "s"} running now</div></div>
        ${c.hours_left != null ? `<div class="stat"><div class="v" style="font-size:22px;color:${tone}">${c.hours_left >= 48 ? `${(c.hours_left / 24).toFixed(1)} d` : `${c.hours_left.toFixed(1)} h`}</div><div class="s">until the budget is used up</div></div>` : ""}
      </div>
      <div class="small muted" style="text-align:right">${c.budget ? (c.auto_stop ? `<span class="pill green">auto-stop at budget</span>` : `<span class="pill amber">budget warns only</span>`) : `<span class="pill amber">no monthly budget</span>`}
        <a href="#/settings" class="mt-s" style="display:block">Budget & idle settings →</a></div></div>
      ${c.budget ? `<div class="progress mt-s"><i style="width:${pct}%;background:${tone}"></i></div>` : ""}
      ${(c.jobs || []).length ? `<div class="chips mt-s">${c.jobs.map((j) => `<button class="chip" data-cjob="${esc(j.job_id || "")}" data-ctitle="${esc(j.title)}">${icon("cloud")} ${esc(j.title)} · ${j.status === "ready" ? "running" : "booting"} ${Math.round((Date.now() / 1000 - j.created) / 60)} min${j.price_hr ? ` · ${money(j.price_hr)}/hr` : ""}</button>`).join("")}</div>` : ""}</div>`;
    $$("[data-cjob]", bar).forEach((b) => (b.onclick = () => {
      if (!b.dataset.cjob) return;
      const { el } = openDrawer(`<div class="row between"><h2>RunPod job</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>${consoleHTML(b.dataset.ctitle)}`);
      $(".console-body", el).style.height = "calc(100vh - 150px)";
      attachConsole($(".console", el), b.dataset.cjob, { title: b.dataset.ctitle });
    }));
  };
  await Promise.all([renderEps(), renderCost()]);
  every(3000, renderEps);
  every(5000, renderCost);
}

const paid = (e) => e.kind === "group" || (e.kind === "runpod" && !e.group);
const replicaCount = (e) => (e.kind === "group" ? (e.replicas || []).length : 1);
const podPrice = (e) => e.launch?.pod_price_hr || (e.kind === "runpod" ? e.price_hr : (e.price_hr || 0) / Math.max(1, replicaCount(e)));

function deployControls(e) {
  const n = replicaCount(e), a = e.autoscale || {};
  const members = e.kind === "group" ? e.replicas || [] : [e];
  const withMetrics = members.filter((m) => m.metrics && m.metrics.running != null);
  const running = withMetrics.reduce((x, m) => x + (m.metrics.running || 0), 0), waiting = withMetrics.reduce((x, m) => x + (m.metrics.waiting || 0), 0);
  return `<div class="row mt-s" style="gap:8px;flex-wrap:wrap">
      <span class="pill amber" title="Billed since the pod was created">spent ${money(e.spent || 0)}</span>
      <button class="chip" data-idle="${e.id}" title="Change idle auto-stop">${icon("stop")} ${e.idle_stop_min ? `stops after ${e.idle_stop_min} min idle` : "never auto-stops"}</button>
      ${withMetrics.length ? `<span class="pill ${waiting ? "red" : running ? "cyan" : ""}">${running} running · ${waiting} queued</span>` : ""}
    </div>
    <div class="row mt-s" style="gap:8px">
      <span class="small dim">Replicas</span>
      <button class="btn icon sm" data-scale="${e.id}" data-to="${n - 1}" ${n <= 1 || a.enabled ? "disabled" : ""} title="Remove a pod">−</button>
      <b style="min-width:16px;text-align:center">${n}</b>
      <button class="btn icon sm" data-scale="${e.id}" data-to="${n + 1}" ${n >= 32 || a.enabled ? "disabled" : ""} title="Add a pod">+</button>
      <button class="chip ${a.enabled ? "on" : ""}" data-auto="${e.id}">${icon("layers")} ${a.enabled ? `autoscale ${a.min}-${a.max}` : "autoscale off"}</button>
    </div>`;
}

function openIdle(e, after) {
  const { el, close } = openModal(`<h2>Auto-stop ${esc(e.name)}</h2>
    <div class="desc">Terminate ${e.kind === "group" ? "all replicas" : "the pod"} after this long without requests. Requests sent straight to the pod URL count too (read from vLLM's metrics).</div>
    <label class="field mt">When idle for<select id="iMin">${[[0, "Never"], [15, "15 minutes"], [30, "30 minutes"], [60, "1 hour"], [120, "2 hours"], [240, "4 hours"], [480, "8 hours"]].map(([v, l]) => `<option value="${v}" ${v === (e.idle_stop_min || 0) ? "selected" : ""}>${l}</option>`).join("")}</select></label>
    <div class="row mt" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="iGo">Save</button></div>`);
  $("#iGo", el).onclick = async () => {
    try { await api(`/api/endpoints/${e.id}/idle`, { method: "POST", body: { minutes: +$("#iMin", el).value } }); close(); after(); } catch (err) { toastErr(err); }
  };
}

function openAutoscale(e, after) {
  const a = e.autoscale || {}, n = replicaCount(e);
  const target = a.target || e.expected?.max_users_per_replica || 16;
  const { el, close } = openModal(`<h2>${icon("layers")} Autoscale ${esc(e.name)}</h2>
    <div class="desc">Modeler watches vLLM's queue on every replica. It adds a pod when requests start queuing or replicas run over 90% of the target load, and removes one after 15 minutes below 40%. It waits 10 minutes between changes because new pods take a while to boot. Your monthly budget still applies.</div>
    <label class="check mt"><input type="checkbox" id="aOn" ${a.enabled ? "checked" : ""}> Autoscale this deployment</label>
    <div class="grid g3 mt">
      <label class="field">Min replicas<input id="aMin" type="number" min="1" max="32" value="${a.min || 1}"></label>
      <label class="field">Max replicas<input id="aMax" type="number" min="1" max="32" value="${a.max || Math.max(4, n)}"></label>
      <label class="field">Requests per replica<input id="aT" type="number" min="1" value="${target}"><span class="hint">${e.expected?.max_users_per_replica ? "from your capacity plan" : "concurrent requests one pod should carry"}</span></label>
    </div>
    <div class="small muted mt-s">Worst case: <b id="aCost"></b> with every replica running.</div>
    <div class="row mt" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="aGo">Save</button></div>`);
  const cost = () => ($("#aCost", el).textContent = `${money(podPrice(e) * +$("#aMax", el).value)}/hour`);
  $("#aMax", el).oninput = cost; cost();
  $("#aGo", el).onclick = async () => {
    try {
      await api(`/api/endpoints/${e.id}/autoscale`, { method: "POST", body: { enabled: $("#aOn", el).checked, min: +$("#aMin", el).value, max: +$("#aMax", el).value, target: +$("#aT", el).value } });
      close(); toast($("#aOn", el).checked ? "Autoscaling on" : "Autoscaling off", "ok"); after();
    } catch (err) { toastErr(err); }
  };
}

function openSpeedTest(e) {
  const users = e.expected?.users_per_replica ? e.expected.users_per_replica * replicaCount(e) : 4;
  const { el } = openModal(`<div class="row between"><h2>${icon("gauge")} Speed test · ${esc(e.name)}</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="desc">Sends concurrent streaming requests and measures what each user sees. The result is compared with what the capacity planner predicted for this hardware, and you can use it to calibrate the planner.${paid(e) ? " The pod is already billed by the hour; the test adds no extra cost." : ""}</div>
    <div class="grid g4 mt">
      <label class="field">Concurrent users<input id="bU" type="number" min="1" max="256" value="${Math.min(256, users)}"></label>
      <label class="field">Rounds<input id="bR" type="number" min="1" max="10" value="2"></label>
      <label class="field">Prompt tokens<input id="bP" type="number" value="${e.expected?.prompt_tokens || 512}"></label>
      <label class="field">Answer tokens<input id="bM" type="number" value="${Math.min(1024, e.expected?.output_tokens || 256)}"></label>
    </div>
    <div class="row mt" style="justify-content:flex-end"><button class="btn primary" id="bGo">${icon("bolt")} Run test</button></div>
    <div id="bOut" class="mt"></div>`);
  $("#bGo", el).onclick = async () => {
    const out = $("#bOut", el);
    let run;
    try { run = await api(`/api/endpoints/${e.id}/bench`, { method: "POST", body: { users: +$("#bU", el).value, rounds: +$("#bR", el).value, prompt_tokens: +$("#bP", el).value, max_tokens: +$("#bM", el).value } }); }
    catch (err) { return toastErr(err); }
    $("#bGo", el).disabled = true;
    while (run.status === "running") {
      out.innerHTML = `<div class="row small muted"><span class="spinner"></span> ${run.done}/${run.total} requests…</div><div class="progress mt-s"><i style="width:${(100 * run.done) / Math.max(1, run.total)}%"></i></div>`;
      await new Promise((r) => setTimeout(r, 1000));
      try { run = await api(`/api/bench/${run.id}`); } catch (err) { break; }
      if (!document.body.contains(el)) return;
    }
    $("#bGo", el).disabled = false;
    if (run.status !== "done") { out.innerHTML = `<div class="pill red">${esc(run.error || "failed")}</div>`; return; }
    const r = run.result, p = run.prediction && !run.prediction.error ? run.prediction : null;
    const diff = p ? (100 * (r.per_user_tps - p.per_user_tps)) / p.per_user_tps : null;
    const row = (label, m, pr, fmt) => `<tr><td>${label}</td><td><b>${fmt(m)}</b></td><td>${pr == null ? "—" : fmt(pr)}</td></tr>`;
    out.innerHTML = `<div class="table-wrap"><table><thead><tr><th></th><th>Measured</th><th>Planner predicted${p ? ` (${esc(p.hardware)}, ${esc(p.precision)})` : ""}</th></tr></thead><tbody>
      ${row("Speed per user", r.per_user_tps, p?.per_user_tps, (v) => `${v.toFixed(1)} tok/s`)}
      ${row("Slowest 10% of users", r.per_user_tps_p10, null, (v) => `${v.toFixed(1)} tok/s`)}
      ${row("First token (median)", r.ttft_p50_s, p?.ttft_s, (v) => `${(v * 1000).toFixed(0)} ms`)}
      ${row("First token (90th pct)", r.ttft_p90_s, null, (v) => `${(v * 1000).toFixed(0)} ms`)}
      ${row("Total throughput", r.aggregate_tps, null, (v) => `${v.toFixed(0)} tok/s`)}
      </tbody></table></div>
      <div class="small muted mt-s">${r.requests} requests${r.errors ? `, <span style="color:var(--red)">${r.errors} failed</span> (${esc(r.error_samples[0] || "")})` : ""} in ${r.wall_s.toFixed(1)} s.</div>
      ${p ? `<div class="row mt" style="gap:12px"><span class="pill ${Math.abs(diff) < 15 ? "green" : "amber"}">${diff >= 0 ? "+" : ""}${diff.toFixed(0)}% vs prediction</span>
        <span class="small muted grow">${p.factor !== 1 ? `Current calibration for ${esc(p.key)}: ×${p.factor.toFixed(2)} (planner now says ${p.calibrated_tps.toFixed(1)} tok/s). ` : ""}Calibrating makes future plans for <b>${esc(p.key === "local" ? "this computer" : p.hardware)}</b> use your measured speed.</span>
        <button class="btn primary sm" id="bCal">${icon("check")} Calibrate planner</button></div>`
      : `<div class="small dim mt-s">${run.prediction?.error ? `No prediction: ${esc(run.prediction.error)}` : "No planner prediction for this endpoint (custom endpoints don't say what hardware they run on)."}</div>`}`;
    $("#bCal", el)?.addEventListener("click", async () => {
      try { const c = await api("/api/calibration", { method: "POST", body: { run_id: run.id } }); toast(`Planner calibrated: ×${c.factor.toFixed(2)} for ${p.key} (median of ${c.samples.length} test${c.samples.length > 1 ? "s" : ""})`, "ok", 7000); }
      catch (err) { toastErr(err); }
    });
  };
}

// ======================================================================= PLAYGROUND
async function viewPlayground(root) {
  const h = take() || {};
  const eps = await api("/api/endpoints");
  const chatty = (e) => CHAT_TASKS.has(e.task || "chat");
  const ready = eps.filter((e) => e.status === "ready" && chatty(e));
  if (!eps.length) {
    root.innerHTML = `<div class="card">${empty("chat", "No endpoints yet", "Deploy a model (locally or on RunPod) or add an existing OpenAI-compatible endpoint.", `<button class="btn primary" id="toDep">${icon("rocket")} Go to Deploy</button>`)}</div>`;
    $("#toDep", root).onclick = () => go("deploy");
    return;
  }
  const epOptions = (sel) => eps.map((e) => `<option value="${e.id}" ${e.id === sel ? "selected" : ""} ${e.status !== "ready" || !chatty(e) ? "disabled" : ""}>${esc(e.name)} ${!chatty(e) ? `(${e.task} - use Try on Deploy)` : e.status !== "ready" ? `(${e.status})` : ""}</option>`).join("");
  const firstA = h.endpoint || ready[0]?.id;
  const firstB = ready.find((e) => e.id !== firstA)?.id || firstA;
  const stats = (k) => `<div class="card" style="padding:14px"><div class="dim small">LAST RESPONSE <span class="abOnly">· ${k}</span></div>
    <div class="grid g2 mt-s"><div class="stat"><div class="v" id="mTps${k}" style="font-size:22px">—</div><div class="s">tokens/sec</div></div>
    <div class="stat"><div class="v" id="mTtft${k}" style="font-size:22px">—</div><div class="s">first token</div></div></div></div>`;
  const pane = (k) => `<div class="card col ab-pane" data-pane="${k}" style="padding:0;gap:0;overflow:hidden;min-width:0">
      <div class="ab-head row between"><b class="ellipsis" id="pName${k}"></b><span class="small dim" id="pWin${k}"></span></div>
      <div class="chat-log" id="pLog${k}"><div class="empty pEmpty"><div class="big">${icon("sparkles")}</div><h3 style="margin:0;color:var(--text)">Say hello</h3><div class="mt-s">Streaming responses with live speed metrics.</div></div></div></div>`;
  root.innerHTML = `
    <div class="chat">
      <div class="card col chat-side">
        <label class="check"><input type="checkbox" id="pAB" ${h.compare ? "checked" : ""}> Compare two endpoints (A/B)</label>
        <label class="field"><span><span class="abOnly">A · </span>Endpoint</span><select id="pEpA">${epOptions(firstA)}</select></label>
        <label class="field abOnly">B · Endpoint<select id="pEpB">${epOptions(firstB)}</select><span class="hint">e.g. the original vs its quantized version</span></label>
        <label class="field">System prompt<textarea id="pSys" rows="4">You are a helpful assistant.</textarea></label>
        <label class="field">Temperature <span class="hint" id="pTv">0.7</span><input type="range" id="pT" min="0" max="2" step="0.05" value="0.7"></label>
        <label class="field">Max tokens<input type="number" id="pMax" value="1024"></label>
        ${stats("A")}<div class="abOnly">${stats("B")}</div>
        <div class="abOnly small muted" id="pScore"></div>
        <button class="btn" id="pClear">${icon("trash")} Clear chat</button>
      </div>
      <div class="chat-main">
        <div class="ab-panes" id="pPanes">${pane("A")}${pane("B")}</div>
        <div class="card chat-input ab-input"><textarea id="pIn" rows="1" placeholder="Message…  (Shift+Enter for a new line)"></textarea>
          <button class="btn ai lg" id="pAdvice" title="Expert advice based on this conversation">${icon("wand")}<span class="hide-narrow">Expert advice</span></button>
          <button class="btn primary lg" id="pSend" title="Send">${icon("send")}</button></div>
      </div>
    </div>`;
  $("#pT", root).oninput = (e) => ($("#pTv", root).textContent = e.target.value);
  const fit = () => {
    const c = $(".chat", root); if (!c) return;
    const main = c.closest(".main"); const top = c.getBoundingClientRect().top + (main?.scrollTop || 0) - (main?.getBoundingClientRect().top || 0);
    c.style.height = `${Math.max(420, (main?.clientHeight || innerHeight) - top - 22)}px`;
    if (main) main.scrollTop = 0;
  };
  fit(); requestAnimationFrame(fit);
  addEventListener("resize", fit);
  S.cleanups.push(() => removeEventListener("resize", fit));
  const pIn = $("#pIn", root);
  pIn.addEventListener("input", () => { pIn.style.height = "auto"; pIn.style.height = `${Math.min(200, pIn.scrollHeight)}px`; });
  const hist = { A: [], B: [] }, wins = { A: 0, B: 0 }, last = { A: null, B: null };
  let busy = false, ctrls = [];
  const ab = () => $("#pAB", root).checked;
  const epName = (k) => $(`#pEp${k}`, root).selectedOptions[0]?.textContent.trim() || "";
  const layout = () => {
    const on = ab();
    $$(".abOnly", root).forEach((x) => (x.style.display = on ? "" : "none"));
    $("#pPanes", root).classList.toggle("two", on);
    $('[data-pane="B"]', root).style.display = on ? "" : "none";
    $$(".ab-head", root).forEach((x) => (x.style.display = on ? "" : "none"));
    ["A", "B"].forEach((k) => ($(`#pName${k}`, root).textContent = `${k} · ${epName(k)}`));
  };
  $("#pAB", root).onchange = layout; $("#pEpA", root).onchange = layout; $("#pEpB", root).onchange = layout;
  layout();
  const bubble = (k, role, text = "") => {
    const log = $(`#pLog${k}`, root);
    const placeholder = $(".pEmpty", log);
    if (placeholder) placeholder.outerHTML = "";
    const d = document.createElement("div"); d.className = `msg ${role}`; d.textContent = text; log.appendChild(d); log.scrollTop = log.scrollHeight; return d;
  };
  const follow = (log) => { if (log.scrollHeight - log.scrollTop - log.clientHeight < 120) log.scrollTop = log.scrollHeight; };
  const clearVotes = () => $$("[data-vote]", root).forEach((x) => (x.parentElement.outerHTML = ""));
  $("#pClear", root).onclick = () => {
    hist.A = []; hist.B = []; wins.A = wins.B = 0; last.A = last.B = null;
    ["A", "B"].forEach((k) => { $(`#pLog${k}`, root).innerHTML = ""; $(`#pWin${k}`, root).textContent = ""; });
    $("#pScore", root).textContent = "";
  };

  const stream = async (k, endpointId, messages, out, signal) => {
    const t0 = performance.now(); let first = null, n = 0, acc = "";
    try {
      const res = await fetch("/api/chat", { method: "POST", signal, headers: { "content-type": "application/json", "x-modeler-token": TOKEN },
        body: JSON.stringify({ endpoint_id: endpointId, messages, temperature: +$("#pT", root).value, max_tokens: +$("#pMax", root).value }) });
      if (!res.ok) throw new Error((await res.json()).detail || `HTTP ${res.status}`);
      const reader = res.body.getReader(), dec = new TextDecoder(); let buf = "";
      while (true) {
        const { value, done } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n"); buf = parts.pop();
        for (const p of parts) {
          const data = p.replace(/^data:\s?/, "").trim();
          if (!data || data === "[DONE]") continue;
          let j; try { j = JSON.parse(data); } catch { continue; }
          if (j.error) throw new Error(j.error);
          const delta = j.choices?.[0]?.delta?.content ?? j.choices?.[0]?.text ?? "";
          if (delta) { if (first == null) first = performance.now(); n++; acc += delta; out.textContent = acc; follow(out.parentElement); }
        }
      }
    } catch (e) { if (e.name !== "AbortError") out.innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`; }
    const dt = first ? (performance.now() - first) / 1000 : 0;
    const r = { acc, n, tps: dt > 0 ? n / dt : 0, ttft: first ? (first - t0) / 1000 : null };
    if (acc) last[k] = { tokens_per_sec: +r.tps.toFixed(1), first_token_s: r.ttft != null ? +r.ttft.toFixed(2) : null, chunks: n, total_s: +((performance.now() - t0) / 1000).toFixed(2) };
    if (acc) {
      hist[k].push({ role: "assistant", content: acc });
      const st = document.createElement("span"); st.className = "stats"; st.textContent = `${n} chunks · ${r.tps.toFixed(1)} tok/s · first token ${r.ttft.toFixed(2)}s`; out.appendChild(st);
      $(`#mTps${k}`, root).textContent = r.tps.toFixed(1); $(`#mTtft${k}`, root).textContent = `${r.ttft.toFixed(2)}s`;
    } else hist[k].pop();  // drop the unanswered user turn so the histories stay aligned
    return r;
  };

  const send = async () => {
    if (busy) { ctrls.forEach((c) => c.abort()); return; }
    const text = $("#pIn", root).value.trim(); if (!text) return;
    const sides = ab() ? ["A", "B"] : ["A"];
    $("#pIn", root).value = "";
    clearVotes();
    busy = true; $("#pSend", root).innerHTML = icon("stop");
    const sys = $("#pSys", root).value.trim();
    ctrls = sides.map(() => new AbortController());
    const results = await Promise.all(sides.map((k, i) => {
      hist[k].push({ role: "user", content: text }); bubble(k, "user", text);
      const out = bubble(k, "assistant"); out.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';
      return stream(k, $(`#pEp${k}`, root).value, [...(sys ? [{ role: "system", content: sys }] : []), ...hist[k]], out, ctrls[i].signal);
    }));
    if (sides.length === 2 && results.every((r) => r.acc)) {
      sides.forEach((k) => {
        const row = document.createElement("div"); row.className = "row"; row.style.cssText = "align-self:flex-start;gap:6px";
        row.innerHTML = `<button class="chip" data-vote="${k}">${icon("heart")} ${k} is better</button>`;
        $(`#pLog${k}`, root).appendChild(row);
      });
      $$("[data-vote]", root).forEach((b) => (b.onclick = () => {
        wins[b.dataset.vote]++;
        clearVotes();
        ["A", "B"].forEach((k) => ($(`#pWin${k}`, root).textContent = `${wins[k]} vote${wins[k] === 1 ? "" : "s"}`));
        $("#pScore", root).innerHTML = `Your votes: <b>A ${wins.A}</b> · <b>B ${wins.B}</b>`;
      }));
      const [a, b] = results;
      const pct = a.tps ? (100 * (b.tps - a.tps)) / a.tps : 0;
      $("#pScore", root).innerHTML = `Your votes: <b>A ${wins.A}</b> · <b>B ${wins.B}</b><br>Last answer: B was <b>${Math.abs(pct).toFixed(0)}%</b> ${pct >= 0 ? "faster" : "slower"} than A.`;
    }
    busy = false; $("#pSend", root).innerHTML = icon("send");
  };
  $("#pSend", root).onclick = send;
  $("#pAdvice", root).onclick = () => {
    const sides = ab() ? ["A", "B"] : ["A"];
    if (!sides.some((k) => hist[k].length)) return toast("Chat with the model first - the advice is based on the conversation.");
    openAdvice({
      system_prompt: $("#pSys", root).value, temperature: +$("#pT", root).value, max_tokens: +$("#pMax", root).value,
      votes: ab() ? { ...wins } : null,
      sides: sides.map((k) => ({ label: k, endpoint_id: $(`#pEp${k}`, root).value, messages: hist[k], metrics: last[k] })),
    }, {
      system: (text) => { $("#pSys", root).value = text; toast("System prompt updated", "ok"); },
      settings: (o) => {
        if (o.temperature != null) { $("#pT", root).value = o.temperature; $("#pTv", root).textContent = o.temperature; }
        if (o.max_tokens != null) $("#pMax", root).value = o.max_tokens;
        toast("Settings applied", "ok");
      },
    });
  };
  $("#pIn", root).onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } };
}

/** Stream expert advice about a Playground session into a modal; offer to apply a suggested system prompt / settings. */
function openAdvice(body, apply) {
  const { el, close } = openModal(`<div class="row between"><h2>${icon("wand")} Expert advice</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="muted small">Based on this conversation, your settings, the speed and the model.</div>
    <div class="adv-out md mt" id="advOut"><div class="row small muted"><span class="spinner"></span> Reading the conversation…</div></div>
    <div class="row wrap mt-s" id="advApply"></div>
    <div class="input-group mt"><input id="advQ" placeholder="Ask something specific (e.g. how do I make answers shorter?)"><button class="btn ai" id="advAsk">${icon("send")} Ask</button></div>
    <div class="dim small mt-s" id="advProv"></div>`);
  let ctrl = null;
  const run = async (question = "") => {
    ctrl?.abort(); ctrl = new AbortController();
    const out = $("#advOut", el), applyBox = $("#advApply", el);
    applyBox.innerHTML = "";
    out.innerHTML = `<div class="row small muted"><span class="spinner"></span> Reading the conversation…</div>`;
    let acc = "", raf = 0;
    const paint = () => { raf = 0; out.innerHTML = md(acc); wireMarkdown(out); };
    try {
      const res = await fetch("/api/helper/advice", { method: "POST", signal: ctrl.signal,
        headers: { "content-type": "application/json", "x-modeler-token": TOKEN }, body: JSON.stringify({ ...body, question }) });
      if (!res.ok) { const j = await res.json().catch(() => ({})); throw new Error(j.detail || `HTTP ${res.status}`); }
      const reader = res.body.getReader(), dec = new TextDecoder(); let buf = "";
      while (true) {
        const { value, done } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n"); buf = parts.pop();
        for (const p of parts) {
          const data = p.replace(/^data:\s?/, "").trim();
          if (!data || data === "[DONE]") continue;
          let j; try { j = JSON.parse(data); } catch { continue; }
          if (j.error) throw new Error(j.error);
          if (j.provider) $("#advProv", el).textContent = `Answered by ${String(j.provider).startsWith("endpoint:") ? "your endpoint" : j.provider}`;
          if (j.t) { acc += j.t; if (!raf) raf = requestAnimationFrame(paint); }
        }
      }
      cancelAnimationFrame(raf); paint();
    } catch (e) {
      if (e.name === "AbortError") return;
      out.innerHTML = /Gemini API key|provider/i.test(e.message)
        ? `<div class="small muted">Add a Gemini API key in <a href="#/settings">Settings</a>, or pick one of your endpoints in the Ask AI menu, to get advice.</div>`
        : `<div class="small" style="color:var(--red)">${esc(e.message)}</div>`;
      return;
    }
    const sys = acc.match(/```system[ \t]*\n([\s\S]*?)```/);
    const set = acc.match(/```settings[ \t]*\n([\s\S]*?)```/);
    let settings = null; try { settings = set ? JSON.parse(set[1]) : null; } catch { /* ignore */ }
    if (sys) applyBox.insertAdjacentHTML("beforeend", `<button class="btn sm primary" id="advSys">${icon("check")} Use the suggested system prompt</button>`);
    if (settings) applyBox.insertAdjacentHTML("beforeend", `<button class="btn sm" id="advSet">${icon("check")} Apply ${esc(Object.entries(settings).map(([k, v]) => `${k.replace("_", " ")} ${v}`).join(", "))}</button>`);
    $("#advSys", el)?.addEventListener("click", (ev) => { apply.system(sys[1].trim()); ev.currentTarget.disabled = true; });
    $("#advSet", el)?.addEventListener("click", (ev) => { apply.settings(settings); ev.currentTarget.disabled = true; });
  };
  $("#advAsk", el).onclick = () => run($("#advQ", el).value.trim());
  $("#advQ", el).onkeydown = (e) => { if (e.key === "Enter") run($("#advQ", el).value.trim()); };
  $$("[data-close]", el).forEach((b) => b.addEventListener("click", () => ctrl?.abort()));
  run();
  return close;
}

// ======================================================================= SETTINGS
async function viewSettings(root) {
  const [s, sys, cal] = await Promise.all([api("/api/settings"), api("/api/system"), api("/api/calibration").catch(() => ({}))]);
  S.settings = s;
  const secret = (k, label, help, link) => `<label class="field">${label} ${s[k].set ? `<span class="pill green">set ${esc(s[k].hint)}</span>` : '<span class="pill">not set</span>'}
    <div class="input-group"><input type="password" data-secret="${k}" placeholder="${s[k].set ? "•••••••• (leave blank to keep)" : "paste key"}" autocomplete="off">
    ${s[k].set ? `<button class="btn" data-clear="${k}">Clear</button>` : ""}</div><span class="hint">${help} ${link ? `<a href="${link}" target="_blank">Get a key ↗</a>` : ""}</span></label>`;
  root.innerHTML = `
    <div class="grid g2" style="align-items:start">
      <div class="col" style="gap:18px">
        <div class="card col" style="gap:14px"><h3>${icon("lock")} API keys</h3><div class="desc" style="margin:0">Stored only on this machine, in the <b>${esc(s.secret_store)}</b>${s.secret_store === "settings file" ? " (~/.modeler/settings.json, permissions 600) - no system keychain was found" : ""}.</div>
          ${secret("hf_token", "Hugging Face token", "Needed for gated/private models.", "https://huggingface.co/settings/tokens")}
          ${secret("gemini_api_key", "Gemini API key", "Powers quick analysis & capacity plans.", "https://aistudio.google.com/apikey")}
          ${secret("runpod_api_key", "RunPod API key", "Live GPU prices and one-click pods.", "https://www.runpod.io/console/user/settings")}
          <label class="field">Gemini model<input data-k="gemini_model" value="${esc(s.gemini_model)}"></label>
        </div>
        <div class="card col" style="gap:14px"><h3>${icon("code")} Coding agents</h3>
          <label class="field">Default agent<select data-k="default_agent">${[["claude", "Claude Code"], ["codex", "OpenAI Codex CLI"], ["gemini", "Gemini CLI"]].map(([v, l]) => `<option value="${v}" ${s.default_agent === v ? "selected" : ""}>${l}</option>`).join("")}</select></label>
          <label class="field">Agent permissions <span class="hint">Claude Code and Gemini CLI</span><select data-k="claude_permission_mode">${PERM_MODES.map(([m, l]) => `<option value="${m}" ${m === s.claude_permission_mode ? "selected" : ""}>${l}</option>`).join("")}</select>
            <span class="hint">"Edit files, no shell" may change files in the chosen folder but not run commands.</span></label>
          <label class="field">Gemini CLI model <span class="hint">empty = the CLI's default (auto)</span><input data-k="gemini_cli_model" value="${esc(s.gemini_cli_model || "")}" placeholder="e.g. gemini-2.5-pro"></label>
        </div>
      </div>
      <div class="col" style="gap:18px">
        <div class="card col glow" style="gap:14px"><h3>${icon("palette")} Appearance</h3>
          <div class="tabs" id="sMode">${[["light", "sun", "Light"], ["dark", "moon", "Dark"], ["auto", "settings", "Match macOS"]].map(([m, ic, l]) => `<button data-mode="${m}" class="${uiPrefs().mode === m ? "on" : ""}">${icon(ic)} ${l}</button>`).join("")}</div>
          <div class="swatches" id="sPal">${Object.entries(PALETTES).map(([k, p]) => {
            const bg = p.c ? `linear-gradient(120deg, rgb(${p.c[0]}), rgb(${p.c[1]}))` : `linear-gradient(90deg, ${["home", "discover", "library", "analyze", "quantize", "deploy", "playground"].map((x, i, arr) => `rgb(${SECTION[x][0]}) ${(100 * i) / (arr.length - 1)}%`).join(", ")})`;
            return `<div class="swatch ${uiPrefs().palette === k ? "on" : ""}" data-pal="${k}"><i style="background:${bg}"></i>${p.label}${p.hint ? `<div class="dim small" style="font-weight:500">${p.hint}</div>` : ""}</div>`;
          }).join("")}</div>
        </div>
        <div class="card col" style="gap:14px"><h3>${icon("download")} Downloads</h3>
          <label class="field">Default download folder<div class="input-group"><input data-k="download_dir" id="sDir" value="${esc(s.download_dir)}"><button class="btn" id="sDirPick">${icon("folder")}</button></div></label>
          <div class="grid g2"><label class="field">Parallel downloads<input type="number" min="1" max="8" data-k="max_concurrent_downloads" value="${s.max_concurrent_downloads}"></label>
          <label class="field">Hugging Face endpoint<input data-k="hf_endpoint" value="${esc(s.hf_endpoint)}"></label></div>
          <div class="grid g2"><label class="field">Connections per large file<input type="number" min="1" max="16" data-k="parallel_connections" value="${s.parallel_connections}"><span class="hint">files over 64 MB download in pieces; 1 = off</span></label>
          <label class="check" style="align-self:center"><input type="checkbox" data-k="reuse_hf_cache" ${s.reuse_hf_cache ? "checked" : ""}> Reuse files already in the Hugging Face cache</label></div>
          <label class="check"><input type="checkbox" data-k="verify_checksums" ${s.verify_checksums ? "checked" : ""}> Verify SHA-256 checksums after download</label>
          <label class="field">llama.cpp folder <span class="hint">optional - auto-cloned to ~/.modeler/llama.cpp</span><div class="input-group"><input data-k="llama_cpp_dir" id="sLl" value="${esc(s.llama_cpp_dir)}"><button class="btn" id="sLlPick">${icon("folder")}</button></div></label>
        </div>
        <div class="card col glow" style="gap:14px"><h3>${icon("update")} Updates</h3>
          <div class="desc" style="margin:0">Modeler checks this folder for a newer <span class="mono">Modeler-x.y.z.dmg</span> / <span class="mono">.AppImage</span>. Running v<b>${esc(sys.version)}</b>.</div>
          <label class="field">Updates folder<div class="input-group"><input data-k="update_dir" id="sUp" value="${esc(s.update_dir)}" placeholder="${esc(s.update_dir_default)}"><button class="btn" id="sUpPick">${icon("folder")}</button></div></label>
          <label class="field">GitHub repository <span class="hint">optional · owner/name - also checks its latest release</span><input data-k="update_github_repo" value="${esc(s.update_github_repo || "")}" placeholder="you/modeler"></label>
          <label class="check"><input type="checkbox" data-k="auto_check_updates" ${s.auto_check_updates ? "checked" : ""}> Check automatically</label>
          <div class="row"><button class="btn" id="sCheck">${icon("refresh")} Check now</button><span id="sUpRes" class="small muted"></span></div>
        </div>
        <div class="card col" style="gap:14px"><h3>${icon("cloud")} RunPod cost guard</h3>
          <div class="grid g2"><label class="field">Monthly budget ($) <span class="hint">0 = no cap</span><input type="number" min="0" step="1" data-k="monthly_budget" value="${s.monthly_budget}"></label>
          <label class="field">Auto-stop new pods when idle<select data-k="idle_stop_minutes">${[[0, "Never"], [15, "after 15 min"], [30, "after 30 min"], [60, "after 1 hour"], [120, "after 2 hours"], [240, "after 4 hours"]].map(([v, l]) => `<option value="${v}" ${v === s.idle_stop_minutes ? "selected" : ""}>${l}</option>`).join("")}</select></label></div>
          <label class="check"><input type="checkbox" data-k="budget_auto_stop" ${s.budget_auto_stop ? "checked" : ""}> Terminate all pods when the monthly budget is used up</label>
          <div class="small dim" style="margin-top:-8px">When off, the budget only blocks new launches and scale-ups.</div>
          <div class="small dim">Spend counts every pod from creation to termination at the price shown when it was launched. Check runpod.io for exact billing.</div>
        </div>
        <div class="card col" style="gap:10px"><h3>${icon("gauge")} Planner calibration</h3>
          ${Object.keys(cal).length ? `<div class="table-wrap"><table><thead><tr><th>Hardware</th><th>Speed vs prediction</th><th>Tests</th><th></th></tr></thead><tbody>${Object.entries(cal).map(([k, v]) => `<tr><td class="mono">${esc(k)}</td><td><b>×${v.factor.toFixed(2)}</b></td><td>${v.samples.length}</td><td><button class="btn sm ghost" data-uncal="${esc(k)}">Reset</button></td></tr>`).join("")}</tbody></table></div>`
            : `<div class="small muted">Not calibrated yet. Run a <b>Speed test</b> on a deployed endpoint (Deploy page) and press <i>Calibrate planner</i>; capacity plans then use your measured speed for that GPU.</div>`}
        </div>
        <div class="card"><h3>${icon("cpu")} This machine</h3><div class="chips mt-s">${Object.entries(sys.tools).map(([t, ok]) => `<span class="pill ${ok ? "green" : ""}">${esc(t)}</span>`).join("")}</div>
          <div class="small muted mt-s">${esc(sys.cpu)} · ${sys.ram_gb} GB · ${esc(sys.os)} ${esc(sys.os_version)}</div></div>
      </div>
    </div>
    <div class="row mt" style="justify-content:flex-end"><button class="btn primary lg" id="sSave">${icon("check")} Save settings</button></div>`;
  bindPicker($("#sDirPick", root), $("#sDir", root));
  $$("#sMode [data-mode]", root).forEach((b) => (b.onclick = () => {
    setUiPrefs({ mode: b.dataset.mode });
    $$("#sMode [data-mode]", root).forEach((x) => x.classList.toggle("on", x === b));
  }));
  $$("#sPal [data-pal]", root).forEach((b) => (b.onclick = () => {
    setUiPrefs({ palette: b.dataset.pal });
    $$("#sPal [data-pal]", root).forEach((x) => x.classList.toggle("on", x === b));
  }));
  bindPicker($("#sLlPick", root), $("#sLl", root));
  bindPicker($("#sUpPick", root), $("#sUp", root));
  const cleared = new Set();
  $$("[data-clear]", root).forEach((b) => (b.onclick = () => { cleared.add(b.dataset.clear); b.textContent = "Will clear"; b.disabled = true; }));
  $("#sSave", root).onclick = async () => {
    const patch = {};
    $$("[data-k]", root).forEach((i) => (patch[i.dataset.k] = i.type === "checkbox" ? i.checked : i.type === "number" || i.dataset.k === "idle_stop_minutes" ? +i.value : i.value));
    $$("[data-secret]", root).forEach((i) => { if (i.value.trim()) patch[i.dataset.secret] = i.value.trim(); else if (cleared.has(i.dataset.secret)) patch[i.dataset.secret] = ""; });
    try { S.settings = await api("/api/settings", { method: "POST", body: patch }); toast("Settings saved", "ok"); viewSettings(root); checkUpdates(true); }
    catch (e) { toastErr(e); }
  };
  $$("[data-uncal]", root).forEach((b) => (b.onclick = async () => { await api(`/api/calibration?key=${encodeURIComponent(b.dataset.uncal)}`, { method: "DELETE" }); toast("Calibration reset", "ok"); viewSettings(root); }));
  $("#sCheck", root).onclick = async () => {
    const r = await checkUpdates(true);
    $("#sUpRes", root).textContent = r?.available ? `v${r.latest} available` : r?.remote ? `v${r.remote.latest} available on GitHub` : r?.error && !r?.remote_error ? `${r.error}: ${r.folder}` : `Up to date${r?.latest ? ` (newest in folder: v${r.latest})` : ""}${r?.remote_error ? ` · GitHub: ${r.remote_error}` : ""}`;
  };
}

// ======================================================================= updates & chrome
async function checkUpdates(force = false) {
  if (!force && S.settings && !S.settings.auto_check_updates) return null;
  let r;
  try { r = await api("/api/update/check"); } catch { return null; }
  const b = $("#updateBanner");
  if (r.available) {
    b.innerHTML = `<span class="dot"></span><div class="grow"><b>Modeler v${esc(r.latest)} is available</b> <span class="muted">- you're on v${esc(r.current)} · ${fmtBytes(r.size)} · ${esc(r.file.split("/").pop())}</span></div>
      <button class="btn sm ghost" id="upLater">Later</button><button class="btn sm primary" id="upGo">${icon("update")} Update & restart</button>`;
    b.classList.add("show");
    $("#upLater").onclick = () => b.classList.remove("show");
    $("#upGo").onclick = async () => {
      const ok = await confirmModal(`Update to v${r.latest}?`, `Modeler will close, replace itself with <span class="mono">${esc(r.file.split("/").pop())}</span> and reopen. Running downloads pause and resume automatically after the restart.${r.packaged ? "" : "<br><br><b>Note:</b> you're running from source, so the app will be installed to /Applications (or ~/Applications on Linux)."}`, "Update & restart");
      if (!ok) return;
      try {
        await api("/api/update/install", { method: "POST" });
        document.body.innerHTML = `<div style="display:grid;place-items:center;height:100vh;color:var(--muted);font:16px -apple-system"><div style="text-align:center"><div class="spinner" style="width:36px;height:36px"></div><p>Installing v${esc(r.latest)} - Modeler will reopen in a moment…</p></div></div>`;
      } catch (e) { toastErr(e); }
    };
  } else if (r.remote) {
    const rem = r.remote;
    const job = rem.downloading ? (await api("/api/downloads").catch(() => [])).find((j) => j.id === rem.downloading) : null;
    const pct = job?.total ? (100 * job.downloaded) / job.total : 0;
    b.innerHTML = `<span class="dot"></span><div class="grow"><b>Modeler v${esc(rem.latest)} is on GitHub</b> <span class="muted">- you're on v${esc(r.current)} · ${fmtBytes(rem.size)}${job ? ` · downloading ${pct.toFixed(0)}%${job.status === "waiting_network" ? " (waiting for network)" : ""}` : ""}</span>
      ${rem.html_url ? `<a href="${esc(rem.html_url)}" target="_blank" class="small">release notes ↗</a>` : ""}</div>
      <button class="btn sm ghost" id="upLater">Later</button>${job ? "" : `<button class="btn sm primary" id="upDl">${icon("download")} Download update</button>`}`;
    b.classList.add("show");
    $("#upLater").onclick = () => { b.classList.remove("show"); clearInterval(S.updPoll); };
    $("#upDl")?.addEventListener("click", async () => {
      try { await api("/api/update/download", { method: "POST" }); toast("Downloading the update - it resumes by itself if the connection drops", "ok"); checkUpdates(true); }
      catch (e) { toastErr(e); }
    });
    clearInterval(S.updPoll);
    if (job) S.updPoll = setInterval(() => checkUpdates(true), 3000);  // switches to "Update & restart" when done
  } else b.classList.remove("show");
  if (r.available) clearInterval(S.updPoll);
  return r;
}

async function updateNetwork() {
  try {
    const r = await api("/api/network");
    $("#netPill").className = `pill ${r.online ? "green" : "red live"}`;
    $("#netPill").innerHTML = `<span class="d"></span>${r.online ? "online" : "offline"}`;
  } catch { /* ignore */ }
}
async function updateSidebar() {
  try {
    const d = await api("/api/downloads");
    const active = d.filter((j) => ["downloading", "waiting_network", "queued", "verifying"].includes(j.status));
    const badge = $('#nav a[data-v="downloads"] .count');
    if (badge) { badge.textContent = active.length; badge.style.display = active.length ? "" : "none"; }
    const sp = active.reduce((a, j) => a + (j.speed || 0), 0);
    const sys = S.system;
    $("#sidefoot").innerHTML = `<div class="row"><b>${esc((sys?.cpu || "").replace("Apple ", ""))}</b><span class="dim">v${esc(sys?.version || "")}</span></div>
      <div class="row mt-s"><span>${sys?.accelerator?.usable_gb ?? "—"} GB for models</span><span>${active.length ? `${fmtBytes(sp)}/s ↓` : "idle"}</span></div>`;
  } catch { /* ignore */ }
}

const VIEWS = {
  home: viewHome, discover: viewDiscover, downloads: viewDownloads, library: viewLibrary, analyze: viewAnalyze,
  assistant: viewAssistant, quantize: viewQuantize, designer: (root, ctx) => renderDesigner(root, ctx, { api, go, take, loadLibrary, openCloudRun }),
  deploy: viewDeploy, playground: viewPlayground, settings: viewSettings,
  data: (root, ctx) => renderData(root, ctx, { go, take, openCloudRun }),
  train: (root, ctx) => renderTrain(root, ctx, { go, take, openCloudRun, openInsight, loadLibrary, modelSourceHTML, wireModelSource, readModelSource, system: () => S.system }),
};

async function route() {
  const id = (location.hash.match(/^#\/(\w+)/) || [])[1] || "home";
  const view = VIEWS[id] ? id : "home";
  S.timers.forEach(clearInterval); S.timers = [];
  S.cleanups.forEach((f) => { try { f(); } catch { /* */ } }); S.cleanups = [];
  const nav = NAV.find((n) => n.id === view);
  $("#title").textContent = nav.label;
  $("#subtitle").textContent = nav.sub;
  $("#pageIc").innerHTML = icon(nav.icon);
  S.page = view;
  applyTheme(view);
  $("#topActions").innerHTML = "";
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.v === view));
  const root = $("#view");
  root.innerHTML = '<div class="skeleton" style="height:200px"></div>';
  root.style.animation = "none"; void root.offsetWidth; root.style.animation = "";
  $("#main").scrollTop = 0;
  const ctx = { actions: (html) => ($("#topActions").innerHTML = html), onLeave: (f) => S.cleanups.push(f), every };
  try { await VIEWS[view](root, ctx); }
  catch (e) { root.innerHTML = `<div class="card">${empty("x", "Something went wrong", esc(e.message))}</div>`; console.error(e); }
}

async function boot() {
  $("#nav").innerHTML = NAV.map((n) => n.group !== undefined
    ? (n.group ? `<div class="nav-label">${n.group}</div>` : '<div style="height:12px"></div>')
    : `<a href="#/${n.id}" data-v="${n.id}"><span class="ni">${icon(n.icon)}</span><span>${n.label}</span>${n.id === "downloads" ? '<span class="count" style="display:none">0</span>' : ""}</a>`).join("");
  try {
    [S.system, S.settings] = await Promise.all([api("/api/system"), api("/api/settings")]);
  } catch (e) {
    $("#view").innerHTML = `<div class="card">${empty("lock", "Can't reach the Modeler backend", esc(e.message) + "<br>Restart the app.")}</div>`;
    return;
  }
  if (S.settings.ui_mode && !localStorage.getItem("modeler-ui")) setUiPrefs({ mode: S.settings.ui_mode, palette: S.settings.ui_palette || "vivid" }, false);
  applyTheme();
  document.addEventListener("pointermove", (e) => {  // soft spotlight that follows the pointer over cards
    const c = e.target.closest?.(".card"); if (!c) return;
    const r = c.getBoundingClientRect();
    c.style.setProperty("--mx", `${e.clientX - r.left}px`); c.style.setProperty("--my", `${e.clientY - r.top}px`);
  }, { passive: true });
  initHelper({ api, go, page: () => S.page || "home" });
  window.addEventListener("hashchange", route);
  route();
  updateNetwork(); updateSidebar(); checkUpdates();
  setInterval(updateNetwork, 8000);
  setInterval(updateSidebar, 2000);
  setInterval(() => checkUpdates(), 30 * 60 * 1000);
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "k") { e.preventDefault(); go("discover"); setTimeout(() => $("#q")?.focus(), 120); }
    if (e.key === "Escape") { $("#drawer").classList.remove("show"); $("#drawerBg").classList.remove("show"); $("#modal").classList.remove("show"); $("#modalBg").classList.remove("show"); }
  });
}
boot();
