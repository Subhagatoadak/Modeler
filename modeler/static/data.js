// Data Studio: datasets (import, edit, merge, split, convert), knowledge curation, AI synthetic data and code generators.
import {
  api, $, $$, esc, icon, toast, toastErr, openModal, confirmModal, bindPicker, pickPath, fmtBytes, fmtNum, ago, md, wireMarkdown,
} from "./core.js";
import { trackJob, doneBar, fmtBadgeDs, FORMAT_LABEL } from "./studio.js";

let D; // deps from app.js: {go, take, openCloudRun}

export async function renderData(root, ctx, deps) {
  D = deps;
  const h = D.take() || {};
  let tab = h.tab || "datasets";
  root.innerHTML = `
    <div class="row between wrap mb">
      <div class="tabs" id="dsTabs">
        <button data-t="datasets">${icon("database")} Datasets</button>
        <button data-t="knowledge">${icon("library")} Knowledge curation</button>
        <button data-t="synth">${icon("sparkles")} AI generation</button>
        <button data-t="code">${icon("code")} Code generators</button>
      </div>
      <div class="small muted" id="dsRoot"></div>
    </div>
    <div id="dsBody"></div>`;
  const show = (t, hand = {}) => {
    tab = t;
    $$("#dsTabs button", root).forEach((b) => b.classList.toggle("on", b.dataset.t === t));
    const body = $("#dsBody", root);
    ({ datasets: viewDatasets, knowledge: viewKnowledge, synth: viewSynth, code: viewCode })[t](body, hand, show);
  };
  $$("#dsTabs button", root).forEach((b) => (b.onclick = () => show(b.dataset.t)));
  show(tab, h);
}

const listDatasets = () => api("/api/datasets");
const dsOptions = (list, sel = "", filter = null) => list.map((d) => `<option value="${esc(d.name)}" ${d.name === sel ? "selected" : ""} ${filter && !filter(d) ? "disabled" : ""}>${esc(d.name)} · ${fmtNum(d.rows)} rows · ${esc(FORMAT_LABEL[d.format] || d.format)}</option>`).join("");

// ======================================================================= datasets
async function viewDatasets(box, h, show) {
  box.innerHTML = `<div class="skeleton" style="height:220px"></div>`;
  let data;
  try { data = await listDatasets(); } catch (e) { box.innerHTML = `<div class="card">${esc(e.message)}</div>`; return; }
  $("#dsRoot").textContent = data.root;
  const sel = new Set();
  const render = () => {
    const list = data.datasets;
    box.innerHTML = `
      <div class="card glow">
        <div class="row between wrap" style="gap:10px">
          <div><h3>${icon("database")} Your training data</h3><div class="desc" style="margin:0">JSONL datasets for fine-tuning, preference tuning, classifiers and knowledge. Everything here can be edited, curated and used on the Train page.</div></div>
          <div class="row wrap" style="gap:8px">
            <button class="btn" id="dsImport">${icon("download")} Import file</button>
            <button class="btn" id="dsPaste">${icon("copy")} Paste / drop</button>
            <button class="btn" id="dsHF">${icon("search")} From Hugging Face</button>
            <button class="btn primary" id="dsNew">${icon("plus")} New dataset</button>
          </div>
        </div>
        <div class="drop-zone mt" id="dsDrop">${icon("download")} Drop .jsonl, .json, .csv, .tsv or .txt files here</div>
      </div>
      ${sel.size >= 2 ? `<div class="card mt row between wrap"><span>${sel.size} selected</span><div class="row" style="gap:8px"><button class="btn" id="dsMerge">${icon("layers")} Merge</button><button class="btn ghost" id="dsUnsel">Clear</button></div></div>` : ""}
      <div class="grid auto mt">${list.map((d, i) => `
        <div class="card hover ds-card" data-i="${i}">
          <div class="row between"><label class="check" data-stop><input type="checkbox" data-sel="${esc(d.name)}" ${sel.has(d.name) ? "checked" : ""}></label>
            <div class="name grow ellipsis">${esc(d.name)}</div>${fmtBadgeDs(d.format)}</div>
          <div class="row wrap small muted mt-s" style="gap:12px"><span><b style="color:var(--text)">${fmtNum(d.rows)}</b> rows</span><span>${fmtBytes(d.size)}</span><span>${esc(ago(d.modified))}</span></div>
          <div class="dim small ellipsis mt-s">${esc(d.meta?.source || "")}</div>
          <div class="chips mt-s">${(d.fields || []).slice(0, 6).map((f) => `<span class="pill mono">${esc(f)}</span>`).join("")}</div>
        </div>`).join("") || `<div class="card" style="grid-column:1/-1">${emptyBox("database", "No datasets yet", "Import a file, paste rows, pull a Hugging Face dataset, curate your documents on Knowledge curation, or generate data with AI or code.")}</div>`}
      </div>`;
    $$(".ds-card", box).forEach((c) => (c.onclick = (e) => { if (e.target.closest("[data-stop]")) return; openDataset(list[+c.dataset.i], refresh, show); }));
    $$("[data-sel]", box).forEach((c) => (c.onchange = () => { c.checked ? sel.add(c.dataset.sel) : sel.delete(c.dataset.sel); render(); }));
    $("#dsUnsel", box)?.addEventListener("click", () => { sel.clear(); render(); });
    $("#dsMerge", box)?.addEventListener("click", async () => {
      const to = prompt("Name of the merged dataset", "merged"); if (!to) return;
      try { const r = await api("/api/datasets/op", { method: "POST", body: { op: "merge", names: [...sel], to, shuffle: true } }); toast(`${r.name}: ${fmtNum(r.rows)} rows`, "ok"); sel.clear(); refresh(); } catch (e) { toastErr(e); }
    });
    $("#dsImport", box).onclick = async () => {
      const p = await pickPath("file"); if (!p) return;
      importFile({ kind: "file", path: p }, refresh);
    };
    $("#dsPaste", box).onclick = () => pasteModal(refresh);
    $("#dsHF", box).onclick = () => hfModal(refresh);
    $("#dsNew", box).onclick = () => newModal(refresh, show);
    const drop = $("#dsDrop", box);
    drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("on"); };
    drop.ondragleave = () => drop.classList.remove("on");
    drop.ondrop = async (e) => {
      e.preventDefault(); drop.classList.remove("on");
      for (const f of e.dataTransfer.files) importFile({ kind: "content", filename: f.name, content: await f.text() }, refresh);
    };
  };
  const refresh = async () => { data = await listDatasets(); render(); };
  render();
  if (h.open) { const d = data.datasets.find((x) => x.name === h.open); if (d) openDataset(d, refresh, show); }
}

function emptyBox(ic, title, text) {
  return `<div class="empty"><div class="big">${icon(ic)}</div><h3 style="margin:0;color:var(--text)">${esc(title)}</h3><div class="mt-s">${text}</div></div>`;
}

async function importFile(body, after) {
  try {
    const r = await api("/api/datasets/import", { method: "POST", body });
    toast(`Imported ${r.name}${r.rows ? ` · ${fmtNum(r.rows)} rows` : ""}`, "ok"); after?.();
  } catch (e) { toastErr(e); }
}

function pasteModal(after) {
  const { el, close } = openModal(`<div class="row between"><h2>${icon("copy")} Paste rows</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="muted small">JSONL (one JSON object per line), a JSON array, CSV with a header row, or plain text (one example per line).</div>
    <div class="grid g2 mt"><label class="field">Name<input id="pName" value="pasted"></label>
      <label class="field">Format<select id="pFmt"><option value="jsonl">JSONL / JSON</option><option value="csv">CSV</option><option value="txt">Text, one row per line</option><option value="doc">Text, one document</option></select></label></div>
    <label class="field mt-s">Rows<textarea id="pText" rows="10" class="mono" placeholder='{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}'></textarea></label>
    <div class="row mt" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="pGo">${icon("check")} Import</button></div>`);
  $("#pGo", el).onclick = async () => {
    const fmt = $("#pFmt", el).value, text = $("#pText", el).value;
    const ext = fmt === "csv" ? "csv" : fmt === "jsonl" ? (text.trim().startsWith("[") ? "json" : "jsonl") : "txt";
    await importFile({ kind: "content", filename: `paste.${ext}`, content: text, name: $("#pName", el).value, text_mode: fmt === "doc" ? "document" : "lines" }, after);
    close();
  };
}

function hfModal(after) {
  const { el, close } = openModal(`<div class="row between"><h2>${icon("search")} Import from Hugging Face</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="muted small">Pulls rows through the Hugging Face dataset viewer so you can inspect, edit and curate them here. For very large datasets, use the dataset id directly on the Train page instead.</div>
    <div class="grid g2 mt"><label class="field">Dataset id<input id="hRepo" placeholder="HuggingFaceH4/ultrachat_200k"></label><label class="field">Name here<input id="hName" placeholder="(from the id)"></label>
      <label class="field">Config<input id="hCfg" placeholder="default"></label><label class="field">Split<input id="hSplit" placeholder="train"></label>
      <label class="field">Max rows<input id="hMax" type="number" value="2000"></label></div>
    <div class="row mt" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="hGo">${icon("download")} Import</button></div>`);
  $("#hGo", el).onclick = async () => {
    try {
      const r = await api("/api/datasets/import", { method: "POST", body: { kind: "hf", repo: $("#hRepo", el).value.trim(), name: $("#hName", el).value.trim(), config: $("#hCfg", el).value.trim(), split: $("#hSplit", el).value.trim(), max_rows: +$("#hMax", el).value } });
      close();
      const { el: m } = openModal(`<div class="row between"><h2>Importing ${esc(r.name)}</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div><div id="hJob" class="mt"></div>`);
      trackJob($("#hJob", m), r.job.id, { title: `Import ${r.name}`, chart: false, onDone: () => after?.() });
    } catch (e) { toastErr(e); }
  };
}

const ROW_TEMPLATES = {
  chat: { label: "Chat (user → assistant)", make: () => ({ messages: [{ role: "user", content: "" }, { role: "assistant", content: "" }] }) },
  instruction: { label: "Instruction / output", make: () => ({ instruction: "", input: "", output: "" }) },
  preference: { label: "Preference (chosen vs rejected)", make: () => ({ prompt: "", chosen: "", rejected: "" }) },
  classification: { label: "Text + label", make: () => ({ text: "", label: "" }) },
  text: { label: "Plain text / knowledge", make: () => ({ text: "" }) },
};

function newModal(after, show) {
  const { el, close } = openModal(`<div class="row between"><h2>${icon("plus")} New dataset</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="grid g2 mt"><label class="field">Name<input id="nName" value="my-dataset"></label>
      <label class="field">Kind of rows<select id="nKind">${Object.entries(ROW_TEMPLATES).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join("")}</select></label></div>
    <div class="small muted mt-s">You can then add rows one by one, paste more, or fill it with AI / code generators.</div>
    <div class="row mt" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="nGo">${icon("check")} Create</button></div>`);
  $("#nGo", el).onclick = async () => {
    try {
      const r = await api("/api/datasets/import", { method: "POST", body: { kind: "empty", name: $("#nName", el).value } });
      close(); await after?.();
      openDataset({ name: r.name, rows: 0, format: "empty", fields: [], kindHint: $("#nKind", el).value }, after, show, true);
    } catch (e) { toastErr(e); }
  };
}

// ----------------------------------------------------------------------- dataset viewer / editor
function rowView(r) {
  const msgs = r.messages || r.conversations;
  if (Array.isArray(msgs)) {
    return `<div class="ds-chat">${msgs.map((m) => `<div class="ds-msg ${esc(m.role || m.from || "")}"><span class="r">${esc(m.role || m.from)}</span><div>${esc(String(m.content ?? m.value ?? "")).slice(0, 2000)}</div></div>`).join("")}</div>`;
  }
  return `<div class="ds-kv">${Object.entries(r).map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v">${esc(typeof v === "string" ? v : JSON.stringify(v)).slice(0, 2000)}</div>`).join("")}</div>`;
}

function rowEditor(row, title, onSave) {
  const msgs = Array.isArray(row.messages) ? row.messages : null;
  const { el, close } = openModal(`<div class="row between"><h2>${esc(title)}</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="tabs mt-s" id="reTabs"><button data-m="form" class="on">Form</button><button data-m="json">JSON</button></div>
    <div id="reForm" class="mt col" style="gap:10px">${msgs
      ? msgs.map((m, i) => `<div class="re-msg"><select data-role="${i}">${["system", "user", "assistant"].map((r) => `<option ${r === m.role ? "selected" : ""}>${r}</option>`).join("")}</select><textarea data-content="${i}" rows="3">${esc(m.content)}</textarea><button class="btn icon ghost sm" data-delmsg="${i}" title="Remove turn">${icon("trash")}</button></div>`).join("") + `<div class="row" style="gap:8px"><button class="btn sm" id="reAddU">${icon("plus")} user turn</button><button class="btn sm" id="reAddA">${icon("plus")} assistant turn</button></div>`
      : Object.entries(row).map(([k, v]) => `<label class="field">${esc(k)}<textarea data-k="${esc(k)}" rows="${String(v ?? "").length > 160 ? 5 : 2}">${esc(typeof v === "string" ? v : JSON.stringify(v))}</textarea></label>`).join("")}</div>
    <textarea id="reJson" class="mono mt" rows="14" style="display:none">${esc(JSON.stringify(row, null, 2))}</textarea>
    <div class="row mt" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="reSave">${icon("check")} Save row</button></div>`);
  let mode = "form";
  const fromForm = () => {
    if (msgs) {
      return { ...row, messages: $$("[data-content]", el).map((t) => ({ role: $(`[data-role="${t.dataset.content}"]`, el).value, content: t.value })) };
    }
    const out = {};
    $$("[data-k]", el).forEach((t) => { const old = row[t.dataset.k]; let v = t.value; if (typeof old !== "string") { try { v = JSON.parse(v); } catch { /* keep text */ } } out[t.dataset.k] = v; });
    return out;
  };
  const addTurn = (role) => { const cur = fromForm(); cur.messages.push({ role, content: "" }); close(); rowEditor(cur, title, onSave); };
  $("#reAddU", el)?.addEventListener("click", () => addTurn("user"));
  $("#reAddA", el)?.addEventListener("click", () => addTurn("assistant"));
  $$("[data-delmsg]", el).forEach((b) => (b.onclick = () => { const cur = fromForm(); cur.messages.splice(+b.dataset.delmsg, 1); close(); rowEditor(cur, title, onSave); }));
  $$("#reTabs button", el).forEach((b) => (b.onclick = () => {
    if (b.dataset.m === mode) return;
    if (b.dataset.m === "json") $("#reJson", el).value = JSON.stringify(fromForm(), null, 2);
    mode = b.dataset.m;
    $$("#reTabs button", el).forEach((x) => x.classList.toggle("on", x === b));
    $("#reForm", el).style.display = mode === "form" ? "" : "none"; $("#reJson", el).style.display = mode === "json" ? "" : "none";
  }));
  $("#reSave", el).onclick = async () => {
    let value;
    if (mode === "json") { try { value = JSON.parse($("#reJson", el).value); } catch (e) { return toast(`Not valid JSON: ${e.message}`, "err"); } }
    else value = fromForm();
    try { await onSave(value); close(); } catch (e) { toastErr(e); }
  };
}

async function openDataset(d, after, show, startAdding = false) {
  const { el, close } = openModal(`<div class="row between"><div style="min-width:0"><h2 class="ellipsis">${icon("database")} ${esc(d.name)}</h2><div class="small muted" id="dvSub"></div></div><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="row wrap mt-s" style="gap:6px">
      <button class="btn sm primary" id="dvTrain">${icon("brain")} Train with it</button>
      <button class="btn sm" id="dvAdd">${icon("plus")} Add row</button>
      <button class="btn sm" id="dvCurate">${icon("wand")} Curate</button>
      <button class="btn sm" id="dvMore">${icon("sparkles")} Generate more like this</button>
      <button class="btn sm" id="dvSplit">${icon("layers")} Train/valid split</button>
      <button class="btn sm" id="dvConvert">${icon("refresh")} Convert</button>
      <button class="btn sm" id="dvSample">${icon("grid")} Sample</button>
      <button class="btn sm" id="dvRename">Rename</button>
      <button class="btn sm danger" id="dvDel">${icon("trash")}</button>
    </div>
    <div id="dvStats" class="mt"></div>
    <div class="input-group mt"><input id="dvQ" placeholder="Search rows…"><button class="btn" id="dvSearch">${icon("search")}</button></div>
    <div id="dvRows" class="ds-rows mt-s"></div>
    <div class="row between mt-s"><button class="btn sm" id="dvPrev">← Prev</button><span class="small dim" id="dvPage"></span><button class="btn sm" id="dvNext">Next →</button></div>`, { onClose: after });
  el.classList.add("wide");
  let offset = 0, q = "";
  const PAGE = 20;
  const loadStats = async () => {
    try {
      const s = await api(`/api/datasets/stats?name=${encodeURIComponent(d.name)}`);
      $("#dvSub", el).textContent = `${fmtNum(s.rows)} rows · ~${fmtNum(s.est_tokens)} tokens`;
      const labels = Object.entries(s.labels || {});
      const maxL = Math.max(1, ...labels.map(([, n]) => n));
      $("#dvStats", el).innerHTML = `<div class="grid g4 ds-stats">
        <div class="stat"><div class="v">${fmtNum(s.rows)}</div><div class="s">rows</div></div>
        <div class="stat"><div class="v">${fmtNum(s.chars.p50)}</div><div class="s">median characters</div></div>
        <div class="stat"><div class="v">${fmtNum(s.chars.p95)}</div><div class="s">95th percentile</div></div>
        <div class="stat"><div class="v" style="color:${s.duplicates ? "var(--amber)" : "inherit"}">${fmtNum(s.duplicates)}</div><div class="s">exact duplicates</div></div></div>
        <div class="chips mt-s">${Object.entries(s.formats).map(([f, n]) => `${fmtBadgeDs(f)}<span class="small dim">${fmtNum(n)}</span>`).join(" ")}</div>
        ${labels.length ? `<div class="label-bars mt-s">${labels.slice(0, 12).map(([l, n]) => `<div class="lb"><span class="ellipsis">${esc(l)}</span><i style="width:${(100 * n) / maxL}%"></i><b>${fmtNum(n)}</b></div>`).join("")}</div>` : ""}`;
    } catch (e) { $("#dvStats", el).innerHTML = `<div class="small muted">${esc(e.message)}</div>`; }
  };
  const loadRows = async () => {
    const r = await api(`/api/datasets/rows?name=${encodeURIComponent(d.name)}&offset=${offset}&limit=${PAGE}&q=${encodeURIComponent(q)}`);
    $("#dvRows", el).innerHTML = r.rows.map(({ i, row }) => `<div class="ds-row"><div class="row between"><span class="dim small mono">#${i + 1}</span><span class="row" style="gap:4px"><button class="btn icon ghost sm" data-edit="${i}" title="Edit">${icon("code")}</button><button class="btn icon ghost sm" data-del="${i}" title="Delete row">${icon("trash")}</button></span></div>${rowView(row)}</div>`).join("") || `<div class="small muted">${q ? "No matching rows." : "No rows yet - add one."}</div>`;
    $("#dvPage", el).textContent = r.matched ? `${offset + 1}-${Math.min(offset + PAGE, r.matched)} of ${fmtNum(r.matched)}${q ? " matches" : ""}` : "";
    $("#dvPrev", el).disabled = offset === 0; $("#dvNext", el).disabled = offset + PAGE >= r.matched;
    const byI = Object.fromEntries(r.rows.map((x) => [x.i, x.row]));
    $$("[data-edit]", el).forEach((b) => (b.onclick = () => rowEditor(byI[b.dataset.edit], `Row #${+b.dataset.edit + 1}`, async (v) => {
      await api("/api/datasets/rows", { method: "POST", body: { name: d.name, update: { [b.dataset.edit]: v } } }); loadRows();
    })));
    $$("[data-del]", el).forEach((b) => (b.onclick = async () => {
      await api("/api/datasets/rows", { method: "POST", body: { name: d.name, delete: [+b.dataset.del] } }); loadRows(); loadStats();
    }));
  };
  const add = (kind) => {
    const first = $("#dvRows .ds-row", el);
    const tmpl = kind ? ROW_TEMPLATES[kind].make() : null;
    const guess = { messages: "chat", instruction: "instruction", preference: "preference", classification: "classification", text: "text", qa: "instruction", prompt_completion: "instruction" }[d.format];
    rowEditor(tmpl || ROW_TEMPLATES[guess || "chat"].make(), "New row", async (v) => {
      await api("/api/datasets/rows", { method: "POST", body: { name: d.name, add: [v] } }); offset = 0; loadRows(); loadStats();
    });
    void first;
  };
  $("#dvAdd", el).onclick = () => add();
  $("#dvSearch", el).onclick = () => { q = $("#dvQ", el).value; offset = 0; loadRows(); };
  $("#dvQ", el).onkeydown = (e) => { if (e.key === "Enter") $("#dvSearch", el).click(); };
  $("#dvPrev", el).onclick = () => { offset = Math.max(0, offset - PAGE); loadRows(); };
  $("#dvNext", el).onclick = () => { offset += PAGE; loadRows(); };
  $("#dvTrain", el).onclick = () => { close(); D.go("train", { dataset: d.name, format: d.format }); };
  $("#dvMore", el).onclick = () => { close(); show("synth", { mode: d.format === "text" ? "knowledge_qa" : "augment", source: d.name }); };
  $("#dvCurate", el).onclick = () => curateModal(d.name, after);
  const op = async (body, msg) => { try { const r = await api("/api/datasets/op", { method: "POST", body: { name: d.name, ...body } }); toast(msg(r), "ok"); after?.(); return r; } catch (e) { toastErr(e); } };
  $("#dvSplit", el).onclick = async () => {
    const f = prompt("Fraction for validation (0.01 - 0.5)", "0.1"); if (!f) return;
    op({ op: "split", valid_fraction: +f }, (r) => `${r.train} (${fmtNum(r.train_rows)}) and ${r.valid} (${fmtNum(r.valid_rows)})`);
  };
  $("#dvSample", el).onclick = async () => {
    const n = prompt("How many random rows?", "100"); if (!n) return;
    op({ op: "sample", n: +n }, (r) => `${r.name}: ${fmtNum(r.rows)} rows`);
  };
  $("#dvConvert", el).onclick = () => {
    const { el: m, close: c2 } = openModal(`<h2>Convert ${esc(d.name)}</h2>
      <label class="field mt">To<select id="cvT"><option value="messages">Chat messages (SFT, MLX)</option><option value="prompt_completion">Prompt / completion</option><option value="text">Plain text (continued pre-training)</option></select></label>
      <label class="field mt-s">Add a system prompt (optional)<input id="cvS" placeholder="You are a helpful assistant."></label>
      <div class="row mt" style="justify-content:flex-end"><button class="btn ghost" data-close>Cancel</button><button class="btn primary" id="cvGo">Convert</button></div>`);
    $("#cvGo", m).onclick = async () => { const r = await op({ op: "convert", target: $("#cvT", m).value, system: $("#cvS", m).value }, (r) => `${r.name}: ${fmtNum(r.rows)} rows${r.skipped ? ` · ${r.skipped} skipped` : ""}`); if (r) c2(); };
  };
  $("#dvRename", el).onclick = async () => {
    const to = prompt("New name", d.name); if (!to || to === d.name) return;
    const r = await op({ op: "rename", to }, () => "Renamed"); if (r) close();
  };
  $("#dvDel", el).onclick = async () => {
    if (!(await confirmModal("Move dataset to Trash?", `<b>${esc(d.name)}</b> moves to the Trash.`, "Move to Trash", true))) return;
    const r = await op({ op: "delete" }, () => "Moved to the Trash"); if (r) close();
  };
  loadStats(); await loadRows();
  if (startAdding) add(d.kindHint);
}

// ----------------------------------------------------------------------- curation steps (shared)
const STEP_INFO = {
  strip_html: ["Strip HTML", "remove tags, scripts and navigation"],
  normalize: ["Normalise text", "unicode, whitespace, control characters"],
  length: ["Length filter", "drop rows that are too short or too long"],
  quality: ["Quality heuristics", "symbol soup, repeated lines/phrases, AI refusals"],
  language: ["English only", "drop rows that don't look English"],
  keywords: ["Keyword filter", "keep rows with / drop rows with words"],
  pii: ["Scrub personal data", "emails, phones, cards, IPs, IDs, API keys"],
  dedupe: ["De-duplicate", "exact and near-duplicate rows (MinHash)"],
};
function stepsHTML(p, on = ["strip_html", "normalize", "length", "quality", "pii", "dedupe"]) {
  return `<div class="steps-grid">${Object.entries(STEP_INFO).map(([k, [t, d]]) => `
    <div class="step-card"><label class="check"><input type="checkbox" data-step="${k}" ${on.includes(k) ? "checked" : ""}> <b>${t}</b></label><div class="small dim">${d}</div>
    ${k === "length" ? `<div class="row mt-s" style="gap:6px"><input type="number" id="${p}min" value="20" title="min characters"><input type="number" id="${p}max" value="20000" title="max characters"></div>` : ""}
    ${k === "pii" ? `<select id="${p}pii" class="mt-s"><option value="redact">Replace with [EMAIL] etc.</option><option value="drop">Drop the row</option></select>` : ""}
    ${k === "dedupe" ? `<label class="small mt-s row" style="gap:6px">similarity <input type="number" id="${p}thr" value="0.75" step="0.05" min="0.5" max="1" style="width:76px"></label>` : ""}
    ${k === "keywords" ? `<input id="${p}inc" class="mt-s" placeholder="must contain (comma separated)"><input id="${p}exc" class="mt-s" placeholder="drop if contains">` : ""}
    </div>`).join("")}</div>
    <div class="step-card ai mt-s"><label class="check"><input type="checkbox" id="${p}ai"> <b>${icon("sparkles")} AI quality review</b></label>
      <div class="small dim">An LLM scores every row 1-5 and drops the weak ones. Slower; uses Gemini or your endpoint.</div>
      <div class="row mt-s wrap" style="gap:8px"><label class="small row" style="gap:6px">keep score ≥ <select id="${p}min_s">${[2, 3, 4, 5].map((n) => `<option ${n === 3 ? "selected" : ""}>${n}</option>`).join("")}</select></label>
      <input id="${p}crit" class="grow" placeholder="extra criteria, e.g. answers must cite the policy"></div></div>`;
}
function readSteps(el, p) {
  const steps = {};
  $$("[data-step]", el).forEach((c) => { if (c.checked) steps[c.dataset.step] = {}; });
  if (steps.length) steps.length = { min_chars: +$(`#${p}min`, el).value, max_chars: +$(`#${p}max`, el).value };
  if (steps.pii) steps.pii = { mode: $(`#${p}pii`, el).value };
  if (steps.dedupe) steps.dedupe = { near: true, threshold: +$(`#${p}thr`, el).value };
  if (steps.keywords) steps.keywords = { include: $(`#${p}inc`, el).value.split(","), exclude: $(`#${p}exc`, el).value.split(",") };
  const ai = $(`#${p}ai`, el).checked ? { enabled: true, min_score: +$(`#${p}min_s`, el).value, criteria: $(`#${p}crit`, el).value } : null;
  return { steps, ai };
}
function reportHTML(rep) {
  if (!rep) return "";
  const max = Math.max(1, rep.input);
  return `<div class="funnel mt">${[{ step: "input", left: rep.input, removed: 0 }, ...rep.steps].map((s) => `
    <div class="f-row"><span class="f-name">${esc(STEP_INFO[s.step]?.[0] || (s.step === "ai_score" ? "AI quality review" : s.step === "input" ? "Collected" : s.step))}</span>
    <div class="f-bar"><i style="width:${(100 * s.left) / max}%"></i></div><b>${fmtNum(s.left)}</b>
    <span class="small dim">${s.removed ? `−${fmtNum(s.removed)}` : s.changed ? `${fmtNum(s.changed)} cleaned` : ""}${Object.keys(s.reasons || {}).length ? ` · ${Object.entries(s.reasons).map(([k, v]) => `${esc(k)} ${v}`).join(", ")}` : ""}</span></div>`).join("")}</div>
    ${(rep.examples || []).length ? `<details class="mt-s"><summary class="small">Examples of removed rows</summary>${rep.examples.slice(0, 12).map((x) => `<div class="small mt-s"><span class="pill red">${esc(x.reason)}</span> <span class="dim">${esc(x.text)}</span></div>`).join("")}</details>` : ""}`;
}

function curateModal(name, after) {
  const { el, close } = openModal(`<div class="row between"><h2>${icon("wand")} Curate ${esc(name)}</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
    <div class="small muted">Writes a cleaned copy - the original stays as it is.</div>
    <div class="mt">${stepsHTML("cm")}</div>
    <div class="row mt between wrap"><label class="field" style="margin:0">Save as<input id="cmTo" value="${esc(name)}-curated"></label><button class="btn primary" id="cmGo">${icon("wand")} Curate</button></div>
    <div id="cmJob" class="mt"></div>`);
  el.classList.add("wide");
  $("#cmGo", el).onclick = async () => {
    const { steps, ai } = readSteps(el, "cm");
    try {
      const r = await api("/api/datasets/curate", { method: "POST", body: { name, to: $("#cmTo", el).value, steps, ai } });
      $("#cmGo", el).disabled = true;
      trackJob($("#cmJob", el), r.job.id, { title: `Curate → ${r.name}`, chart: false, onDone: (st, job) => {
        $("#cmJob", el).insertAdjacentHTML("afterbegin", reportHTML(job?.meta?.report)); after?.();
      } });
    } catch (e) { toastErr(e); }
  };
  void close;
}

// ======================================================================= knowledge curation
function viewKnowledge(box, h, show) {
  const sources = [];
  box.innerHTML = `
    <div class="grid" data-split="420" style="align-items:start">
      <div class="card col glow" style="gap:12px">
        <div><h3>${icon("library")} Sources</h3><div class="desc" style="margin:0">Documents, code, notes and web pages become clean, chunked training text. PDF, Word, Markdown, HTML, text, code, notebooks, JSON/CSV.</div></div>
        <div class="row wrap" style="gap:8px"><button class="btn" id="kFolder">${icon("folder")} Add folder</button><button class="btn" id="kFile">${icon("file")} Add file</button></div>
        <div id="kList" class="k-list"></div>
        <label class="field">Web pages (one URL per line)<textarea id="kUrls" rows="3" placeholder="https://docs.example.com/guide"></textarea></label>
        <div class="grid g2"><label class="field">Chunk size (characters)<input id="kChunk" type="number" value="1500"><span class="hint">~375 tokens. Smaller chunks = more focused Q&A.</span></label>
          <label class="field">Overlap<input id="kOver" type="number" value="150"></label></div>
        <label class="field">Dataset name<input id="kName" value="knowledge"></label>
      </div>
      <div class="card col" style="gap:12px">
        <h3>${icon("wand")} Curation</h3>
        ${stepsHTML("kn")}
        <div class="row between wrap"><span class="small muted">Then: generate Q&A from it (AI generation → Knowledge Q&A) or use it for continued pre-training.</span>
          <button class="btn primary lg" id="kGo">${icon("wand")} Build knowledge dataset</button></div>
      </div>
    </div>
    <div id="kJob" class="mt"></div>`;
  const draw = () => {
    $("#kList", box).innerHTML = sources.map((s, i) => `<div class="row between k-item"><span class="mono small ellipsis">${esc(s)}</span><button class="btn icon ghost sm" data-rm="${i}">${icon("x")}</button></div>`).join("") || `<div class="small dim">No files or folders yet.</div>`;
    $$("[data-rm]", box).forEach((b) => (b.onclick = () => { sources.splice(+b.dataset.rm, 1); draw(); }));
  };
  $("#kFolder", box).onclick = async () => { const p = await pickPath("folder"); if (p) { sources.push(p); draw(); } };
  $("#kFile", box).onclick = async () => { const p = await pickPath("file"); if (p) { sources.push(p); draw(); } };
  draw();
  $("#kGo", box).onclick = async () => {
    const all = [...sources, ...$("#kUrls", box).value.split(/\s+/).filter(Boolean)];
    if (!all.length) return toast("Add a folder, file or web page");
    const { steps, ai } = readSteps(box, "kn");
    try {
      const r = await api("/api/knowledge/ingest", { method: "POST", body: { sources: all, chunk_chars: +$("#kChunk", box).value, overlap: +$("#kOver", box).value, name: $("#kName", box).value, steps, ai } });
      const jb = $("#kJob", box);
      trackJob(jb, r.job.id, { title: `Knowledge → ${r.name}`, chart: false, onDone: (status, job) => {
        if (status !== "succeeded") return;
        jb.insertAdjacentHTML("afterbegin", `<div class="card mb">${reportHTML(job?.meta?.report)}</div>`);
        doneBar(jb, `<button class="btn sm primary" data-n="qa">${icon("sparkles")} Generate Q&A from it</button><button class="btn sm" data-n="cpt">${icon("brain")} Continued pre-training</button><button class="btn sm" data-n="open">${icon("database")} Open dataset</button>`);
        $$("[data-n]", jb).forEach((b) => (b.onclick = () => {
          if (b.dataset.n === "qa") show("synth", { mode: "knowledge_qa", source: r.name });
          else if (b.dataset.n === "cpt") D.go("train", { dataset: r.name, objective: "cpt" });
          else show("datasets", { open: r.name });
        }));
      } });
    } catch (e) { toastErr(e); }
  };
}

// ======================================================================= AI synthetic data
const MODE_UI = {
  instructions: { ic: "chat", t: "Instructions", d: "Question → answer pairs on any topic", out: "chat" },
  knowledge_qa: { ic: "library", t: "Knowledge Q&A", d: "Grounded Q&A from your curated documents", out: "chat" },
  multiturn: { ic: "flow", t: "Conversations", d: "Multi-turn chats", out: "chat" },
  classification: { ic: "grid", t: "Classification", d: "Labelled texts for a classifier head", out: "labelled text" },
  preference: { ic: "heart", t: "Preferences", d: "Chosen vs rejected answers for DPO", out: "preference" },
  augment: { ic: "refresh", t: "Augment", d: "More examples like an existing dataset", out: "chat" },
  custom: { ic: "code", t: "Custom", d: "Your own fields and instructions", out: "custom" },
};

async function viewSynth(box, h) {
  let mode = h.mode || "instructions";
  const [opts, data] = await Promise.all([api("/api/synth/options"), listDatasets()]);
  const provOpts = opts.providers.map((p) => `<option value="${esc(p.id)}" ${p.available ? "" : "disabled"}>${esc(p.label)}${p.available ? "" : " (not set up)"}</option>`).join("");
  box.innerHTML = `
    <div class="mode-grid">${Object.entries(MODE_UI).map(([k, m]) => `<button class="mode-card ${k === mode ? "on" : ""}" data-mode="${k}"><span class="ic">${icon(m.ic)}</span><b>${m.t}</b><span class="small dim">${m.d}</span></button>`).join("")}</div>
    <div class="grid mt" data-split="420" style="align-items:start">
      <div class="card col glow" style="gap:12px" id="syForm"></div>
      <div class="card col" style="gap:12px">
        <h3>${icon("bot")} Generator model</h3>
        <label class="field">Write the data with<select id="syProv"><option value="">Auto (Gemini, else a running endpoint)</option>${provOpts}</select>
          <span class="hint">Strong generators give better data. Good choices: Gemini 2.5, or a 7B-70B instruct model you deploy on <a href="#/deploy">Deploy</a> (local MLX/llama.cpp, or a vLLM pod on RunPod for speed).</span></label>
        <div class="grid g3"><label class="field">Rows<input id="syN" type="number" value="200"></label><label class="field">Per request<input id="syK" type="number" value="5" min="1" max="20"></label><label class="field">Parallel<input id="syW" type="number" value="3" min="1" max="8"></label></div>
        <div class="grid g2"><label class="field">Creativity <span class="hint" id="syTv">0.9</span><input id="syT" type="range" min="0" max="1.5" step="0.05" value="0.9"></label><label class="field">Language<input id="syLang" value="English"></label></div>
        <label class="field">Save as<input id="syName" value="synthetic-${mode}"></label>
        <label class="check"><input type="checkbox" id="syAppend"> Add to this dataset if it exists</label>
        <div class="row" style="gap:8px;justify-content:flex-end"><button class="btn" id="syPrev">${icon("sparkles")} Preview a batch</button><button class="btn primary lg" id="syGo">${icon("rocket")} Generate</button></div>
      </div>
    </div>
    <div id="syOut" class="mt"></div>`;
  $("#syT", box).oninput = (e) => ($("#syTv", box).textContent = e.target.value);
  const dsSel = (id, sel, filter) => `<select id="${id}">${dsOptions(data.datasets, sel, filter)}</select>`;
  const form = () => {
    const f = $("#syForm", box), m = MODE_UI[mode];
    f.innerHTML = `<h3>${icon(m.ic)} ${m.t}</h3><div class="desc" style="margin:0">${opts.modes[mode]}. Output rows: <b>${m.out}</b>.</div>
      ${["knowledge_qa", "augment"].includes(mode) ? `<label class="field">Source dataset${dsSel("sySrc", h.source || "", mode === "knowledge_qa" ? (d) => d.format === "text" : null)}<span class="hint">${mode === "knowledge_qa" ? "A knowledge dataset (text chunks) from Knowledge curation." : "New examples are written in the style of these rows."}</span></label>` : ""}
      ${mode !== "knowledge_qa" ? `<label class="field">Topic / domain<textarea id="syTopic" rows="2" placeholder="e.g. customer support for a project-management SaaS"></textarea></label>` : ""}
      ${mode === "knowledge_qa" ? `<label class="check"><input type="checkbox" id="sySelf" checked> Questions are self-contained (the user won't see the passage)</label><label class="check"><input type="checkbox" id="syKeep"> Keep the passage in each row (for RAG-style training)</label>` : ""}
      ${mode === "classification" ? `<label class="field">Labels (comma separated)<input id="syLabels" placeholder="billing, technical, shipping, other"></label><label class="field">What the labels mean (optional)<input id="syNotes"></label>` : ""}
      ${mode === "multiturn" ? `<label class="field">User turns per conversation<input id="syTurns" type="number" value="3" min="2" max="10"></label>` : ""}
      ${mode === "preference" ? `<label class="field">How the rejected answer should be worse<input id="syRej" placeholder="less helpful, subtly wrong, or ignores part of the request"></label>` : ""}
      ${mode === "custom" ? `<label class="field">Fields (comma separated)<input id="syFields" value="input, output"></label><label class="field">What to generate<textarea id="syInstr" rows="3" placeholder="Pairs of messy product descriptions (input) and clean JSON with name, price, colour (output)."></textarea></label>` : ""}
      ${["instructions", "knowledge_qa", "multiturn", "augment"].includes(mode) ? `<label class="field">System prompt to put in every row (optional)<input id="sySys" placeholder="You are Acme's support assistant."></label>` : ""}
      <label class="field">Style / requirements (optional)<input id="syStyle" placeholder="concise answers, beginner-friendly, include code where useful"></label>
      <details><summary class="small">Seed examples (optional)</summary><textarea id="sySeeds" rows="4" class="mono mt-s" placeholder='{"instruction": "...", "response": "..."}   (JSONL - shows the quality you want)'></textarea></details>`;
  };
  const cfg = () => {
    const v = (id) => $(`#${id}`, box)?.value?.trim() ?? "";
    const c = { mode, provider: v("syProv") || null, count: +v("syN"), per_call: +v("syK"), workers: +v("syW"), temperature: +v("syT"), language: v("syLang"),
      topic: v("syTopic"), style: v("syStyle"), system_prompt: v("sySys"), source_dataset: v("sySrc"), self_contained: $("#sySelf", box)?.checked ?? true,
      keep_context: $("#syKeep", box)?.checked || false, labels: v("syLabels").split(",").map((x) => x.trim()).filter(Boolean), label_notes: v("syNotes"),
      turns: +v("syTurns") || 3, rejected_style: v("syRej"), fields: v("syFields").split(",").map((x) => x.trim()).filter(Boolean), instructions: v("syInstr") };
    c.seed_examples = v("sySeeds").split("\n").map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
    return c;
  };
  $$("[data-mode]", box).forEach((b) => (b.onclick = () => {
    mode = b.dataset.mode;
    $$("[data-mode]", box).forEach((x) => x.classList.toggle("on", x === b));
    $("#syName", box).value = `synthetic-${mode}`;
    form();
  }));
  form();
  if (h.source) $("#syName", box).value = `${h.source}-${mode === "knowledge_qa" ? "qa" : "more"}`;
  $("#syPrev", box).onclick = async () => {
    const out = $("#syOut", box);
    out.innerHTML = `<div class="card row small muted"><span class="spinner"></span> Generating one batch…</div>`;
    try {
      const r = await api("/api/synth/preview", { method: "POST", body: { config: cfg() } });
      out.innerHTML = `<div class="card"><div class="row between"><h3>Preview · ${r.rows.length} rows</h3><span class="small dim">${r.stats.invalid} invalid · ${r.stats.duplicates} duplicates dropped</span></div>
        <div class="ds-rows mt-s">${r.rows.map((row) => `<div class="ds-row">${rowView(row)}</div>`).join("") || `<div class="small muted">Nothing usable came back - try another generator or more specific instructions.</div>`}</div></div>`;
    } catch (e) { out.innerHTML = `<div class="card small" style="color:var(--red)">${esc(e.message)}</div>`; }
  };
  $("#syGo", box).onclick = async () => {
    try {
      const r = await api("/api/synth/run", { method: "POST", body: { config: cfg(), name: $("#syName", box).value, append: $("#syAppend", box).checked } });
      const out = $("#syOut", box);
      trackJob(out, r.job.id, { title: `Generate → ${r.name}`, chart: false, onDone: (status) => {
        if (status === "cancelled" || status === "succeeded") doneBar(out, `<button class="btn sm primary" data-x="open">${icon("database")} Open ${esc(r.name)}</button><button class="btn sm" data-x="cur">${icon("wand")} Curate it</button><button class="btn sm" data-x="train">${icon("brain")} Train with it</button>`);
        $$("[data-x]", out).forEach((b) => (b.onclick = () => {
          if (b.dataset.x === "train") D.go("train", { dataset: r.name });
          else if (b.dataset.x === "cur") curateModal(r.name);
          else D.go("data", { tab: "datasets", open: r.name });
        }));
      } });
    } catch (e) { toastErr(e); }
  };
}

// ======================================================================= code generators
async function viewCode(box) {
  const [opts, eps] = await Promise.all([api("/api/synth/options"), api("/api/endpoints").catch(() => [])]);
  const T = opts.templates;
  const saved = JSON.parse(localStorage.getItem("modeler-gen") || "null");
  box.innerHTML = `
    <div class="grid" data-split="380" style="align-items:start">
      <div class="card col" style="gap:12px">
        <h3>${icon("code")} Code generator</h3>
        <div class="desc" style="margin:0">Write Python that makes data: exact answers computed in code, templates, Faker, your own logic, plus <code>ctx.llm()</code> when it needs a model. Runs here with uv, or on a RunPod GPU (e.g. vLLM bulk generation).</div>
        <label class="field">Start from<select id="cgT"><option value="">Keep my code</option>${Object.entries(T).map(([k, v]) => `<option value="${k}">${esc(v.title)}</option>`).join("")}</select></label>
        <label class="field">${icon("sparkles")} Ask AI to write or change it<textarea id="cgAsk" rows="3" placeholder="e.g. unit-conversion questions with exact answers, 30% in metric and 70% imperial"></textarea></label>
        <button class="btn ai" id="cgAI">${icon("sparkles")} Write with AI</button>
        <div class="grid g2"><label class="field">Rows<input id="cgN" type="number" value="500"></label><label class="field">Seed<input id="cgSeed" type="number" value="0"></label></div>
        <label class="field">Packages<input id="cgPk" placeholder="faker numpy"><span class="hint">Installed on the fly with uv.</span></label>
        <label class="field">Params (JSON, as ctx.params)<input id="cgParams" class="mono" value="{}"></label>
        <label class="field">LLM for ctx.llm()<select id="cgLLM"><option value="">None</option><option value="gemini">Gemini</option>${eps.filter((e) => e.status === "ready").map((e) => `<option value="endpoint:${e.id}">${esc(e.name)} (${esc(e.kind)})</option>`).join("")}</select></label>
        <label class="field">Save as<input id="cgName" value="generated"></label>
        <div class="row" style="gap:8px;justify-content:flex-end"><button class="btn" id="cgCloud">${icon("cloud")} Run on RunPod</button><button class="btn primary" id="cgRun">${icon("play")} Run here</button></div>
      </div>
      <div class="card col" style="gap:10px;min-width:0">
        <div class="row between"><b class="mono small">gen.py</b><span class="small dim">def generate(ctx): … ctx.emit(row) until ctx.done()</span></div>
        <textarea id="cgCode" class="code-editor" spellcheck="false"></textarea>
      </div>
    </div>
    <div id="cgOut" class="mt"></div>`;
  const code = $("#cgCode", box);
  const setTpl = (k) => { code.value = T[k].code; $("#cgPk", box).value = T[k].packages; if (k === "vllm") $("#cgParams", box).value = '{"model": "Qwen/Qwen2.5-7B-Instruct", "topic": "practical Python programming"}'; };
  if (saved?.code) { code.value = saved.code; $("#cgPk", box).value = saved.packages || ""; } else setTpl("math");
  const persist = () => localStorage.setItem("modeler-gen", JSON.stringify({ code: code.value, packages: $("#cgPk", box).value }));
  code.oninput = persist;
  code.onkeydown = (e) => { if (e.key === "Tab") { e.preventDefault(); const s = code.selectionStart; code.setRangeText("    ", s, code.selectionEnd, "end"); } };
  $("#cgT", box).onchange = (e) => { if (e.target.value) { setTpl(e.target.value); persist(); } };
  $("#cgAI", box).onclick = async () => {
    const d = $("#cgAsk", box).value.trim(); if (!d) return toast("Describe the data you want");
    const b = $("#cgAI", box); b.disabled = true; b.innerHTML = `<span class="spinner"></span> Writing…`;
    try {
      const r = await api("/api/synth/code/ai", { method: "POST", body: { description: d, code: code.value } });
      code.value = r.code; if (r.packages) $("#cgPk", box).value = r.packages; persist();
      toast("Generator written - review it, then run", "ok");
    } catch (e) { toastErr(e); }
    b.disabled = false; b.innerHTML = `${icon("sparkles")} Write with AI`;
  };
  const body = () => ({ code: code.value, packages: $("#cgPk", box).value, n: +$("#cgN", box).value, seed: +$("#cgSeed", box).value,
    params: $("#cgParams", box).value, llm: $("#cgLLM", box).value, name: $("#cgName", box).value });
  const follow = (r) => {
    const out = $("#cgOut", box);
    trackJob(out, r.job.id, { title: r.job.title || `Generate → ${r.name}`, chart: false, onDone: (status) => {
      if (status === "succeeded") doneBar(out, `<button class="btn sm primary" data-x="open">${icon("database")} Open dataset</button><button class="btn sm" data-x="train">${icon("brain")} Train with it</button>`);
      $$("[data-x]", out).forEach((b) => (b.onclick = () => (b.dataset.x === "train" ? D.go("train", { dataset: r.name }) : D.go("data", { tab: "datasets", open: r.name }))));
    } });
  };
  $("#cgRun", box).onclick = async () => {
    try { follow(await api("/api/synth/code/run", { method: "POST", body: body() })); } catch (e) { toastErr(e); }
  };
  $("#cgCloud", box).onclick = () => {
    let params = {}; try { params = JSON.parse($("#cgParams", box).value || "{}"); } catch { return toast("Params must be JSON", "err"); }
    D.openCloudRun({ kind: "generate", title: "Run the generator on RunPod", suggest: { kind: "generate", params },
      submit: (cloud) => api("/api/synth/code/run", { method: "POST", body: { ...body(), ...cloud, where: "runpod" } }),
      onJob: (job) => { follow({ job, name: $("#cgName", box).value }); toast("When it finishes, the dataset downloads into your datasets folder", "ok", 6000); } });
  };
}
