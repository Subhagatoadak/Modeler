// Visual knowledge-distillation pipeline designer (drag nodes, connect ports, compile to code).
import { $, $$, esc, icon, toast, toastErr, openModal, openDrawer, bindPicker, copyText, consoleHTML, attachConsole } from "./core.js";

const TYPES = {
  dataset: { label: "Dataset", color: "#22d3ee", desc: "Prompts (and reference answers)", fields: [
    ["name", "HF dataset", "text"], ["subset", "Subset", "text"], ["split", "Split", "text"], ["local_path", "…or local JSONL", "path"],
    ["prompt_field", "Prompt field", "text"], ["input_field", "Extra input field", "text"], ["response_field", "Answer field", "text"], ["max_samples", "Max samples", "number"]] },
  teacher: { label: "Teacher model", color: "#f472b6", desc: "Large model to learn from", fields: [
    ["model", "HF id or local path", "text"], ["source", "Source", ["hf", "endpoint"]], ["endpoint_url", "Endpoint URL (…/v1)", "text"],
    ["endpoint_model", "Endpoint model id", "text"], ["load_in_4bit", "Load in 4-bit (NVIDIA)", "bool"]] },
  synth: { label: "Synthetic data", color: "#fbbf24", desc: "Teacher writes the answers", fields: [
    ["num_samples", "Samples", "number"], ["max_new_tokens", "Max new tokens", "number"], ["temperature", "Temperature", "number"], ["batch_size", "Batch size", "number"]] },
  student: { label: "Student model", color: "#34d399", desc: "Small model being trained", fields: [["model", "HF id or local path", "text"]] },
  kd_loss: { label: "KD loss", color: "#a78bfa", desc: "Match teacher logits (KL)", fields: [["temperature", "Temperature T", "number"], ["alpha", "α (KD weight, 0-1)", "number"]] },
  lora: { label: "LoRA", color: "#60a5fa", desc: "Parameter-efficient adapters", fields: [
    ["r", "Rank r", "number"], ["alpha", "Alpha", "number"], ["dropout", "Dropout", "number"], ["target_modules", "Target modules", "text"]] },
  trainer: { label: "Trainer", color: "#8b5cf6", desc: "Optimisation loop", fields: [
    ["epochs", "Epochs", "number"], ["lr", "Learning rate", "number"], ["batch_size", "Batch size", "number"], ["grad_accum", "Grad accumulation", "number"],
    ["max_seq_len", "Max seq length", "number"], ["warmup_ratio", "Warmup ratio", "number"], ["gradient_checkpointing", "Gradient checkpointing", "bool"], ["seed", "Seed", "number"]] },
  evaluate: { label: "Evaluate", color: "#2dd4bf", desc: "Held-out perplexity", fields: [["eval_fraction", "Eval fraction", "number"], ["max_eval_samples", "Max eval samples", "number"]] },
  export: { label: "Export", color: "#e879f9", desc: "Save / merge / push", fields: [
    ["output_dir", "Output folder", "path"], ["merge_lora", "Merge LoRA into weights", "bool"], ["push_to_hub", "Push to Hub", "bool"], ["hub_repo", "Hub repo id", "text"]] },
  quantize: { label: "Quantize", color: "#fb923c", desc: "Shrink the result", fields: [["method", "Method", ["gguf", "mlx"]], ["qtype", "GGUF type", ["Q4_K_M", "Q5_K_M", "Q8_0", "Q6_K"]], ["bits", "MLX bits", ["4", "8"]]] },
};
const DEFAULTS = {
  dataset: { name: "tatsu-lab/alpaca", subset: "", split: "train", local_path: "", prompt_field: "instruction", input_field: "input", response_field: "output", max_samples: 2000 },
  teacher: { model: "Qwen/Qwen2.5-1.5B-Instruct", source: "hf", endpoint_url: "", endpoint_model: "", load_in_4bit: false },
  synth: { num_samples: 1000, max_new_tokens: 256, temperature: 0.7, batch_size: 8 },
  student: { model: "Qwen/Qwen2.5-0.5B-Instruct" },
  kd_loss: { temperature: 2.0, alpha: 0.5 },
  lora: { r: 16, alpha: 32, dropout: 0.05, target_modules: "all-linear" },
  trainer: { epochs: 1, lr: 0.0002, batch_size: 4, grad_accum: 4, max_seq_len: 1024, warmup_ratio: 0.03, gradient_checkpointing: false, seed: 42 },
  evaluate: { eval_fraction: 0.05, max_eval_samples: 200 },
  export: { output_dir: "distilled-student", merge_lora: true, push_to_hub: false, hub_repo: "" },
  quantize: { method: "gguf", qtype: "Q4_K_M", bits: "4" },
};

let uid = 1;
const node = (type, x, y, params = {}) => ({ id: `n${uid++}`, type, x, y, params: { ...DEFAULTS[type], ...params } });
function template(kind) {
  const n = {};
  const edges = [];
  const link = (a, b) => edges.push({ from: n[a].id, to: n[b].id });
  if (kind === "logit") {
    n.dataset = node("dataset", 0, 0); n.teacher = node("teacher", 0, 150); n.student = node("student", 0, 300);
    n.kd = node("kd_loss", 250, 150); n.lora = node("lora", 250, 300); n.trainer = node("trainer", 500, 150);
    n.eval = node("evaluate", 750, 40); n.export = node("export", 750, 200); n.quant = node("quantize", 750, 340);
    link("dataset", "trainer"); link("teacher", "kd"); link("kd", "trainer"); link("student", "lora"); link("lora", "trainer");
    link("trainer", "eval"); link("trainer", "export"); link("export", "quant");
  } else if (kind === "synthetic") {
    n.dataset = node("dataset", 0, 0); n.teacher = node("teacher", 0, 160, { model: "Qwen/Qwen2.5-7B-Instruct" }); n.synth = node("synth", 250, 70);
    n.student = node("student", 0, 320); n.lora = node("lora", 250, 320); n.trainer = node("trainer", 500, 190);
    n.eval = node("evaluate", 750, 100); n.export = node("export", 750, 280);
    link("dataset", "synth"); link("teacher", "synth"); link("synth", "trainer"); link("student", "lora"); link("lora", "trainer");
    link("trainer", "eval"); link("trainer", "export");
  } else {
    n.dataset = node("dataset", 0, 0); n.student = node("student", 0, 200); n.lora = node("lora", 250, 200);
    n.trainer = node("trainer", 500, 100); n.export = node("export", 750, 100);
    link("dataset", "trainer"); link("student", "lora"); link("lora", "trainer"); link("trainer", "export");
  }
  return { nodes: Object.values(n), edges };
}

export async function renderDesigner(root, ctx, { api, take, openCloudRun }) {
  const saved = JSON.parse(localStorage.getItem("modeler-pipeline") || "null");
  let P = saved?.nodes?.length ? saved : template("logit");
  uid = Math.max(uid, ...P.nodes.map((n) => +String(n.id).slice(1) + 1));
  let view = saved?.view || { x: 20, y: 20, z: 0.9 };
  let selected = null, outDir = saved?.outDir || "";

  ctx.actions(`
    <select id="tpl" style="width:auto"><option value="">Templates…</option><option value="logit">Logit KD + LoRA</option><option value="synthetic">Synthetic data (sequence KD)</option><option value="sft">Plain LoRA fine-tune</option></select>
    <button class="btn" id="pvCode">${icon("code")} View code</button>
    <button class="btn" id="pvCloud">${icon("cloud")} Run on RunPod</button>
    <button class="btn primary" id="pvRun">${icon("play")} Save & run</button>`);

  root.innerHTML = `
    <div class="designer">
      <div class="card palette"><div class="dim small" style="font-weight:600;letter-spacing:.08em">NODES</div>
        ${Object.entries(TYPES).map(([k, t]) => `<div class="pal-item" draggable="true" data-type="${k}"><span class="sw" style="background:${t.color}"></span>${t.label}</div>`).join("")}
        <div class="dim small mt">Drag onto the canvas. Connect the right port of one node to the left port of another. Click an edge to delete it.</div>
      </div>
      <div class="canvas-wrap" id="cw">
        <div class="canvas" id="cv"><svg class="edges" id="edges"></svg></div>
        <div class="canvas-tools"><button class="btn icon sm" id="zIn">${icon("zoomin")}</button><button class="btn icon sm" id="zOut">${icon("zoomout")}</button><button class="btn icon sm" id="zFit">${icon("fit")}</button></div>
        <div class="canvas-hint"><span class="kbd">drag</span>/<span class="kbd">scroll</span> pan · <span class="kbd">pinch</span>/<span class="kbd">⌘ scroll</span> zoom · <span class="kbd">⌫</span> delete node</div>
      </div>
      <div class="card inspector" id="insp"></div>
    </div>`;

  const cw = $("#cw", root), cv = $("#cv", root), svg = $("#edges", root);
  const save = () => localStorage.setItem("modeler-pipeline", JSON.stringify({ ...P, view, outDir }));
  const applyView = () => { cv.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.z})`; };
  const byId = (id) => P.nodes.find((n) => n.id === id);

  const summary = (n) => {
    const p = n.params;
    const lines = {
      dataset: [p.local_path ? p.local_path.split("/").pop() : p.name, `${p.max_samples || "all"} samples`],
      teacher: [p.source === "endpoint" ? p.endpoint_url || "endpoint" : p.model, p.load_in_4bit ? "4-bit" : ""],
      synth: [`${p.num_samples} samples · T=${p.temperature}`, `${p.max_new_tokens} new tokens`],
      student: [p.model], kd_loss: [`T=${p.temperature} · α=${p.alpha}`], lora: [`r=${p.r} · α=${p.alpha}`, p.target_modules],
      trainer: [`${p.epochs} ep · lr ${p.lr}`, `bs ${p.batch_size}×${p.grad_accum} · seq ${p.max_seq_len}`],
      evaluate: [`${Math.round(p.eval_fraction * 100)}% held out`], export: [p.output_dir, p.merge_lora ? "merge LoRA" : "adapter only"],
      quantize: [p.method === "gguf" ? p.qtype : `MLX ${p.bits}-bit`],
    }[n.type] || [];
    return lines.filter(Boolean).map((l) => `<div>${esc(l)}</div>`).join("");
  };

  function drawNodes() {
    $$(".node", cv).forEach((e) => e.remove());
    for (const n of P.nodes) {
      const t = TYPES[n.type];
      const el = document.createElement("div");
      el.className = `node ${selected === n.id ? "sel" : ""}`;
      el.dataset.id = n.id;
      el.style.left = `${n.x}px`; el.style.top = `${n.y}px`;
      el.innerHTML = `<div class="nh" style="background:linear-gradient(90deg, ${t.color}33, transparent);border-bottom:1px solid ${t.color}44"><span class="sw" style="width:9px;height:9px;border-radius:3px;background:${t.color}"></span>${t.label}</div>
        <div class="nb">${summary(n)}</div><span class="port in" data-port="in" style="border-color:${t.color}"></span><span class="port out" data-port="out" style="border-color:${t.color}"></span>`;
      cv.appendChild(el);
    }
    drawEdges();
  }
  const portPos = (n, side) => ({ x: n.x + (side === "out" ? 196 : 0), y: n.y + 25 });
  const curve = (a, b) => { const dx = Math.max(60, Math.abs(b.x - a.x) / 2); return `M${a.x},${a.y} C${a.x + dx},${a.y} ${b.x - dx},${b.y} ${b.x},${b.y}`; };
  function drawEdges(temp) {
    svg.innerHTML = `<defs>${P.nodes.map((n) => `<linearGradient id="g${n.id}" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="${TYPES[n.type].color}"/><stop offset="1" stop-color="#8b5cf6"/></linearGradient>`).join("")}</defs>` +
      P.edges.map((e, i) => {
        const a = byId(e.from), b = byId(e.to);
        if (!a || !b) return "";
        return `<path class="edge" data-i="${i}" d="${curve(portPos(a, "out"), portPos(b, "in"))}" stroke="${TYPES[a.type].color}" stroke-opacity=".85"/>`;
      }).join("") + (temp ? `<path d="${curve(temp.a, temp.b)}" stroke="#22d3ee" stroke-dasharray="6 6"/>` : "");
    $$("path.edge", svg).forEach((p) => (p.onclick = (ev) => { ev.stopPropagation(); P.edges.splice(+p.dataset.i, 1); save(); drawEdges(); validate(); }));
  }

  function inspector() {
    const box = $("#insp", root);
    const n = byId(selected);
    if (!n) {
      box.innerHTML = `<h3>Pipeline</h3><div class="desc">Select a node to edit it.</div>
        <label class="field">Run folder<div class="input-group"><input id="outDir" value="${esc(outDir)}" placeholder="~/Models/distill-runs/pipeline"><button class="btn" id="outPick">${icon("folder")}</button></div></label>
        <div class="section-title">Checks</div><div class="issues" id="issues"><div class="dim small">Checking…</div></div>
        <div class="section-title">How it works</div>
        <div class="small muted">The graph compiles to a plain PyTorch + transformers script (<span class="mono">distill.py</span>) plus <span class="mono">run_pipeline.sh</span>, which installs dependencies on the fly with <span class="mono">uv</span>. Use <b>Logit KD</b> when teacher and student share a tokenizer (same family); use <b>Synthetic data</b> to distil from any teacher, including a remote endpoint.</div>`;
      $("#outDir", box).onchange = (e) => { outDir = e.target.value.trim(); save(); };
      bindPicker($("#outPick", box), $("#outDir", box));
      validate();
      return;
    }
    const t = TYPES[n.type];
    box.innerHTML = `<div class="row between"><h3 style="display:flex;gap:8px;align-items:center"><span class="sw" style="width:10px;height:10px;border-radius:3px;background:${t.color}"></span>${t.label}</h3>
      <button class="btn sm danger" id="delNode">${icon("trash")}</button></div><div class="desc">${t.desc}</div>
      <div class="col">${t.fields.map(([k, label, kind]) => {
        const v = n.params[k];
        if (kind === "bool") return `<label class="check"><input type="checkbox" data-p="${k}" ${v ? "checked" : ""}> ${label}</label>`;
        if (Array.isArray(kind)) return `<label class="field">${label}<select data-p="${k}">${kind.map((o) => `<option ${String(o) === String(v) ? "selected" : ""}>${o}</option>`).join("")}</select></label>`;
        if (kind === "path") return `<label class="field">${label}<div class="input-group"><input data-p="${k}" value="${esc(v)}"><button class="btn" data-pick="${k}">${icon("folder")}</button></div></label>`;
        return `<label class="field">${label}<input data-p="${k}" ${kind === "number" ? 'type="number" step="any"' : ""} value="${esc(v)}"></label>`;
      }).join("")}</div>`;
    $$("[data-p]", box).forEach((i) => (i.onchange = i.oninput = () => {
      const k = i.dataset.p;
      n.params[k] = i.type === "checkbox" ? i.checked : i.type === "number" ? (i.value === "" ? "" : Number(i.value)) : i.value;
      save(); const el = $(`.node[data-id="${n.id}"] .nb`, cv); if (el) el.innerHTML = summary(n); validateSoon();
    }));
    $$("[data-pick]", box).forEach((b) => bindPicker(b, $(`[data-p="${b.dataset.pick}"]`, box), b.dataset.pick === "local_path" ? "file" : "folder"));
    $("#delNode", box).onclick = () => removeNode(n.id);
  }
  function removeNode(id) {
    P.nodes = P.nodes.filter((x) => x.id !== id);
    P.edges = P.edges.filter((e) => e.from !== id && e.to !== id);
    selected = null; save(); drawNodes(); inspector();
  }
  function select(id) { selected = id; $$(".node", cv).forEach((e) => e.classList.toggle("sel", e.dataset.id === id)); inspector(); }

  let vt;
  const validateSoon = () => { clearTimeout(vt); vt = setTimeout(validate, 400); };
  async function validate() {
    const box = $("#issues", root);
    try {
      const r = await api("/api/distill/compile", { method: "POST", body: { pipeline: P, out_dir: outDir || undefined } });
      if (box) box.innerHTML = [...r.errors.map((e) => `<div class="e">✖ ${esc(e)}</div>`), ...r.warnings.map((w) => `<div class="w">⚠ ${esc(w)}</div>`)].join("") || '<div class="w" style="background:rgba(52,211,153,.1);color:#a7f3d0">✔ Pipeline is valid</div>';
      return r;
    } catch (e) { if (box) box.innerHTML = `<div class="e">${esc(e.message)}</div>`; return null; }
  }

  // ---- interactions
  cw.addEventListener("pointerdown", (ev) => {
    const port = ev.target.closest(".port"), nodeEl = ev.target.closest(".node");
    const toWorld = (e) => { const r = cw.getBoundingClientRect(); return { x: (e.clientX - r.left - view.x) / view.z, y: (e.clientY - r.top - view.y) / view.z }; };
    if (port && port.dataset.port === "out") {
      const from = byId(nodeEl.dataset.id), a = portPos(from, "out");
      const move = (e) => drawEdges({ a, b: toWorld(e) });
      const up = (e) => {
        window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
        const target = document.elementFromPoint(e.clientX, e.clientY)?.closest(".node");
        if (target && target.dataset.id !== from.id && !P.edges.some((x) => x.from === from.id && x.to === target.dataset.id)) {
          P.edges.push({ from: from.id, to: target.dataset.id }); save(); validateSoon();
        }
        drawEdges();
      };
      window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
      return;
    }
    if (nodeEl) {
      const n = byId(nodeEl.dataset.id); select(n.id);
      const sx = ev.clientX, sy = ev.clientY, ox = n.x, oy = n.y;
      const move = (e) => { n.x = Math.round(ox + (e.clientX - sx) / view.z); n.y = Math.round(oy + (e.clientY - sy) / view.z); nodeEl.style.left = `${n.x}px`; nodeEl.style.top = `${n.y}px`; drawEdges(); };
      const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); save(); };
      window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
      return;
    }
    if (ev.target.closest(".canvas-tools")) return;
    select(null);
    const sx = ev.clientX, sy = ev.clientY, ox = view.x, oy = view.y;
    cw.style.cursor = "grabbing";
    const move = (e) => { view.x = ox + e.clientX - sx; view.y = oy + e.clientY - sy; applyView(); };
    const up = () => { cw.style.cursor = ""; window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); save(); };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
  });
  cw.addEventListener("wheel", (e) => {
    e.preventDefault();
    // Two-finger trackpad swipes and plain wheel scroll pan in both directions (shift+wheel scrolls sideways);
    // pinch (reported as ctrl+wheel) or ⌘/ctrl+wheel zooms around the pointer.
    if (!(e.ctrlKey || e.metaKey)) {
      const k = e.deltaMode === 1 ? 16 : 1;
      let dx = e.deltaX * k, dy = e.deltaY * k;
      if (e.shiftKey && !dx) { dx = dy; dy = 0; }
      view.x -= dx; view.y -= dy; applyView(); clearTimeout(cw._saveT); cw._saveT = setTimeout(save, 250);
      return;
    }
    const r = cw.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    const z = Math.min(2, Math.max(0.3, view.z * Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.01))));
    view.x = mx - ((mx - view.x) * z) / view.z; view.y = my - ((my - view.y) * z) / view.z; view.z = z;
    applyView(); save();
  }, { passive: false });
  const zoom = (f) => { view.z = Math.min(2, Math.max(0.3, view.z * f)); applyView(); save(); };
  $("#zIn", root).onclick = () => zoom(1.15);
  $("#zOut", root).onclick = () => zoom(0.87);
  $("#zFit", root).onclick = () => {
    if (!P.nodes.length) return;
    const xs = P.nodes.map((n) => n.x), ys = P.nodes.map((n) => n.y);
    const w = Math.max(...xs) - Math.min(...xs) + 240, h = Math.max(...ys) - Math.min(...ys) + 140;
    view.z = Math.min(1.3, Math.max(0.3, Math.min(cw.clientWidth / w, cw.clientHeight / h) * 0.92));
    view.x = (cw.clientWidth - w * view.z) / 2 - Math.min(...xs) * view.z + 20 * view.z;
    view.y = (cw.clientHeight - h * view.z) / 2 - Math.min(...ys) * view.z + 20 * view.z;
    applyView(); save();
  };
  $$(".pal-item", root).forEach((p) => (p.ondragstart = (e) => e.dataTransfer.setData("text/plain", p.dataset.type)));
  cw.ondragover = (e) => e.preventDefault();
  cw.ondrop = (e) => {
    e.preventDefault();
    const type = e.dataTransfer.getData("text/plain");
    if (!TYPES[type]) return;
    if (P.nodes.some((n) => n.type === type)) return toast(`Only one ${TYPES[type].label} node per pipeline`, "err");
    const r = cw.getBoundingClientRect();
    const n = node(type, Math.round((e.clientX - r.left - view.x) / view.z - 98), Math.round((e.clientY - r.top - view.y) / view.z - 25));
    P.nodes.push(n); save(); drawNodes(); select(n.id); validateSoon();
  };
  const onKey = (e) => {
    if ((e.key === "Delete" || e.key === "Backspace") && selected && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) removeNode(selected);
  };
  document.addEventListener("keydown", onKey);
  ctx.onLeave(() => document.removeEventListener("keydown", onKey));

  $("#tpl").onchange = (e) => {
    if (!e.target.value) return;
    P = template(e.target.value); selected = null; save(); drawNodes(); inspector(); $("#zFit", root).click(); e.target.value = "";
  };
  $("#pvCode").onclick = async () => {
    const r = await validate();
    if (!r) return;
    if (!r.ok) return toast(r.errors[0], "err");
    const names = Object.keys(r.files);
    const { el } = openModal(`<div class="row between"><h2>Generated pipeline</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
      <div class="muted small mono">${esc(r.out_dir)}</div>
      <div class="code-tabs">${names.map((n, i) => `<button class="chip ${i ? "" : "on"}" data-fn="${esc(n)}">${esc(n)}</button>`).join("")}<div class="grow"></div>
      <button class="btn sm" id="cCopy">${icon("copy")} Copy</button><button class="btn sm primary" id="cSave">${icon("download")} Save files</button></div><pre class="code" id="cCode"></pre>`);
    let cur = names[0];
    const show = (n) => { cur = n; $("#cCode", el).textContent = r.files[n]; $$("[data-fn]", el).forEach((c) => c.classList.toggle("on", c.dataset.fn === n)); };
    $$("[data-fn]", el).forEach((c) => (c.onclick = () => show(c.dataset.fn)));
    $("#cCopy", el).onclick = () => copyText(r.files[cur]);
    $("#cSave", el).onclick = async () => {
      try { const w = await api("/api/distill/compile", { method: "POST", body: { pipeline: P, out_dir: outDir || undefined, write: true } }); toast(`Saved ${w.written.length} files to ${w.out_dir}`, "ok", 6000); }
      catch (e) { toastErr(e); }
    };
    show(cur);
  };
  $("#pvRun").onclick = async () => {
    try {
      const r = await api("/api/distill/compile", { method: "POST", body: { pipeline: P, out_dir: outDir || undefined, run: true } });
      if (!r.ok) return toast(r.errors[0], "err");
      const { el } = openDrawer(`<div class="row between"><h2>Distillation run</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
        <div class="muted small mono mb">${esc(r.out_dir)}</div>${consoleHTML("run_pipeline.sh")}`);
      $(".console-body", el).style.height = "calc(100vh - 170px)";
      attachConsole($(".console", el), r.job.id, { title: r.job.title, onDone: (s) => toast(`Distillation ${s}`, s === "succeeded" ? "ok" : "err") });
    } catch (e) { toastErr(e); }
  };

  $("#pvCloud").onclick = () => openCloudRun({ kind: "distill", pipeline: P, title: "Distill on a RunPod GPU", onJob: (job) => {
    const { el } = openDrawer(`<div class="row between"><h2>Distillation on RunPod</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
      <div class="muted small mono mb">result → ${esc(job.meta.output)}</div>${consoleHTML("RunPod pod")}`);
    $(".console-body", el).style.height = "calc(100vh - 170px)";
    attachConsole($(".console", el), job.id, { title: job.title, onDone: (s) => toast(`RunPod distillation ${s}`, s === "succeeded" ? "ok" : "err") });
  } });

  applyView(); drawNodes(); inspector();
  if (!saved) setTimeout(() => $("#zFit", root)?.click(), 50);
}
