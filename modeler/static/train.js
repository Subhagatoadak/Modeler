// Train: fine-tune LLMs (SFT / DPO / continued pre-training · LoRA / QLoRA / full · PyTorch or MLX) and build
// neural-network heads on top of models - on this machine or a RunPod GPU, with live loss charts.
import { api, $, $$, esc, icon, toast, toastErr, openModal, fmtNum } from "./core.js";
import { trackJob, doneBar, fmtBadgeDs, FITS, FORMAT_LABEL } from "./studio.js";

let D; // {go, take, openCloudRun, modelSourceHTML, wireModelSource, readModelSource, loadLibrary, system}

export async function renderTrain(root, ctx, deps) {
  D = deps;
  await D.loadLibrary();
  const h = D.take() || {};
  const [opts, data] = await Promise.all([api("/api/train/options"), api("/api/datasets")]);
  root.innerHTML = `
    <div class="row between wrap mb">
      <div class="tabs" id="trTabs">
        <button data-t="finetune">${icon("brain")} Fine-tune a model</button>
        <button data-t="head">${icon("grid")} Neural-network head</button>
        <button data-t="runs">${icon("chart")} Runs</button>
      </div>
      <a class="small" href="#/data">${icon("database")} Prepare data in Data Studio →</a>
    </div>
    <div id="trBody"></div>`;
  const show = (t) => {
    $$("#trTabs button", root).forEach((b) => b.classList.toggle("on", b.dataset.t === t));
    ({ finetune: viewFinetune, head: viewHead, runs: viewRuns })[t]($("#trBody", root), h, opts, data);
  };
  $$("#trTabs button", root).forEach((b) => (b.onclick = () => show(b.dataset.t)));
  const ds = data.datasets.find((d) => d.name === h.dataset);
  show(h.tab || (ds && ds.format === "classification" ? "head" : "finetune"));
}

const dsSelect = (id, list, sel, fits) => `<select id="${id}"><option value="">Choose a dataset…</option>
  <optgroup label="Fits this objective">${list.filter((d) => !fits || fits.includes(d.format)).map((d) => `<option value="${esc(d.name)}" ${d.name === sel ? "selected" : ""}>${esc(d.name)} · ${fmtNum(d.rows)} rows · ${esc(FORMAT_LABEL[d.format] || d.format)}</option>`).join("")}</optgroup>
  ${fits ? `<optgroup label="Other formats">${list.filter((d) => !fits.includes(d.format)).map((d) => `<option value="${esc(d.name)}" ${d.name === sel ? "selected" : ""}>${esc(d.name)} · ${esc(FORMAT_LABEL[d.format] || d.format)}</option>`).join("")}</optgroup>` : ""}
  <option value="__hf">Hugging Face dataset id…</option></select>`;

const PRESETS = {
  quick: { label: "Quick test", train: { epochs: 1, lr: 2e-4, batch_size: 2, grad_accum: 4, max_seq_len: 512 }, note: "minutes - check everything works" },
  balanced: { label: "Balanced", train: { epochs: 2, lr: 2e-4, batch_size: 2, grad_accum: 8, max_seq_len: 1024 }, note: "good default for 1k-20k examples" },
  thorough: { label: "Thorough", train: { epochs: 3, lr: 1e-4, batch_size: 4, grad_accum: 8, max_seq_len: 2048 }, note: "more steps, longer context" },
};
const OBJ_UI = {
  sft: { ic: "chat", t: "Supervised (SFT)", d: "Teach behaviour and skills from chat / instruction examples.", data: "chat, instruction, prompt/completion or Q&A rows" },
  dpo: { ic: "heart", t: "Preference (DPO)", d: "Prefer good answers over bad ones - style, safety, quality.", data: "prompt + chosen + rejected rows" },
  cpt: { ic: "library", t: "Continued pre-training", d: "Absorb domain knowledge from raw text (your documents).", data: "text rows (Knowledge curation output)" },
};

// ======================================================================= fine-tune
function viewFinetune(box, h, opts, data) {
  const apple = D.system()?.kind === "apple";
  let obj = h.objective || (h.format === "preference" ? "dpo" : h.format === "text" ? "cpt" : "sft");
  const F = opts.finetune_defaults;
  box.innerHTML = `
    <div class="mode-grid three">${Object.entries(OBJ_UI).map(([k, o]) => `<button class="mode-card ${k === obj ? "on" : ""}" data-obj="${k}"><span class="ic">${icon(o.ic)}</span><b>${o.t}</b><span class="small dim">${o.d}</span></button>`).join("")}</div>
    <div class="grid mt" data-split="2" style="align-items:start">
      <div class="card col glow" style="gap:12px">
        <h3>${icon("cube")} Model and data</h3>
        ${D.modelSourceHTML("ft", { label: "Base model" })}
        <div class="small dim" style="margin-top:-6px">Instruct / chat models are the best starting point for SFT and DPO. RunPod runs need a Hugging Face repo id.</div>
        <label class="field">Training data <span class="hint" id="ftFits"></span><span id="ftDsWrap"></span></label>
        <div class="input-group" id="ftHfRow" style="display:none"><input id="ftHf" placeholder="HuggingFaceH4/ultrachat_200k"><input id="ftHfSplit" placeholder="split (train)" style="max-width:140px"></div>
        <label class="field">Validation data (optional)<select id="ftEval"><option value="">Hold out a slice of the training data</option>${data.datasets.map((d) => `<option value="${esc(d.name)}">${esc(d.name)} · ${fmtNum(d.rows)} rows</option>`).join("")}</select></label>
        <div class="grid g2"><label class="field">Max examples<input id="ftMax" type="number" value="0"><span class="hint">0 = all</span></label><label class="field">Output name<input id="ftName" placeholder="(model)-ft"></label></div>
        <label class="field">System prompt added to every example (optional)<input id="ftSys" placeholder="You are Acme's support assistant."></label>
        <details><summary class="small">Field mapping (for unusual column names)</summary>
          <div class="grid g3 mt-s"><label class="field">Prompt field<input id="fmP" placeholder="instruction"></label><label class="field">Extra input field<input id="fmI" placeholder="input"></label><label class="field">Response field<input id="fmR" placeholder="output"></label>
          <label class="field">Text field<input id="fmT" placeholder="text"></label><label class="field">Chosen field<input id="fmC" placeholder="chosen"></label><label class="field">Rejected field<input id="fmX" placeholder="rejected"></label></div></details>
      </div>
      <div class="card col" style="gap:12px">
        <h3>${icon("settings")} Method</h3>
        <div class="grid g2"><label class="field">Engine<select id="ftEngine"><option value="torch">PyTorch · ${apple ? "Apple GPU" : D.system()?.kind === "cuda" ? "NVIDIA" : "CPU"} / RunPod</option>${apple ? '<option value="mlx">MLX · fastest on Mac</option>' : ""}</select></label>
          <label class="field">Method<select id="ftMethod">${Object.entries(opts.methods).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("")}</select></label></div>
        <div class="small dim" id="ftHint"></div>
        <div class="chips" id="ftPresets">${Object.entries(PRESETS).map(([k, p]) => `<button class="chip ${k === "balanced" ? "on" : ""}" data-p="${k}" title="${p.note}">${p.label}</button>`).join("")}</div>
        <div class="grid g3">
          <label class="field">Epochs<input id="tEp" type="number" step="0.5" value="${F.train.epochs}"></label>
          <label class="field">Learning rate<input id="tLr" type="number" step="0.00001" value="${F.train.lr}"></label>
          <label class="field">Max length (tokens)<input id="tLen" type="number" value="${F.train.max_seq_len}"></label>
          <label class="field">Batch size<input id="tBs" type="number" value="${F.train.batch_size}"></label>
          <label class="field">Grad. accumulation<input id="tGa" type="number" value="${F.train.grad_accum}"></label>
          <label class="field">Eval fraction<input id="tEv" type="number" step="0.01" value="${F.train.eval_fraction}"></label>
        </div>
        <div class="grid g3 lora-only">
          <label class="field">LoRA rank<input id="lR" type="number" value="${F.lora.r}"></label>
          <label class="field">LoRA alpha<input id="lA" type="number" value="${F.lora.alpha}"></label>
          <label class="field">Dropout<input id="lD" type="number" step="0.01" value="${F.lora.dropout}"></label>
          <label class="field torch-only">Target modules<input id="lT" value="${F.lora.target_modules}"></label>
          <label class="field mlx-only">Layers to adapt<input id="lN" type="number" value="${F.lora.num_layers}"></label>
        </div>
        <div class="row wrap" style="gap:16px">
          <label class="check"><input type="checkbox" id="tGc" checked> Gradient checkpointing (less memory)</label>
          <label class="check sft-only"><input type="checkbox" id="tTop"> Also learn the prompt tokens</label>
          <label class="field dpo-only" style="margin:0">DPO beta <input id="tBeta" type="number" step="0.05" value="0.1" style="width:80px"></label>
          <label class="check"><input type="checkbox" id="tMerge" checked> Merge into a full model</label>
        </div>
        <div class="row between wrap mt-s" style="gap:8px"><button class="btn ghost" id="ftScript">${icon("code")} View script</button>
          <div class="row" style="gap:8px"><button class="btn" id="ftCloud">${icon("cloud")} Train on RunPod</button><button class="btn primary lg" id="ftGo">${icon("rocket")} Train here</button></div></div>
      </div>
    </div>
    <div id="ftRun" class="mt"></div>`;
  D.wireModelSource(box, "ft", { path: h.base || null, repo: h.repo || null });
  const drawDs = () => {
    $("#ftDsWrap", box).innerHTML = dsSelect("ftDs", data.datasets, h.dataset || $("#ftDs", box)?.value || "", FITS[obj]);
    $("#ftFits", box).textContent = `needs ${OBJ_UI[obj].data}`;
    $("#ftDs", box).onchange = (e) => { $("#ftHfRow", box).style.display = e.target.value === "__hf" ? "" : "none"; };
  };
  const sync = () => {
    const eng = $("#ftEngine", box).value, meth = $("#ftMethod", box).value;
    $$(".lora-only", box).forEach((x) => (x.style.display = meth === "full" ? "none" : ""));
    $$(".mlx-only", box).forEach((x) => (x.style.display = eng === "mlx" ? "" : "none"));
    $$(".torch-only", box).forEach((x) => (x.style.display = eng === "mlx" ? "none" : ""));
    $$(".dpo-only", box).forEach((x) => (x.style.display = obj === "dpo" ? "" : "none"));
    $$(".sft-only", box).forEach((x) => (x.style.display = obj === "sft" ? "" : "none"));
    const hints = [];
    if (eng === "mlx" && obj === "dpo") hints.push("⚠ MLX supports SFT and continued pre-training - use PyTorch for DPO.");
    if (meth === "qlora" && D.system()?.kind !== "cuda") hints.push("QLoRA needs NVIDIA - use it with Train on RunPod.");
    if (meth === "full") hints.push("Full fine-tuning needs ~16 bytes per parameter (1B model ≈ 16 GB).");
    if (eng === "mlx") hints.push("MLX trains LoRA on the Apple GPU and writes an MLX model you can deploy with the MLX engine.");
    $("#ftHint", box).textContent = hints.join(" ");
  };
  $$("[data-obj]", box).forEach((b) => (b.onclick = () => { obj = b.dataset.obj; $$("[data-obj]", box).forEach((x) => x.classList.toggle("on", x === b)); h.dataset = $("#ftDs", box).value; drawDs(); sync(); }));
  $("#ftEngine", box).onchange = sync; $("#ftMethod", box).onchange = sync;
  $$("#ftPresets .chip", box).forEach((c) => (c.onclick = () => {
    const p = PRESETS[c.dataset.p].train;
    $("#tEp", box).value = p.epochs; $("#tLr", box).value = p.lr; $("#tBs", box).value = p.batch_size; $("#tGa", box).value = p.grad_accum; $("#tLen", box).value = p.max_seq_len;
    $$("#ftPresets .chip", box).forEach((x) => x.classList.toggle("on", x === c));
  }));
  drawDs(); sync();

  const config = () => {
    const src = D.readModelSource(box, "ft");
    const dsv = $("#ftDs", box).value;
    const fields = Object.fromEntries([["prompt", "fmP"], ["input", "fmI"], ["response", "fmR"], ["text", "fmT"], ["chosen", "fmC"], ["rejected", "fmX"]]
      .map(([k, id]) => [k, $(`#${id}`, box).value.trim()]).filter(([, v]) => v));
    return {
      base: src?.repo || src?.path || "", name: $("#ftName", box).value.trim() || undefined, objective: obj,
      engine: $("#ftEngine", box).value, method: $("#ftMethod", box).value, system_prompt: $("#ftSys", box).value.trim(),
      dataset: { source: dsv === "__hf" ? "hf" : "library", name: dsv === "__hf" ? "" : dsv, hf: dsv === "__hf" ? $("#ftHf", box).value.trim() : "",
        split: $("#ftHfSplit", box).value.trim() || "train", eval_dataset: $("#ftEval", box).value, max_samples: +$("#ftMax", box).value || 0, fields },
      lora: { r: +$("#lR", box).value, alpha: +$("#lA", box).value, dropout: +$("#lD", box).value, target_modules: $("#lT", box).value, num_layers: +$("#lN", box).value },
      train: { epochs: +$("#tEp", box).value, lr: +$("#tLr", box).value, batch_size: +$("#tBs", box).value, grad_accum: +$("#tGa", box).value,
        max_seq_len: +$("#tLen", box).value, eval_fraction: +$("#tEv", box).value, gradient_checkpointing: $("#tGc", box).checked,
        train_on_prompt: $("#tTop", box).checked, dpo_beta: +$("#tBeta", box).value },
      output: { merge: $("#tMerge", box).checked },
    };
  };
  wireRun(box, "finetune", config, "#ftGo", "#ftCloud", "#ftScript", "#ftRun");
}

// ======================================================================= neural-network head
const LAYER_PRESETS = {
  probe: { label: "Linear probe", layers: [] },
  mlp: { label: "MLP", layers: [{ type: "linear", out: 256 }, { type: "activation", fn: "gelu" }, { type: "dropout", p: 0.1 }] },
  deep: { label: "Deep residual MLP", layers: [{ type: "linear", out: 512 }, { type: "activation", fn: "gelu" }, { type: "residual_mlp", hidden: 1024, fn: "gelu", p: 0.1 }, { type: "residual_mlp", hidden: 1024, fn: "gelu", p: 0.1 }, { type: "layernorm" }, { type: "dropout", p: 0.1 }] },
};
const LAYER_LABEL = { linear: "Linear", activation: "Activation", dropout: "Dropout", layernorm: "LayerNorm", batchnorm: "BatchNorm", residual_mlp: "Residual MLP block" };

function headParams(layers, hidden, outputs) {
  let n = 0, d = hidden;
  for (const L of layers) {
    if (L.type === "linear") { n += d * L.out + +L.out; d = +L.out; }
    else if (L.type === "layernorm" || L.type === "batchnorm") n += 2 * d;
    else if (L.type === "residual_mlp") n += d * L.hidden + +L.hidden + L.hidden * d + d + 2 * d;
  }
  return n + d * outputs + outputs;
}

function viewHead(box, h, opts, data) {
  const HD = opts.head_defaults;
  let layers = JSON.parse(JSON.stringify(HD.layers));
  let hidden = null, labels = [];
  box.innerHTML = `
    <div class="grid" data-split="2" style="align-items:start">
      <div class="card col glow" style="gap:12px">
        <h3>${icon("cube")} Backbone and data</h3>
        <div class="desc" style="margin:0">Your own layers on top of any transformer's hidden states - turn an embedding model or LLM into a classifier, multi-label tagger or regressor. Frozen backbones train in seconds.</div>
        ${D.modelSourceHTML("hd", { label: "Backbone model" })}
        <div class="small dim" id="hdHidden"></div>
        <div class="grid g2"><label class="field">Task<select id="hdTask">${Object.entries(opts.head_tasks).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("")}</select></label>
          <label class="field">Labelled data<span id="hdDsWrap"></span></label></div>
        <div class="input-group" id="hdHfRow" style="display:none"><input id="hdHf" placeholder="stanfordnlp/imdb"><input id="hdHfSplit" placeholder="split (train)" style="max-width:140px"></div>
        <div class="grid g3"><label class="field">Text field<input id="hdTf" value="text"></label><label class="field">Second text (pairs)<input id="hdPf" placeholder="optional"></label><label class="field">Label field<input id="hdLf" value="label"></label></div>
        <div class="chips" id="hdLabels"></div>
        <div class="grid g2"><label class="field">Pooling<select id="hdPool"><option value="mean">Mean of tokens (encoders, embeddings)</option><option value="cls">First token [CLS]</option><option value="last">Last token (decoder LLMs)</option><option value="max">Max</option></select></label>
          <label class="field">Backbone<select id="hdMode"><option value="frozen">Frozen (fast: features computed once)</option><option value="lora">LoRA adapters</option><option value="full">Fully trained</option></select></label></div>
        <label class="field">Output name<input id="hdName" placeholder="(backbone)-head"></label>
      </div>
      <div class="card col" style="gap:12px">
        <div class="row between"><h3>${icon("grid")} Network</h3><span class="small dim" id="hdCount"></span></div>
        <div class="chips">${Object.entries(LAYER_PRESETS).map(([k, p]) => `<button class="chip" data-lp="${k}">${p.label}</button>`).join("")}</div>
        <div class="net" id="hdNet"></div>
        <div class="row wrap" style="gap:6px">${Object.entries(LAYER_LABEL).map(([k, l]) => `<button class="btn sm" data-add="${k}">${icon("plus")} ${l}</button>`).join("")}</div>
        <div class="grid g3">
          <label class="field">Epochs<input id="hEp" type="number" value="${HD.train.epochs}"></label>
          <label class="field">Head learning rate<input id="hLr" type="number" step="0.0001" value="${HD.train.lr}"></label>
          <label class="field">Backbone LR<input id="hBlr" type="number" step="0.000001" value="${HD.train.backbone_lr}"></label>
          <label class="field">Batch size<input id="hBs" type="number" value="${HD.train.batch_size}"></label>
          <label class="field">Max length<input id="hLen" type="number" value="${HD.train.max_seq_len}"></label>
          <label class="field">Eval fraction<input id="hEv" type="number" step="0.01" value="${HD.train.eval_fraction}"></label>
        </div>
        <label class="check"><input type="checkbox" id="hBal" checked> Balance classes (weight rare labels up)</label>
        <div class="row between wrap mt-s" style="gap:8px"><button class="btn ghost" id="hdScript">${icon("code")} View script</button>
          <div class="row" style="gap:8px"><button class="btn" id="hdCloud">${icon("cloud")} Train on RunPod</button><button class="btn primary lg" id="hdGo">${icon("rocket")} Train here</button></div></div>
      </div>
    </div>
    <div id="hdRun" class="mt"></div>`;
  D.wireModelSource(box, "hd", { path: h.base || null });
  const drawDs = () => {
    $("#hdDsWrap", box).innerHTML = dsSelect("hdDs", data.datasets, h.dataset || "", FITS.head);
    $("#hdDs", box).onchange = loadLabels;
  };
  const outputs = () => ($("#hdTask", box).value === "regression" ? 1 : Math.max(2, labels.length || 2));
  const drawNet = () => {
    const H = hidden || 768;
    let d = H;
    const rows = layers.map((L, i) => {
      let shape = "";
      if (L.type === "linear") { shape = `${d} → ${L.out}`; d = +L.out; } else shape = `${d}`;
      const params = L.type === "linear" ? `<input type="number" data-k="out" data-i="${i}" value="${L.out}" title="output size">`
        : L.type === "activation" ? `<select data-k="fn" data-i="${i}">${opts.activations.map((a) => `<option ${a === (L.fn || "gelu") ? "selected" : ""}>${a}</option>`).join("")}</select>`
          : L.type === "dropout" ? `<input type="number" step="0.05" data-k="p" data-i="${i}" value="${L.p ?? 0.1}" title="drop probability">`
            : L.type === "residual_mlp" ? `<input type="number" data-k="hidden" data-i="${i}" value="${L.hidden}" title="hidden size">` : "";
      return `<div class="net-layer ${L.type}"><span class="nl-name">${LAYER_LABEL[L.type]}</span>${params}<span class="nl-shape">${shape}</span>
        <span class="row" style="gap:2px"><button class="btn icon ghost sm" data-up="${i}" title="Move up">↑</button><button class="btn icon ghost sm" data-down="${i}" title="Move down">↓</button><button class="btn icon ghost sm" data-rm="${i}">${icon("x")}</button></span></div>`;
    }).join("");
    $("#hdNet", box).innerHTML = `<div class="net-io">Backbone · hidden ${hidden || "?"} → ${esc($("#hdPool", box).value)} pooling</div>${rows}
      <div class="net-io out">Output · ${d} → ${outputs()} ${$("#hdTask", box).value === "regression" ? "value" : "labels"}</div>`;
    $("#hdCount", box).textContent = `${fmtNum(headParams(layers, H, outputs()))} trainable head parameters${hidden ? "" : " (assuming hidden 768)"}`;
    $$("[data-k]", box).forEach((inp) => (inp.onchange = () => { layers[+inp.dataset.i][inp.dataset.k] = inp.type === "number" ? +inp.value : inp.value; drawNet(); }));
    $$("[data-rm]", box).forEach((b) => (b.onclick = () => { layers.splice(+b.dataset.rm, 1); drawNet(); }));
    $$("[data-up]", box).forEach((b) => (b.onclick = () => { const i = +b.dataset.up; if (i > 0) [layers[i - 1], layers[i]] = [layers[i], layers[i - 1]]; drawNet(); }));
    $$("[data-down]", box).forEach((b) => (b.onclick = () => { const i = +b.dataset.down; if (i < layers.length - 1) [layers[i + 1], layers[i]] = [layers[i], layers[i + 1]]; drawNet(); }));
  };
  const loadHidden = async () => {
    const src = D.readModelSource(box, "hd"); if (!src) return;
    try {
      const spec = await api("/api/model-spec", { method: "POST", body: src.path ? { path: src.path } : { repo: src.repo } });
      hidden = spec.hidden; $("#hdHidden", box).textContent = `hidden size ${hidden} · ${spec.params_b ? (spec.params_b < 1 ? Math.round(spec.params_b * 1000) + "M" : spec.params_b.toFixed(1) + "B") + " params" : ""}`;
      if (/llama|qwen|mistral|gemma|phi/i.test(spec.arch || src.path || src.repo || "")) $("#hdPool", box).value = "last";
    } catch { hidden = null; $("#hdHidden", box).textContent = ""; }
    drawNet();
  };
  async function loadLabels() {
    const name = $("#hdDs", box).value;
    $("#hdHfRow", box).style.display = name === "__hf" ? "" : "none";
    labels = [];
    if (name && name !== "__hf") {
      try {
        const s = await api(`/api/datasets/stats?name=${encodeURIComponent(name)}`);
        labels = Object.keys(s.labels || {});
        const f = Object.keys(s.fields || {});
        if (!f.includes($("#hdTf", box).value)) $("#hdTf", box).value = f.find((x) => /text|sentence|content|review/i.test(x)) || f[0] || "text";
        if (!f.includes($("#hdLf", box).value)) $("#hdLf", box).value = f.find((x) => /label|class|category|target|score/i.test(x)) || "label";
      } catch { /* ignore */ }
    }
    $("#hdLabels", box).innerHTML = labels.length ? `<span class="small dim">labels:</span> ${labels.slice(0, 20).map((l) => `<span class="pill">${esc(l)}</span>`).join("")}` : "";
    drawNet();
  }
  $$("[data-lp]", box).forEach((b) => (b.onclick = () => { layers = JSON.parse(JSON.stringify(LAYER_PRESETS[b.dataset.lp].layers)); drawNet(); }));
  $$("[data-add]", box).forEach((b) => (b.onclick = () => {
    const t = b.dataset.add;
    layers.push(t === "linear" ? { type: t, out: 256 } : t === "activation" ? { type: t, fn: "gelu" } : t === "dropout" ? { type: t, p: 0.1 } : t === "residual_mlp" ? { type: t, hidden: 1024, fn: "gelu", p: 0.1 } : { type: t });
    drawNet();
  }));
  ["#hdTask", "#hdPool"].forEach((s) => ($(s, box).onchange = drawNet));
  $("#hd-sel", box).addEventListener("change", loadHidden);
  $("#hd-repo", box)?.addEventListener("change", loadHidden);
  $("#hd-path", box)?.addEventListener("change", loadHidden);
  drawDs(); loadLabels(); loadHidden();
  const config = () => {
    const src = D.readModelSource(box, "hd");
    const dsv = $("#hdDs", box).value;
    return {
      base: src?.repo || src?.path || "", name: $("#hdName", box).value.trim() || undefined, task: $("#hdTask", box).value,
      pooling: $("#hdPool", box).value, backbone_mode: $("#hdMode", box).value, layers,
      dataset: { source: dsv === "__hf" ? "hf" : "library", name: dsv === "__hf" ? "" : dsv, hf: dsv === "__hf" ? $("#hdHf", box).value.trim() : "",
        split: $("#hdHfSplit", box).value.trim() || "train", text_field: $("#hdTf", box).value.trim(), text_pair_field: $("#hdPf", box).value.trim(), label_field: $("#hdLf", box).value.trim() },
      train: { epochs: +$("#hEp", box).value, lr: +$("#hLr", box).value, backbone_lr: +$("#hBlr", box).value, batch_size: +$("#hBs", box).value,
        max_seq_len: +$("#hLen", box).value, eval_fraction: +$("#hEv", box).value, class_weights: $("#hBal", box).checked ? "balanced" : "" },
    };
  };
  wireRun(box, "head", config, "#hdGo", "#hdCloud", "#hdScript", "#hdRun");
}

// ======================================================================= run plumbing (shared)
function wireRun(box, kind, config, goSel, cloudSel, scriptSel, runSel) {
  const follow = (job, result, where) => {
    const out = $(runSel, box);
    trackJob(out, job.id, { title: job.title, onDone: (status) => {
      if (status !== "succeeded") return;
      const path = where === "runpod" ? null : result;
      doneBar(out, `<span class="pill green">${icon("check")} trained</span>
        ${path ? `<button class="btn sm primary" data-x="deploy">${icon("rocket")} Deploy it</button><button class="btn sm" data-x="insight">${icon("sparkles")} Will it work?</button>` : `<button class="btn sm primary" data-x="lib">${icon("library")} Open Library</button>`}
        <span class="small dim mono ellipsis">${esc(path || "downloaded to your models folder")}</span>`);
      $$("[data-x]", out).forEach((b) => (b.onclick = () => {
        if (b.dataset.x === "deploy") D.go("deploy", { path, backend: kind === "head" ? "tasks" : undefined });
        else if (b.dataset.x === "insight") D.openInsight({ path });
        else D.go("library");
      }));
    } });
    out.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  const compile = async (extra) => {
    const r = await api("/api/train/compile", { method: "POST", body: { kind, config: config(), ...extra } });
    if (!r.ok) { toast(r.errors.join(" · "), "err", 8000); return null; }
    if (r.warnings?.length) toast(r.warnings.join(" · "), "info", 7000);
    return r;
  };
  $(goSel, box).onclick = async () => {
    try { const r = await compile({ run: true }); if (r) follow(r.job, r.result, "local"); } catch (e) { toastErr(e); }
  };
  $(scriptSel, box).onclick = async () => {
    try {
      const r = await compile({}); if (!r) return;
      const names = Object.keys(r.files).filter((n) => !n.endsWith(".md"));
      const { el } = openModal(`<div class="row between"><h2>${icon("code")} Generated job</h2><button class="btn icon ghost" data-close>${icon("x")}</button></div>
        <div class="small muted">Written to <span class="mono">${esc(r.out_dir)}</span> when you train. Edit and run it yourself with <code>bash ${kind === "head" ? "run_head.sh" : "run_train.sh"}</code>.</div>
        <div class="tabs mt-s" id="scTabs">${names.map((n, i) => `<button data-f="${esc(n)}" class="${i ? "" : "on"}">${esc(n)}</button>`).join("")}</div>
        <pre class="code-view mt-s" id="scCode"></pre>`);
      el.classList.add("wide");
      const showF = (n) => { $("#scCode", el).textContent = r.files[n]; $$("#scTabs button", el).forEach((b) => b.classList.toggle("on", b.dataset.f === n)); };
      $$("#scTabs button", el).forEach((b) => (b.onclick = () => showF(b.dataset.f)));
      showF(names.includes("train.py") ? "train.py" : names.includes("train_head.py") ? "train_head.py" : names[0]);
    } catch (e) { toastErr(e); }
  };
  $(cloudSel, box).onclick = () => {
    const cfg = config();
    if (!/^[\w.-]+\/[\w.-]+$/.test(cfg.base)) return toast("For RunPod, choose the base model as a Hugging Face repo id (org/name)", "err", 7000);
    D.openCloudRun({ kind, title: kind === "head" ? "Train the head on RunPod" : "Fine-tune on RunPod", suggest: { kind, config: cfg },
      submit: (cloud) => api("/api/cloudrun/train", { method: "POST", body: { ...cloud, kind, config: cfg } }),
      onJob: (job) => follow(job, null, "runpod") });
  };
}

// ======================================================================= runs
async function viewRuns(box) {
  const jobs = (await api("/api/jobs")).filter((j) => ["train", "synth", "generate", "curate", "dataset"].includes(j.kind) || (j.kind === "cloudrun" && /Fine-tune|head|Generate/.test(j.title)));
  box.innerHTML = `<div class="card">${jobs.length ? `<div class="col" style="gap:8px">${jobs.map((j) => `
    <div class="run-row row between" data-j="${j.id}"><div style="min-width:0"><b class="ellipsis">${esc(j.title)}</b><div class="small dim ellipsis">${esc(j.meta?.output || j.meta?.dataset || j.last_line || "")}</div></div>
      <span class="pill ${j.status === "succeeded" ? "green" : j.status === "failed" ? "red" : j.status === "running" ? "amber" : ""}">${esc(j.status)}</span></div>`).join("")}</div>`
    : `<div class="empty"><div class="big">${icon("chart")}</div><h3 style="margin:0;color:var(--text)">No runs yet</h3><div class="mt-s">Training, generation and curation jobs from this session appear here.</div></div>`}</div>
    <div id="runView" class="mt"></div>`;
  $$("[data-j]", box).forEach((r) => (r.onclick = () => {
    const j = jobs.find((x) => x.id === r.dataset.j);
    trackJob($("#runView", box), j.id, { title: j.title, chart: ["train", "cloudrun"].includes(j.kind) });
  }));
}

export { fmtBadgeDs };
