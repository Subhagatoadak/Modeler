// Shared pieces for Data Studio and Train: live job panels with progress, ETA and loss/metric charts.
import { api, $, esc, icon, fmtDur, consoleHTML, attachConsole } from "./core.js";

// mlx-lm: classic "Iter 5: Train loss 3.4" lines, and the newer table rows "   5    3.448 ▼   23   0.1k" / "   7    val 0.162"
const MLX_TRAIN = /Iter (\d+): Train loss ([\d.]+)|^\s*(\d+)\s+([\d.]+)\s+[▼▲=·-]?\s+[\d.]+\s/;
const MLX_VAL = /Iter (\d+): Val loss ([\d.]+)|^\s*(\d+)\s+val\s+([\d.]+)/;

/** Small SVG line chart. series: [{name, color, points: [[x, y]...], dots}] */
export function lineChart(series, { height = 170, yLabel = "" } = {}) {
  const pts = series.flatMap((s) => s.points);
  if (pts.length < 1) return `<div class="chart-empty small dim">The chart appears after the first steps.</div>`;
  const W = 600, H = height, P = { l: 44, r: 12, t: 12, b: 24 };
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
  const pad = (y1 - y0) * 0.08; y0 -= pad; y1 += pad;
  const X = (x) => P.l + ((x - x0) / (x1 - x0)) * (W - P.l - P.r);
  const Y = (y) => H - P.b - ((y - y0) / (y1 - y0)) * (H - P.t - P.b);
  const ticks = [0, 0.5, 1].map((f) => y0 + f * (y1 - y0));
  const grid = ticks.map((t) => `<line x1="${P.l}" x2="${W - P.r}" y1="${Y(t)}" y2="${Y(t)}" class="cg"/><text x="${P.l - 6}" y="${Y(t) + 4}" text-anchor="end" class="ct">${t >= 100 ? t.toFixed(0) : t.toFixed(t >= 10 ? 1 : 3)}</text>`).join("");
  const lines = series.filter((s) => s.points.length).map((s) => {
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    const dots = s.dots || s.points.length < 3 ? s.points.map((p) => `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="3.5" fill="${s.color}"/>`).join("") : "";
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>${dots}`;
  }).join("");
  const legend = series.filter((s) => s.points.length).map((s) => `<span style="--c:${s.color}">${esc(s.name)} <b>${fmtV(s.points.at(-1)[1])}</b></span>`).join("");
  return `<svg viewBox="0 0 ${W} ${H}" class="lchart" preserveAspectRatio="none">${grid}${lines}
    <text x="${W - P.r}" y="${H - 6}" text-anchor="end" class="ct">${esc(yLabel)}</text></svg><div class="legend">${legend}</div>`;
}
const fmtV = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(3) : v.toFixed(4));

/**
 * A job panel: progress bar + ETA, a chart of losses/metrics parsed from PROGRESS lines (and mlx-lm output), and the log.
 * opts: {title, chart: bool, onDone(status, state)}
 */
export function trackJob(box, jobId, { title = "Job", chart = true, onDone } = {}) {
  box.innerHTML = `<div class="card job-panel">
      <div class="row between wrap"><b class="ellipsis">${esc(title)}</b><span class="small muted" data-jp-eta></span></div>
      <div class="pbar mt-s"><i data-jp-bar style="width:0%"></i></div>
      <div class="row between small dim mt-s"><span data-jp-step>starting…</span><span data-jp-extra></span></div>
      ${chart ? `<div class="jp-chart mt" data-jp-chart></div>` : ""}
      <div class="mt" data-jp-console>${consoleHTML(title)}</div>
    </div>`;
  const st = { total: 0, step: 0, loss: [], eval: [], metrics: {}, done: false, result: null };
  let raf = 0;
  const paint = () => {
    raf = 0;
    const pct = st.total ? Math.min(100, (100 * st.step) / st.total) : 0;
    $("[data-jp-bar]", box).style.width = `${st.done ? 100 : pct}%`;
    $("[data-jp-step]", box).textContent = st.total ? `${st.phase ? st.phase + " · " : ""}${st.step} / ${st.total}${st.unit ? " " + st.unit : ""}` : (st.phase || "starting…");
    $("[data-jp-eta]", box).textContent = st.done ? "" : st.eta != null ? `about ${fmtDur(st.eta)} left` : "";
    const m = Object.entries(st.metrics).map(([k, v]) => `${k.replace(/_/g, " ")} ${fmtV(v)}`).join(" · ");
    $("[data-jp-extra]", box).textContent = m;
    if (!chart) return;
    const series = [{ name: "train loss", color: "rgb(var(--a1))", points: st.loss }, { name: "eval loss", color: "#f59e0b", points: st.eval, dots: true }];
    const metricSeries = Object.entries(st.metricPts || {}).map(([k, pts], i) => ({ name: k.replace(/_/g, " "), color: ["#10b981", "#06b6d4", "#ec4899"][i % 3], points: pts, dots: true }));
    $("[data-jp-chart]", box).innerHTML = st.loss.length || st.eval.length || metricSeries.length
      ? `<div class="grid ${metricSeries.length ? "g2" : ""}" style="gap:14px"><div>${lineChart(series, { yLabel: "loss" })}</div>${metricSeries.length ? `<div>${lineChart(metricSeries, { yLabel: "eval metric" })}</div>` : ""}</div>`
      : `<div class="chart-empty small dim">${st.unit === "rows" ? "" : "The loss chart appears after the first steps."}</div>`;
  };
  const onLine = (l) => {
    let d = null;
    if (l.startsWith("PROGRESS ")) { try { d = JSON.parse(l.slice(9)); } catch { return; } }
    else {
      const t = l.match(MLX_TRAIN), v = l.match(MLX_VAL);
      if (v) d = { step: +(v[1] || v[3]), eval_loss: +(v[2] || v[4]) }; else if (t) d = { step: +(t[1] || t[3]), loss: +(t[2] || t[4]) }; else return;
    }
    if (d.total) st.total = d.total;
    if (d.done === true) st.done = true;
    if (d.phase === "features") { st.phase = "computing features"; st.step = d.done; st.total = d.total; }
    if (d.step != null) { st.step = d.step; st.phase = ""; st.unit = "steps"; }
    if (typeof d.done === "number" && d.phase == null) { st.step = d.done; st.unit = "rows"; }
    if (d.eta != null) st.eta = d.eta;
    if (d.loss != null) st.loss.push([d.step ?? st.loss.length, d.loss]);
    if (d.eval_loss != null) st.eval.push([d.step ?? st.eval.length, d.eval_loss]);
    for (const k of ["accuracy", "macro_f1", "micro_f1", "mae", "rmse", "reward_acc", "eval_reward_acc", "exact_match"]) {
      if (d[k] != null) {
        st.metrics[k] = d[k];
        if (!["reward_acc"].includes(k)) (st.metricPts ||= {})[k] = [...((st.metricPts || {})[k] || []), [d.step ?? 0, d[k]]];
      }
    }
    if (!raf) raf = requestAnimationFrame(paint);
  };
  paint();
  attachConsole($("[data-jp-console]", box), jobId, {
    title, onLine,
    onDone: async (status) => {
      st.done = status === "succeeded"; paint();
      let job = null; try { job = (await api("/api/jobs")).find((j) => j.id === jobId); } catch { /* ignore */ }
      onDone?.(status, job);
    },
  });
  return st;
}

/** Buttons after a job: rendered into `.job-panel` top. */
export function doneBar(box, html) {
  const panel = $(".job-panel", box);
  if (!panel) return;
  panel.insertAdjacentHTML("afterbegin", `<div class="done-bar row wrap">${html}</div>`);
}

export const FORMAT_LABEL = {
  messages: "chat", instruction: "instruction", prompt_completion: "prompt/completion", qa: "Q&A",
  preference: "preference", classification: "labelled text", text: "text", custom: "custom", empty: "empty",
};
export const FORMAT_TONE = { messages: "green", instruction: "green", prompt_completion: "green", qa: "green", preference: "violet", classification: "amber", text: "cyan" };

export const fmtBadgeDs = (f) => `<span class="pill ${FORMAT_TONE[f] || ""}">${esc(FORMAT_LABEL[f] || f)}</span>`;

/** Which datasets suit which training objective. */
export const FITS = {
  sft: ["messages", "instruction", "prompt_completion", "qa"],
  dpo: ["preference"],
  cpt: ["text", "messages", "instruction", "prompt_completion", "qa"],
  head: ["classification"],
};

export { icon };
