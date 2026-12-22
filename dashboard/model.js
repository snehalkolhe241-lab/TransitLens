import { LABELS, el, fmt } from "./format.js";
import { disagrees } from "./navigator.js";

const THRESHOLD = 0.5;
// Drawn in this order; the headline model is last so it sits on top.
const MODELS = [
  { key: "baseline", name: "Period, duration, depth (trees)", color: "#6f727a", width: 1.2, dash: [] },
  { key: "pipeline", name: "All DR24 pipeline fits (trees)", color: "#9a8fb0", width: 1.2, dash: [] },
  { key: "cnn_global", name: "CNN, global view only", color: "#5f8294", width: 1.2, dash: [5, 3] },
  { key: "cnn_local", name: "CNN, local view only", color: "#8aafc0", width: 1.2, dash: [2, 3] },
  { key: "cnn", name: "Two-view CNN", color: "#e8ecef", width: 2, dash: [] },
];

/** Rank AUC (Mann–Whitney) of one model's out-of-fold scores. */
export function auc(rows, key) {
  const pos = rows.filter((r) => r.planet === 1).map((r) => r.scores[key]);
  const neg = rows.filter((r) => r.planet !== 1).map((r) => r.scores[key]);
  if (!pos.length || !neg.length) return null;
  let wins = 0;
  for (const p of pos) for (const n of neg) wins += p > n ? 1 : p === n ? 0.5 : 0;
  return wins / (pos.length * neg.length);
}

function rocPoints(rows, key) {
  const P = rows.filter((r) => r.planet === 1).length;
  const N = rows.length - P;
  if (!P || !N) return null;
  const pts = [[0, 0]];
  let tp = 0;
  let fp = 0;
  [...rows].sort((a, b) => b.scores[key] - a.scores[key]).forEach((r) => {
    if (r.planet === 1) tp += 1;
    else fp += 1;
    pts.push([fp / N, tp / P]);
  });
  return pts;
}

function confusion(rows, key) {
  const c = { tp: 0, fp: 0, fn: 0, tn: 0 };
  for (const r of rows) {
    const call = r.scores[key] >= THRESHOLD;
    if (r.planet === 1) c[call ? "tp" : "fn"] += 1;
    else c[call ? "fp" : "tn"] += 1;
  }
  return c;
}

function canvasPlot(draw, label) {
  const canvas = el("canvas", { role: "img", "aria-label": label });
  const paint = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = '10px "Azeret Mono", ui-monospace, monospace';
    draw(ctx, w, h);
  };
  new ResizeObserver(paint).observe(canvas);
  return canvas;
}

function rocCanvas(curves) {
  return canvasPlot((ctx, w, h) => {
    const pad = 34;
    const size = Math.min(w, h) - pad - 10;
    const ox = pad;
    const oy = 10;
    const px = (x) => ox + x * size;
    const py = (y) => oy + (1 - y) * size;
    ctx.strokeStyle = "#1c1f25";
    for (let i = 0; i <= 4; i += 1) {
      ctx.beginPath();
      ctx.moveTo(px(0), py(i / 4) + 0.5);
      ctx.lineTo(px(1), py(i / 4) + 0.5);
      ctx.moveTo(px(i / 4) + 0.5, py(0));
      ctx.lineTo(px(i / 4) + 0.5, py(1));
      ctx.stroke();
    }
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = "#3a3d45";
    ctx.beginPath();
    ctx.moveTo(px(0), py(0));
    ctx.lineTo(px(1), py(1));
    ctx.stroke();
    ctx.fillStyle = "#92949a";
    ctx.textAlign = "center";
    ctx.setLineDash([]);
    ctx.fillText("0", px(0), py(0) + 10);
    ctx.fillText("1", px(1), py(0) + 10);
    ctx.fillText("1", px(0) - 10, py(1));
    ctx.fillText("false positive rate", px(0.5), py(0) + 24);
    ctx.save();
    ctx.translate(10, py(0.5));
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("true positive rate", 0, 0);
    ctx.restore();
    for (const m of MODELS) {
      const pts = curves[m.key];
      if (!pts) continue;
      ctx.strokeStyle = m.color;
      ctx.lineWidth = m.width;
      ctx.setLineDash(m.dash);
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y))));
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }, "ROC curves of all five models on out-of-fold scores");
}

function stripCanvas(rows) {
  const labels = Object.keys(LABELS);
  return canvasPlot((ctx, w, h) => {
    const left = 44;
    const right = 12;
    const row = (h - 24) / labels.length;
    const px = (p) => left + p * (w - left - right);
    ctx.strokeStyle = "#2b2e35";
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(px(THRESHOLD) + 0.5, 0);
    ctx.lineTo(px(THRESHOLD) + 0.5, h - 20);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#92949a";
    ctx.textAlign = "center";
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => ctx.fillText(t.toFixed(2), px(t), h - 6));
    labels.forEach((label, i) => {
      const cy = row * i + row / 2;
      ctx.fillStyle = "#92949a";
      ctx.textAlign = "left";
      ctx.fillText(label, 0, cy + 3);
      ctx.strokeStyle = "#1c1f25";
      ctx.beginPath();
      ctx.moveTo(left, cy + 0.5);
      ctx.lineTo(w - right, cy + 0.5);
      ctx.stroke();
      rows
        .filter((r) => r.label === label)
        .forEach((r, j) => {
          const jitter = (((j * 37) % 11) / 10 - 0.5) * row * 0.7;
          ctx.beginPath();
          ctx.arc(px(r.prob), cy + jitter, 2.5, 0, Math.PI * 2);
          if (disagrees(r)) {
            ctx.fillStyle = LABELS[label].color;
            ctx.fill();
          } else {
            ctx.strokeStyle = LABELS[label].color;
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        });
    });
  }, "Out-of-fold CNN score for every TCE, grouped by label");
}

const ci = (m, key, digits = 3) => `${fmt(m[key], digits)} (${fmt(m[`${key}_lo`], digits)}–${fmt(m[`${key}_hi`], digits)})`;

export function renderModel(root, rows, metrics) {
  const stars = new Set(rows.map((r) => r.kepid)).size;
  const planets = rows.filter((r) => r.planet === 1).length;
  const byKey = Object.fromEntries(metrics.map((m) => [m.model, m]));
  const curves = Object.fromEntries(MODELS.map((m) => [m.key, rocPoints(rows, m.key)]));
  const c = confusion(rows, "cnn");
  const precision = c.tp + c.fp ? c.tp / (c.tp + c.fp) : null;
  const recall = c.tp + c.fn ? c.tp / (c.tp + c.fn) : null;

  const metricsBlock = metrics.length
    ? el("div", { class: "table-wrap" }, el(
        "table",
        { class: "data-table" },
        el(
          "thead",
          {},
          el("tr", {}, ["Model", "ROC AUC (95% CI)", "PR AUC (95% CI)", "Precision", "Recall", "AUC by fold"].map((h) => el("th", { scope: "col" }, h)))
        ),
        el(
          "tbody",
          {},
          MODELS.filter((m) => byKey[m.key]).map((m) => {
            const row = byKey[m.key];
            return el(
              "tr",
              {},
              el("th", { scope: "row" }, el("span", { class: "swatch line", style: `background:${m.color}` }), m.name),
              el("td", {}, ci(row, "auc")),
              el("td", {}, ci(row, "ap")),
              el("td", {}, fmt(row.precision, 3)),
              el("td", {}, fmt(row.recall, 3)),
              el("td", {}, `${fmt(row.fold_auc_mean, 3)} ± ${fmt(row.fold_auc_std, 3)}`)
            );
          })
        )
      ))
    : el("p", { class: "unavailable" }, "No evaluation results yet. Run src/cv_eval.py to write results/metrics.csv.");

  root.replaceChildren(
    el(
      "header",
      { class: "page-head" },
      el("h1", { id: "model-title" }, "Model evaluation"),
      el(
        "p",
        {},
        `${rows.length} TCEs on ${stars} Kepler stars, ${planets} of them planet candidates (${((planets / rows.length) * 100).toFixed(0)}%). Five-fold cross-validation, with folds split by star: every score below comes from a model that never saw that star.`
      )
    ),

    el(
      "section",
      { class: "model-sec" },
      el("h2", {}, "Out-of-fold results"),
      el(
        "p",
        { class: "sec-note" },
        `Intervals are 95% bootstrap intervals, resampling stars. Precision and recall use a 0.5 threshold on the planet class. A model with no skill scores a PR AUC near the planet fraction, ${(planets / rows.length).toFixed(2)}.`
      ),
      metricsBlock,
      el(
        "p",
        { class: "sec-note" },
        "The two single-view CNNs are an ablation: they show how much each view adds. The pipeline-feature model uses only DR24 fit columns, never the Autovetter outputs."
      )
    ),

    el(
      "section",
      { class: "model-sec model-split" },
      el(
        "div",
        { class: "roc" },
        el("h2", {}, "ROC, all folds pooled"),
        el("p", { class: "sec-note" }, "Recomputed in the browser from the out-of-fold scores."),
        rocCanvas(curves),
        el(
          "ul",
          { class: "legend" },
          MODELS.map((m) =>
            el("li", {}, el("span", { class: "swatch line", style: `background:${m.color}` }), `${m.name} · AUC ${fmt(auc(rows, m.key), 3)}`)
          )
        )
      ),
      el(
        "div",
        { class: "splits" },
        el("h2", {}, "Two-view CNN at 0.5"),
        el("p", { class: "sec-note" }, "Planet means PC. AFP and NTP count as not planet."),
        el(
          "div",
          { class: "split-col" },
          el("p", { class: "split-n" }, `${rows.length} TCEs · ${stars} stars`),
          el(
            "table",
            { class: "confusion" },
            el("thead", {}, el("tr", {}, el("td", {}), el("th", { scope: "col" }, "Called planet"), el("th", { scope: "col" }, "Called not"))),
            el(
              "tbody",
              {},
              el("tr", {}, el("th", { scope: "row" }, "PC"), el("td", { class: "hit" }, String(c.tp)), el("td", {}, String(c.fn))),
              el("tr", {}, el("th", { scope: "row" }, "Not PC"), el("td", {}, String(c.fp)), el("td", { class: "hit" }, String(c.tn)))
            )
          ),
          el(
            "dl",
            { class: "readout" },
            el("dt", {}, "Precision"),
            el("dd", {}, fmt(precision, 3)),
            el("dt", {}, "Recall"),
            el("dd", {}, fmt(recall, 3))
          )
        )
      )
    ),

    el(
      "section",
      { class: "model-sec" },
      el("h2", {}, "Scores by label"),
      el(
        "p",
        { class: "sec-note" },
        "Each mark is one TCE. Filled marks are where the model's call disagrees with the DR24 label; outlines agree. The dashed line is the 0.5 threshold."
      ),
      stripCanvas(rows),
      el(
        "p",
        { class: "sec-note" },
        `Limits: the labels are Autovetter classifications, not confirmations, and some PC are eclipsing binaries. The sample is ${stars} of about 12,700 stars. Kepler DR24 only.`
      )
    )
  );
}
