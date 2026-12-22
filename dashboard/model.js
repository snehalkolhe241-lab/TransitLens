import { LABELS, el, fmt } from "./format.js";

const SPLITS = [
  { key: "train", name: "Train", color: "#6f727a" },
  { key: "val", name: "Validation", color: "#9a8fb0" },
  { key: "test", name: "Test", color: "#8aafc0" },
];
const THRESHOLD = 0.5;

/** Rank AUC (Mann–Whitney). Null when a split has only one class. */
export function auc(rows) {
  const pos = rows.filter((r) => r.planet === 1).map((r) => r.prob);
  const neg = rows.filter((r) => r.planet !== 1).map((r) => r.prob);
  if (!pos.length || !neg.length) return null;
  let wins = 0;
  for (const p of pos) for (const n of neg) wins += p > n ? 1 : p === n ? 0.5 : 0;
  return wins / (pos.length * neg.length);
}

function rocPoints(rows) {
  const P = rows.filter((r) => r.planet === 1).length;
  const N = rows.length - P;
  if (!P || !N) return null;
  const pts = [[0, 0]];
  let tp = 0;
  let fp = 0;
  [...rows].sort((a, b) => b.prob - a.prob).forEach((r) => {
    if (r.planet === 1) tp += 1;
    else fp += 1;
    pts.push([fp / N, tp / P]);
  });
  return pts;
}

function confusion(rows) {
  const c = { tp: 0, fp: 0, fn: 0, tn: 0 };
  for (const r of rows) {
    const call = r.prob >= THRESHOLD;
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

function rocCanvas(bySplit) {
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
    ctx.setLineDash([]);
    ctx.fillStyle = "#92949a";
    ctx.textAlign = "center";
    ctx.fillText("0", px(0), py(0) + 10);
    ctx.fillText("1", px(1), py(0) + 10);
    ctx.fillText("1", px(0) - 10, py(1));
    ctx.fillText("false positive rate", px(0.5), py(0) + 24);
    ctx.save();
    ctx.translate(10, py(0.5));
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("true positive rate", 0, 0);
    ctx.restore();
    for (const split of SPLITS) {
      const pts = bySplit[split.key].roc;
      if (!pts) continue;
      ctx.strokeStyle = split.color;
      ctx.lineWidth = split.key === "test" ? 1.8 : 1.2;
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y))));
      ctx.stroke();
    }
  }, "ROC curves for the CNN on train, validation and test splits");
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
          const jitter = (((j * 37) % 11) / 10 - 0.5) * row * 0.5;
          ctx.beginPath();
          ctx.arc(px(r.prob), cy + jitter, 3, 0, Math.PI * 2);
          if (r.split === "test") {
            ctx.fillStyle = LABELS[label].color;
            ctx.fill();
          } else {
            ctx.strokeStyle = LABELS[label].color;
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        });
    });
  }, "CNN output for every cached TCE, grouped by label");
}

export function renderModel(root, rows, metrics) {
  const bySplit = {};
  for (const split of SPLITS) {
    const subset = rows.filter((r) => r.split === split.key);
    const c = confusion(subset);
    bySplit[split.key] = {
      rows: subset,
      stars: new Set(subset.map((r) => r.kepid)).size,
      auc: auc(subset),
      roc: rocPoints(subset),
      c,
      precision: c.tp + c.fp ? c.tp / (c.tp + c.fp) : null,
      recall: c.tp + c.fn ? c.tp / (c.tp + c.fn) : null,
    };
  }
  const test = bySplit.test;

  const metricsBlock = metrics.length
    ? el(
        "table",
        { class: "data-table" },
        el("thead", {}, el("tr", {}, ["Model", "AUC", "Precision", "Recall", "TCEs", "Stars"].map((h) => el("th", { scope: "col" }, h)))),
        el(
          "tbody",
          {},
          metrics.map((m) =>
            el(
              "tr",
              {},
              el("th", { scope: "row" }, m.model === "cnn" ? "Two-view CNN" : m.model === "baseline" ? "Gradient-boosted baseline" : m.model),
              el("td", {}, fmt(m.auc, 3)),
              el("td", {}, fmt(m.precision, 3)),
              el("td", {}, fmt(m.recall, 3)),
              el("td", {}, String(m.n_tce)),
              el("td", {}, String(m.n_stars))
            )
          )
        )
      )
    : el("p", { class: "unavailable" }, "No evaluation results yet. Run src/evaluate.py to write results/metrics.csv.");

  root.replaceChildren(
    el(
      "header",
      { class: "page-head" },
      el("h1", { id: "model-title" }, "Model evaluation"),
      el(
        "p",
        {},
        `The held-out test split has ${test.rows.length} TCEs on ${test.stars} stars. Every number below comes from the cached sample, which is too small to support a scientific claim.`
      )
    ),

    el(
      "section",
      { class: "model-sec" },
      el("h2", {}, "Held-out test results"),
      el("p", { class: "sec-note" }, "From results/metrics.csv, written by the evaluation script. Precision and recall use a 0.5 threshold on the planet class."),
      metricsBlock,
      el("p", { class: "sec-note" }, "Feature importance was not computed for either model, so it is not shown.")
    ),

    el(
      "section",
      { class: "model-sec model-split" },
      el(
        "div",
        { class: "roc" },
        el("h2", {}, "ROC by split"),
        el("p", { class: "sec-note" }, "Recomputed in the browser from the CNN scores served for the cached TCEs."),
        rocCanvas(bySplit),
        el(
          "ul",
          { class: "legend" },
          SPLITS.map((s) =>
            el("li", {}, el("span", { class: "swatch line", style: `background:${s.color}` }), `${s.name} · AUC ${bySplit[s.key].auc === null ? "n/a" : fmt(bySplit[s.key].auc, 3)}`)
          )
        )
      ),
      el(
        "div",
        { class: "splits" },
        el("h2", {}, "Confusion at 0.5"),
        el("p", { class: "sec-note" }, "Planet means PC. AFP and NTP count as not planet."),
        el(
          "div",
          { class: "split-grid" },
          SPLITS.map((s) => {
            const d = bySplit[s.key];
            return el(
              "div",
              { class: "split-col" },
              el("h3", {}, s.name),
              el("p", { class: "split-n" }, `${d.rows.length} TCEs · ${d.stars} stars`),
              el(
                "table",
                { class: "confusion" },
                el("thead", {}, el("tr", {}, el("td", {}), el("th", { scope: "col" }, "Called planet"), el("th", { scope: "col" }, "Called not"))),
                el(
                  "tbody",
                  {},
                  el("tr", {}, el("th", { scope: "row" }, "PC"), el("td", { class: "hit" }, String(d.c.tp)), el("td", {}, String(d.c.fn))),
                  el("tr", {}, el("th", { scope: "row" }, "Not PC"), el("td", {}, String(d.c.fp)), el("td", { class: "hit" }, String(d.c.tn)))
                )
              ),
              el(
                "dl",
                { class: "readout" },
                el("dt", {}, "Precision"),
                el("dd", {}, fmt(d.precision, 3)),
                el("dt", {}, "Recall"),
                el("dd", {}, fmt(d.recall, 3))
              )
            );
          })
        )
      )
    ),

    el(
      "section",
      { class: "model-sec" },
      el("h2", {}, "Scores by label"),
      el("p", { class: "sec-note" }, "Each mark is one cached TCE. Filled marks are test TCEs; outlines are train and validation. The dashed line is the 0.5 threshold."),
      stripCanvas(rows),
      el(
        "table",
        { class: "data-table compact" },
        el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Label"), SPLITS.map((s) => el("th", { scope: "col" }, s.name)), el("th", { scope: "col" }, "All"))),
        el(
          "tbody",
          {},
          Object.entries(LABELS).map(([key, info]) =>
            el(
              "tr",
              {},
              el("th", { scope: "row" }, el("span", { class: "swatch", style: `background:${info.color}` }), info.name),
              SPLITS.map((s) => el("td", {}, String(bySplit[s.key].rows.filter((r) => r.label === key).length))),
              el("td", {}, String(rows.filter((r) => r.label === key).length))
            )
          )
        )
      )
    )
  );
}
