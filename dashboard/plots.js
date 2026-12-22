import { prefersReducedMotion } from "./format.js";

const INK = { grid: "#1c1f25", axis: "#2b2e35", text: "#92949a", bright: "#e8e5df", gold: "#c7a878", panel: "#101216" };
const PAD = { l: 44, r: 12, t: 10, b: 24 };
const MONO = '10px "Azeret Mono", ui-monospace, monospace';

function niceTicks(lo, hi, count) {
  const span = hi - lo || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

const easeOut = (t) => 1 - (1 - t) ** 4;

/**
 * One scientific plot on a canvas. Series y-values are evenly spaced over xRange; null breaks the line.
 * spec: { xRange, xLabel, fmtX, fmtY, yRange?, series: [{ y, color, width, dots? }], vlines?, hline?, ticks? }
 */
export class Plot {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.spec = null;
    this.shown = null;
    this.message = "";
    this.hoverX = null;
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      this.hoverX = e.clientX - rect.left;
      this.draw();
    });
    canvas.addEventListener("pointerleave", () => {
      this.hoverX = null;
      this.draw();
    });
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  /** Move the playback marker (x in the plot's own units, or null to hide it). Redraws are coalesced to one per frame. */
  setMarker(x) {
    if (x === this.marker) return;
    this.marker = x;
    if (this.queued) return;
    this.queued = true;
    requestAnimationFrame(() => {
      this.queued = false;
      this.draw();
    });
  }

  setMessage(text) {
    this.message = text;
    if (text) this.spec = this.shown = null;
    this.draw();
  }

  setSpec(spec) {
    const prev = this.shown;
    this.message = "";
    this.spec = spec;
    cancelAnimationFrame(this.raf);
    const tweenable =
      prev && prev.series[0] && spec.series[0] && prev.series[0].y.length === spec.series[0].y.length && !prefersReducedMotion();
    if (!tweenable) {
      this.shown = spec;
      this.alpha = prev ? 0 : 1;
      this.fade();
      return;
    }
    const from = prev.series[0].y;
    const fromRange = prev.yRange;
    const start = performance.now();
    const step = (now) => {
      const k = easeOut(Math.min(1, (now - start) / 480));
      const y = spec.series[0].y.map((v, i) => (v === null || from[i] === null ? v : from[i] + (v - from[i]) * k));
      const yRange = [fromRange[0] + (spec.yRange[0] - fromRange[0]) * k, fromRange[1] + (spec.yRange[1] - fromRange[1]) * k];
      this.shown = { ...spec, yRange, series: [{ ...spec.series[0], y }, ...spec.series.slice(1)] };
      this.alpha = 1;
      this.draw();
      if (k < 1) this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }

  fade() {
    if (prefersReducedMotion()) this.alpha = 1;
    this.draw();
    if (this.alpha < 1) {
      this.alpha = Math.min(1, this.alpha + 0.08);
      this.raf = requestAnimationFrame(() => this.fade());
    }
  }

  draw() {
    const { ctx, canvas } = this;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);
    ctx.font = MONO;
    if (!this.shown) {
      ctx.fillStyle = INK.text;
      ctx.textAlign = "center";
      ctx.fillText(this.message || "", w / 2, h / 2);
      return;
    }
    const s = this.shown;
    const [x0, x1] = s.xRange;
    const [y0, y1] = s.yRange;
    const pw = w - PAD.l - PAD.r;
    const ph = h - PAD.t - PAD.b;
    const px = (x) => PAD.l + ((x - x0) / (x1 - x0)) * pw;
    const py = (y) => PAD.t + (1 - (y - y0) / (y1 - y0)) * ph;

    ctx.lineWidth = 1;
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (const t of niceTicks(y0, y1, 3)) {
      ctx.strokeStyle = INK.grid;
      ctx.beginPath();
      ctx.moveTo(PAD.l, Math.round(py(t)) + 0.5);
      ctx.lineTo(w - PAD.r, Math.round(py(t)) + 0.5);
      ctx.stroke();
      ctx.fillStyle = INK.text;
      ctx.fillText(s.fmtY(t), PAD.l - 6, py(t));
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of niceTicks(x0, x1, Math.max(3, Math.floor(pw / 90)))) {
      ctx.fillStyle = INK.text;
      ctx.fillText(s.fmtX(t), px(t), h - PAD.b + 7);
    }
    ctx.strokeStyle = INK.axis;
    ctx.beginPath();
    ctx.moveTo(PAD.l, h - PAD.b + 0.5);
    ctx.lineTo(w - PAD.r, h - PAD.b + 0.5);
    ctx.stroke();

    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD.l, PAD.t, pw, ph);
    ctx.clip();
    ctx.globalAlpha = this.alpha ?? 1;

    if (s.band) {
      const bx = px(s.band.from);
      ctx.fillStyle = "rgba(199,168,120,0.09)";
      ctx.fillRect(bx, PAD.t, Math.max(px(s.band.to) - bx, 2), ph);
    }
    for (const v of s.vlines ?? []) {
      ctx.strokeStyle = v.color;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(Math.round(px(v.x)) + 0.5, PAD.t);
      ctx.lineTo(Math.round(px(v.x)) + 0.5, h - PAD.b);
      ctx.stroke();
    }
    if (s.hline) {
      ctx.strokeStyle = s.hline.color;
      ctx.beginPath();
      ctx.moveTo(PAD.l, Math.round(py(s.hline.y)) + 0.5);
      ctx.lineTo(w - PAD.r, Math.round(py(s.hline.y)) + 0.5);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    [...s.series].reverse().forEach((series) => {
      const n = series.y.length;
      const xAt = (i) => px(x0 + ((x1 - x0) * i) / (n - 1));
      if (series.dots) {
        ctx.fillStyle = series.color;
        series.y.forEach((v, i) => v !== null && ctx.fillRect(xAt(i) - 0.5, py(v) - 0.5, 1.2, 1.2));
        return;
      }
      ctx.strokeStyle = series.color;
      ctx.lineWidth = series.width ?? 1.2;
      ctx.lineJoin = "round";
      ctx.beginPath();
      let pen = false;
      series.y.forEach((v, i) => {
        if (v === null) return (pen = false);
        if (pen) ctx.lineTo(xAt(i), py(v));
        else ctx.moveTo(xAt(i), py(v));
        pen = true;
      });
      ctx.stroke();
    });

    ctx.fillStyle = "rgba(199,168,120,0.65)";
    for (const t of s.ticks ?? []) ctx.fillRect(Math.round(px(t)), h - PAD.b - 4, 1, 4);
    if (this.marker != null && this.marker >= x0 && this.marker <= x1) {
      const main = s.series[0];
      const mi = Math.round(((this.marker - x0) / (x1 - x0)) * (main.y.length - 1));
      ctx.strokeStyle = INK.gold;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(px(this.marker)) + 0.5, PAD.t);
      ctx.lineTo(Math.round(px(this.marker)) + 0.5, h - PAD.b);
      ctx.stroke();
      if (main.y[mi] != null) {
        ctx.fillStyle = INK.gold;
        ctx.beginPath();
        ctx.arc(px(this.marker), py(main.y[mi]), 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();

    if (s.band?.label) {
      ctx.fillStyle = "rgba(199,168,120,0.8)";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(s.band.label, px(s.band.from) + 4, PAD.t + 3);
    }

    if (s.hline?.label) {
      ctx.fillStyle = INK.text;
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText(s.hline.label, PAD.l + 6, py(s.hline.y) - 3);
    }

    if (this.hoverX !== null && this.hoverX >= PAD.l && this.hoverX <= w - PAD.r) {
      const main = s.series[0];
      const n = main.y.length;
      const i = Math.round(((this.hoverX - PAD.l) / pw) * (n - 1));
      const v = main.y[i];
      const x = x0 + ((x1 - x0) * i) / (n - 1);
      ctx.strokeStyle = "rgba(232,229,223,0.28)";
      ctx.beginPath();
      ctx.moveTo(Math.round(px(x)) + 0.5, PAD.t);
      ctx.lineTo(Math.round(px(x)) + 0.5, h - PAD.b);
      ctx.stroke();
      const text = `${s.hoverX ? s.hoverX(x) : s.fmtX(x)}   ${v === null ? "no data" : s.hoverY ? s.hoverY(v) : s.fmtY(v)}`;
      if (v !== null) {
        ctx.fillStyle = INK.bright;
        ctx.beginPath();
        ctx.arc(px(x), py(v), 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.textAlign = "right";
      ctx.textBaseline = "top";
      const tw = ctx.measureText(text).width;
      ctx.fillStyle = INK.panel;
      ctx.fillRect(w - PAD.r - tw - 10, PAD.t, tw + 10, 16);
      ctx.fillStyle = INK.bright;
      ctx.fillText(text, w - PAD.r - 5, PAD.t + 3);
    }
  }
}

export function rangeOf(arrays, pad = 0.08) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const arr of arrays) for (const v of arr) if (v !== null) (lo = Math.min(lo, v)), (hi = Math.max(hi, v));
  const span = hi - lo || 1;
  return [lo - span * pad, hi + span * pad];
}
