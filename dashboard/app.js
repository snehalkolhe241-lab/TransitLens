import { PIN_COLORS, fmt } from "./format.js";
import { createScene, systemFor } from "./scene.js";
import { Plot, rangeOf } from "./plots.js";
import { filtered, mountFilters, renderCatalog } from "./navigator.js";
import { renderConsole } from "./console.js";
import { renderObservations } from "./observations.js";
import { renderModel } from "./model.js";

const $ = (id) => document.getElementById(id);
const DATA = "#8aafc0";
const GOLD_DIM = "rgba(199,168,120,0.55)";

const state = {
  rows: [],
  metrics: [],
  run: null,
  selected: null,
  pinned: [],
  filters: { label: "all", call: "all", query: "" },
  sort: { key: "prob", dir: -1 },
  views: {},
};

const plots = { raw: new Plot($("plot-raw")), global: new Plot($("plot-global")), local: new Plot($("plot-local")) };
const tip = $("dome-tip");
const scene = createScene($("dome"), { onHover: showTip, onFrame, onMode });
let loadToken = 0;
let modelRendered = false;

const selectedRow = () => state.rows.find((r) => r.id === state.selected) ?? null;

const tp = {
  play: $("tp-play"),
  replay: $("tp-replay"),
  scrub: $("tp-scrub"),
  read: $("tp-read"),
  orbit: $("cam-orbit"),
  reset: $("cam-reset"),
};
let lastEmit = 0;
let lastRead = "";

function setPlayButton(playing) {
  tp.play.querySelector("span").textContent = playing ? "Pause" : "Play";
  tp.play.setAttribute("aria-label", playing ? "Pause transit demo" : "Play transit demo");
  tp.play.querySelector("svg").innerHTML = playing ? '<path d="M5 3v10M11 3v10"/>' : '<path d="M5 3l8 5-8 5z"/>';
}

/** Playback tick from the scene: drive the plot markers and the readout. null means the signal has no transit to play. */
function onFrame(f) {
  const row = selectedRow();
  const noTransit = !f;
  for (const el of [tp.play, tp.replay, tp.scrub]) el.disabled = noTransit;
  if (noTransit) {
    plots.local.setMarker(null);
    plots.global.setMarker(null);
    tp.read.textContent = row ? "Labelled non-transiting phenomenon: no body is drawn, so there is no transit to play." : "";
    lastRead = tp.read.textContent;
    return;
  }
  setPlayButton(f.playing);
  tp.scrub.value = Math.round(f.s * 1000);
  const now = performance.now();
  if (now - lastEmit < 33 && f.playing) return;
  lastEmit = now;
  plots.local.setMarker(f.xDur);
  plots.global.setMarker(f.xDays);
  const sys = row && systemFor(row);
  const dip = row ? `${fmt(row.depth_tce, 0)} ppm` : "";
  const text = `${f.frac > 0.99 ? "In transit" : f.frac > 0 ? "Ingress / egress" : "Out of transit"} · demo flux ${(f.flux * 100).toFixed(1)} % · real dip ${dip} · illustrative, dip exaggerated${
    sys.kind === "occulter" ? " · labelled false positive" : ""
  }`;
  if (text !== lastRead) tp.read.textContent = lastRead = text;
}

function onMode(mode) {
  tp.orbit.setAttribute("aria-pressed", String(mode === "orbit"));
}

tp.play.addEventListener("click", () => scene.setPlaying(tp.play.querySelector("span").textContent === "Play"));
tp.replay.addEventListener("click", () => scene.replay());
tp.scrub.addEventListener("input", () => scene.scrub(Number(tp.scrub.value) / 1000));
tp.orbit.addEventListener("click", () => scene.setView(tp.orbit.getAttribute("aria-pressed") === "true" ? "observer" : "orbit"));
tp.reset.addEventListener("click", () => scene.setView("observer"));

function showTip(hit) {
  if (!hit) {
    tip.hidden = true;
    return;
  }
  const row = selectedRow();
  let text;
  if (!row) text = "Illustrative star · no observation selected";
  else if (hit.object === "star") text = `KIC ${row.kepid} · T eff ${fmt(row.steff, 0, "K")} · R★ ${fmt(row.sradius, 2, "R☉")} (DR24 fit)`;
  else {
    const ratio = Math.sqrt((row.depth_tce ?? row.depth * 1e6) / 1e6);
    const big = systemFor(row).enlarge;
    text = `TCE ${row.tce_plnt_num} · R/R★ ${fmt(ratio, 3)} from depth${big > 1.05 ? `, drawn ×${big.toFixed(1)}` : ""} · P ${fmt(row.period, 2, "d")}`;
  }
  tip.textContent = text;
  tip.style.transform = `translate(${hit.x + 14}px, ${hit.y + 14}px)`;
  tip.hidden = false;
}

function domeCaption(row) {
  if (scene.failed) return "3D view unavailable in this browser. Plots and readouts still work.";
  if (!row) return "Illustrative star. Select a signal to fly to its system.";
  const sys = systemFor(row);
  const base = `Illustrative system, not to scale. Star colour from DR24 T eff ${fmt(row.steff, 0, "K")}.`;
  if (sys.kind === "none") return `${base} No body drawn: labelled non-transiting phenomenon.`;
  const size = sys.enlarge > 1.05 ? ` Body drawn ×${sys.enlarge.toFixed(1)} larger than its transit depth implies, so it stays visible.` : " Body size from transit depth.";
  const kind = sys.kind === "occulter" ? " Neutral body: labelled false positive." : "";
  const impact = sys.impactKnown ? ` Impact parameter ${fmt(row.impact, 2)} from the DR24 fit.` : " Impact parameter illustrative.";
  return `${base}${size}${kind}${impact} Orbit distance, tint and surface are not measured.`;
}

async function loadView(row) {
  if (state.views[row.id]) return state.views[row.id];
  const res = await fetch(`catalog/tces/${row.id}.json`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (state.views[row.id] = await res.json());
}

function percentile(values, q) {
  const sorted = values.filter((v) => v !== null).sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) * q)];
}

async function renderPlots() {
  const row = selectedRow();
  const token = ++loadToken;
  if (!row) {
    Object.values(plots).forEach((p) => p.setMessage("Select a signal to plot its light curve"));
    $("local-note").textContent = "±4 transit durations";
    return;
  }
  const slow = setTimeout(() => token === loadToken && Object.values(plots).forEach((p) => p.setMessage("Loading Kepler signal")), 150);
  let view;
  let pins;
  try {
    view = await loadView(row);
    pins = await Promise.all(
      state.pinned.filter((id) => id !== row.id).map((id) => loadView(state.rows.find((r) => r.id === id)).then((v) => ({ id, v })))
    );
  } catch {
    clearTimeout(slow);
    if (token === loadToken) Object.values(plots).forEach((p) => p.setMessage("Could not load this signal. Its data file is missing or unreachable."));
    return;
  }
  clearTimeout(slow);
  if (token !== loadToken) return;

  const depthLabel = `depth ${fmt(row.depth_tce, 0)} ppm (DR24)`;
  if (view.raw) {
    const { t0, t1, med, min } = view.raw;
    const lo = Math.min(percentile(min, 0.003), percentile(med, 0));
    const hi = percentile(med, 1);
    const pad = (hi - lo) * 0.08;
    const ticks = [];
    for (let t = row.epoch - Math.ceil((row.epoch - t0) / row.period) * row.period; t <= t1 && ticks.length <= 240; t += row.period) ticks.push(t);
    const showTicks = ticks.length <= 240;
    plots.raw.setSpec({
      xRange: [t0, t1],
      yRange: [lo - pad, hi + pad],
      fmtX: (t) => t.toFixed(0),
      hoverX: (t) => `BKJD ${t.toFixed(2)}`,
      fmtY: (v) => `${Math.round((v - 1) * 1e6)}`,
      hoverY: (v) => `${Math.round((v - 1) * 1e6)} ppm`,
      series: [
        { y: med, color: DATA, width: 1 },
        { y: min, color: "rgba(138,175,192,0.2)", dots: true },
      ],
      ticks: showTicks ? ticks : [],
    });
    $("raw-note").textContent = `BKJD · ppm · ${med.length} bins${showTicks ? " · gold ticks mark predicted transits" : ""}`;
  } else {
    plots.raw.setMessage("Raw light curve is not cached for this star");
  }

  const half = row.period / 2;
  plots.global.setSpec({
    xRange: [-half, half],
    yRange: rangeOf([view.glob]),
    fmtX: (t) => `${+t.toFixed(2)}`,
    hoverX: (t) => `phase ${t.toFixed(3)} d`,
    fmtY: (v) => v.toFixed(1),
    hoverY: (v) => `${v.toFixed(3)} rel.`,
    series: [{ y: view.glob, color: DATA, width: 1 }],
    vlines: [{ x: 0, color: GOLD_DIM }],
    band: { from: -row.duration / 48, to: row.duration / 48 },
    hline: { y: -1, color: "rgba(146,148,154,0.35)", label: depthLabel },
  });

  const overlays = pins.map(({ id, v }) => ({ y: v.loc, color: PIN_COLORS[state.pinned.indexOf(id)], width: 1 }));
  plots.local.setSpec({
    xRange: [-4, 4],
    yRange: rangeOf([view.loc, ...overlays.map((o) => o.y)]),
    fmtX: (t) => `${t}`,
    hoverX: (x) => `${x.toFixed(2)} dur · ${(x * row.duration).toFixed(2)} h`,
    fmtY: (v) => v.toFixed(1),
    hoverY: (v) => `${v.toFixed(3)} rel.`,
    series: [{ y: view.loc, color: DATA, width: 1.6 }, ...overlays],
    vlines: [{ x: 0, color: GOLD_DIM }],
    band: { from: -0.5, to: 0.5, label: "first to last contact" },
    hline: { y: -1, color: "rgba(146,148,154,0.35)", label: depthLabel },
  });
  $("local-note").textContent = `x in transit durations${overlays.length ? ` · ${overlays.length} pinned overlaid` : ""}`;
}

function position() {
  const rows = filtered(state);
  const index = rows.findIndex((r) => r.id === state.selected);
  return index < 0 ? null : { index, total: rows.length };
}

let railFilters;
let obsFilters;

function render() {
  railFilters?.sync();
  obsFilters?.sync();
  renderCatalog($("catalog"), $("count"), state, actions);
  renderConsole($("console"), state, actions, position());
  renderObservations($("obs-head"), $("obs-body"), state, actions);
}

function select(id) {
  if (state.selected === id) return;
  state.selected = id;
  const row = selectedRow();
  document.body.classList.toggle("has-selection", Boolean(row));
  if (!scene.failed) scene.setSystem(row);
  $("dome-caption").textContent = domeCaption(row);
  updateFocus();
  const consoleEl = $("console");
  consoleEl.classList.remove("is-entering");
  void consoleEl.offsetWidth;
  consoleEl.classList.add("is-entering");
  render();
  renderPlots();
}

const actions = {
  select,
  toggleSelect: (id) => select(state.selected === id ? null : id),
  open(id) {
    select(id);
    location.hash = "#explore";
  },
  togglePin(id) {
    if (state.pinned.includes(id)) state.pinned = state.pinned.filter((p) => p !== id);
    else if (state.pinned.length < 3) state.pinned = [...state.pinned, id];
    render();
    renderPlots();
  },
  step(dir) {
    const rows = filtered(state);
    if (!rows.length) return;
    const index = rows.findIndex((r) => r.id === state.selected);
    const next = index < 0 ? (dir > 0 ? 0 : rows.length - 1) : Math.min(Math.max(index + dir, 0), rows.length - 1);
    select(rows[next].id);
  },
  setFilter(key, value) {
    state.filters[key] = value;
    render();
  },
  resetFilters() {
    state.filters = { label: "all", call: "all", query: "" };
    render();
  },
  sortBy(key) {
    state.sort = { key, dir: state.sort.key === key ? -state.sort.dir : key === "prob" ? -1 : 1 };
    render();
  },
};

const stacked = window.matchMedia("(max-width: 1040px)");

function updateFocus() {
  if (document.body.dataset.view !== "explore") return;
  const canvas = $("dome").getBoundingClientRect();
  const bar = $("transport");
  const top = bar.offsetParent ? bar.getBoundingClientRect().bottom + 8 : document.querySelector(".top").getBoundingClientRect().bottom;
  const bottom = $("deck").getBoundingClientRect().top - $("dome-caption").offsetHeight - 8;
  const left = stacked.matches ? 0 : document.querySelector(".rail").getBoundingClientRect().right;
  const right = stacked.matches ? canvas.width : $("console").getBoundingClientRect().left;
  scene.setFocus({ x: left - canvas.left, y: top - canvas.top, width: right - left, height: Math.max(bottom - top, 120) });
}
window.addEventListener("resize", updateFocus);

function route() {
  const view = (location.hash.slice(1) || "explore").toLowerCase();
  const known = ["explore", "observations", "model", "about"].includes(view) ? view : "explore";
  document.body.dataset.view = known;
  document.querySelectorAll(".view").forEach((section) => (section.hidden = section.id !== `view-${known}`));
  document.querySelectorAll("[data-nav]").forEach((a) => (a.dataset.nav === known ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  if (!scene.failed) scene.setActive(known === "explore");
  updateFocus();
  tip.hidden = true;
  if (known === "model" && !modelRendered && state.rows.length) {
    renderModel($("model-page"), state.rows, state.metrics);
    modelRendered = true;
  }
}

$("clear-btn").addEventListener("click", () => {
  state.pinned = [];
  select(null);
  render();
});

document.addEventListener("keydown", (event) => {
  if (document.body.dataset.view !== "explore" || event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.target.closest?.("input, select, textarea")) return;
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    actions.step(event.key === "ArrowDown" ? 1 : -1);
    document.querySelector(".entry.is-selected .entry-main")?.focus({ preventScroll: true });
  } else if (event.key === "Escape" && state.selected) {
    select(null);
  }
});

window.addEventListener("hashchange", route);

try {
  const [rowsRes, metricsRes, runRes] = await Promise.all([fetch("catalog/tces.json"), fetch("catalog/metrics.json"), fetch("catalog/run_info.json")]);
  if (!rowsRes.ok) throw new Error(`HTTP ${rowsRes.status}`);
  state.rows = await rowsRes.json();
  state.metrics = metricsRes.ok ? await metricsRes.json() : [];
  state.run = runRes.ok ? await runRes.json() : null;
  const stars = new Set(state.rows.map((r) => r.kepid)).size;
  $("status").textContent = `${state.rows.length} signals · ${stars} stars cached`;
  railFilters = mountFilters($("rail-filters"), "rail", state, actions);
  obsFilters = mountFilters($("obs-filters"), "obs", state, actions);
  $("dome-caption").textContent = domeCaption(null);
  render();
  renderPlots();
  route();
  $("dome-boot").classList.add("is-done");
} catch {
  $("dome-boot").textContent = "Could not load the TransitLens catalogue (dashboard/catalog). Run python src/export_static.py, serve the dashboard folder, and reload.";
  route();
}
