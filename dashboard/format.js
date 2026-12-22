export const LABELS = {
  PC: { name: "Planet candidate", color: "#8aafc0" },
  AFP: { name: "Astrophysical false positive", color: "#c98a5e" },
  NTP: { name: "Non-transiting phenomenon", color: "#9a8fb0" },
};

export const PIN_COLORS = ["#d9a35b", "#b9a0d6", "#c97a5a"];

export function fmt(value, digits = 2, unit = "") {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const text = value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return unit ? `${text} ${unit}` : text;
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((child) => child !== null && child !== undefined));
  return node;
}

export function svgIcon(path) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = path;
  return svg;
}

export const ICONS = {
  pin: '<path d="M6 2h4l-.6 4.2L12 8.5v1H4v-1l2.6-2.3z"/><path d="M8 9.5V14"/>',
  prev: '<path d="M10 3 5 8l5 5"/>',
  next: '<path d="m6 3 5 5-5 5"/>',
};

export function rowTitle(row) {
  return `KIC ${row.kepid}`;
}

export function prefersReducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}
