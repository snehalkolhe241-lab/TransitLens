import { LABELS, el, fmt, svgIcon } from "./format.js";
import { filtered } from "./navigator.js";

const COLUMNS = [
  { key: "kepid", label: "Kepler ID", text: (r) => `KIC ${r.kepid}` },
  { key: "tce_plnt_num", label: "TCE", text: (r) => String(r.tce_plnt_num) },
  { key: "label", label: "Label", text: (r) => r.label, cls: (r) => `tag tag-${r.label}`, title: (r) => LABELS[r.label].name },
  { key: "fold", label: "Fold", text: (r) => String(r.fold), num: true },
  { key: "period", label: "Period (d)", text: (r) => fmt(r.period, 3), num: true },
  { key: "duration", label: "Duration (h)", text: (r) => fmt(r.duration, 2), num: true },
  { key: "depth_tce", label: "Depth (ppm)", text: (r) => fmt(r.depth_tce, 0), num: true },
  { key: "model_snr", label: "SNR", text: (r) => fmt(r.model_snr, 1), num: true },
  { key: "prob", label: "CNN score", text: (r) => fmt(r.prob, 3), num: true },
];

export function renderObservations(head, body, state, actions) {
  const { key, dir } = state.sort;
  const rows = [...filtered(state)].sort((a, b) => {
    const av = a[key] ?? -Infinity;
    const bv = b[key] ?? -Infinity;
    return (av < bv ? -1 : av > bv ? 1 : 0) * dir;
  });

  head.replaceChildren(
    el(
      "tr",
      {},
      COLUMNS.map((col) =>
        el(
          "th",
          { scope: "col", class: col.num ? "num" : null, "aria-sort": col.key === key ? (dir > 0 ? "ascending" : "descending") : null },
          el(
            "button",
            { type: "button", class: "sort", onclick: () => actions.sortBy(col.key) },
            col.label,
            col.key === key ? svgIcon(dir > 0 ? '<path d="m4 10 4-4 4 4"/>' : '<path d="m4 6 4 4 4-4"/>') : null
          )
        )
      )
    )
  );

  if (!rows.length) {
    body.replaceChildren(
      el(
        "tr",
        {},
        el(
          "td",
          { colspan: COLUMNS.length, class: "table-empty" },
          "No matching observations. ",
          el("button", { type: "button", class: "link", onclick: actions.resetFilters }, "Reset filters")
        )
      )
    );
    return;
  }

  body.replaceChildren(
    ...rows.map((row) =>
      el(
        "tr",
        { class: state.selected === row.id ? "is-selected" : null },
        COLUMNS.map((col, i) =>
          el(
            "td",
            { class: col.num ? "num" : null },
            i === 0
              ? el("button", { type: "button", class: "row-open", onclick: () => actions.open(row.id) }, col.text(row))
              : col.cls
                ? el("span", { class: col.cls(row), title: col.title?.(row) }, col.text(row))
                : col.text(row)
          )
        )
      )
    )
  );
}
