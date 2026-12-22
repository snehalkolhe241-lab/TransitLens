import { LABELS, el, fmt, svgIcon, ICONS } from "./format.js";

const LABEL_OPTIONS = [["all", "All"], ["PC", "PC"], ["AFP", "AFP"], ["NTP", "NTP"]];
const CALL_OPTIONS = [["all", "All"], ["unsure", "Unsure"], ["wrong", "Wrong"]];

/** The model calls a planet at 0.5; "wrong" means that call disagrees with the DR24 label. */
export const disagrees = (row) => row.prob >= 0.5 !== (row.planet === 1);
const CALLS = {
  all: () => true,
  unsure: (row) => row.prob >= 0.3 && row.prob <= 0.7,
  wrong: disagrees,
};

export function filtered(state) {
  const { label, call, query } = state.filters;
  const q = query.trim().replace(/^kic\s*/i, "");
  return state.rows.filter(
    (row) => (label === "all" || row.label === label) && CALLS[call](row) && (!q || String(row.kepid).includes(q))
  );
}

function segment(name, legend, options, current, onChange) {
  return el(
    "fieldset",
    { class: "seg" },
    el("legend", {}, legend),
    options.map(([value, text]) =>
      el(
        "label",
        { title: LABELS[value]?.name },
        el("input", { type: "radio", name, value, checked: value === current, onchange: () => onChange(value) }),
        el("span", {}, text)
      )
    )
  );
}

/** Search plus classification and split filters, bound to shared state. Mounted in the rail and on the Observations page. */
export function mountFilters(container, suffix, state, actions) {
  const input = el("input", {
    type: "search",
    inputmode: "numeric",
    placeholder: "Search Kepler ID",
    autocomplete: "off",
    value: state.filters.query,
    oninput: (event) => actions.setFilter("query", event.target.value),
  });
  container.replaceChildren(
    el(
      "label",
      { class: "search" },
      el("span", { class: "sr-only" }, "Search by Kepler ID"),
      svgIcon('<circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5 14 14"/>'),
      input
    ),
    segment(`label-${suffix}`, "Classification", LABEL_OPTIONS, state.filters.label, (v) => actions.setFilter("label", v)),
    segment(`call-${suffix}`, "Model call", CALL_OPTIONS, state.filters.call, (v) => actions.setFilter("call", v))
  );
  return {
    sync() {
      if (document.activeElement !== input) input.value = state.filters.query;
      container.querySelectorAll("input[type=radio]").forEach((radio) => {
        const key = radio.name.split("-")[0];
        radio.checked = state.filters[key] === radio.value;
      });
    },
  };
}

export function renderCatalog(list, countEl, state, actions) {
  const rows = filtered(state);
  countEl.textContent = `${rows.length} of ${state.rows.length} signals`;
  if (!rows.length) {
    list.replaceChildren(
      el(
        "li",
        { class: "catalog-empty" },
        el("p", {}, "No matching observations"),
        el("button", { type: "button", class: "link", onclick: actions.resetFilters }, "Reset filters")
      )
    );
    return;
  }
  const focused = list.contains(document.activeElement) ? document.activeElement : null;
  const refocus = focused && `[data-${focused.dataset.id ? "id" : "pin"}="${focused.dataset.id ?? focused.dataset.pin}"]`;
  list.replaceChildren(
    ...rows.map((row) => {
      const selected = state.selected === row.id;
      const pinIndex = state.pinned.indexOf(row.id);
      const item = el(
        "li",
        { class: `entry${selected ? " is-selected" : ""}${pinIndex >= 0 ? " is-pinned" : ""}` },
        el(
          "button",
          {
            type: "button",
            class: "entry-main",
            "aria-pressed": String(selected),
            "data-id": row.id,
            onclick: () => actions.toggleSelect(row.id),
          },
          el("span", { class: "entry-id" }, `KIC ${row.kepid}`, el("span", { class: "entry-tce" }, ` · ${row.tce_plnt_num}`)),
          el("span", { class: "entry-prob" }, fmt(row.prob, 3)),
          el(
            "span",
            { class: "entry-meta" },
            el("span", { class: `tag tag-${row.label}` }, row.label),
            el("span", {}, `${fmt(row.period, 2)} d`),
            disagrees(row) ? el("span", { class: "flag", title: "The model's call disagrees with the DR24 label" }, "disagrees") : null
          )
        ),
        el(
          "button",
          {
            type: "button",
            class: "entry-pin",
            "data-pin": row.id,
            "aria-pressed": String(pinIndex >= 0),
            "aria-label": `${pinIndex >= 0 ? "Unpin" : "Pin"} KIC ${row.kepid} TCE ${row.tce_plnt_num}`,
            title: pinIndex >= 0 ? "Unpin" : state.pinned.length >= 3 ? "Three signals already pinned" : "Pin to compare",
            disabled: pinIndex < 0 && state.pinned.length >= 3,
            onclick: () => actions.togglePin(row.id),
          },
          svgIcon(ICONS.pin)
        )
      );
      return item;
    })
  );
  if (refocus) list.querySelector(refocus)?.focus({ preventScroll: true });
  list.querySelector(".is-selected")?.scrollIntoView({ block: "nearest" });
}
