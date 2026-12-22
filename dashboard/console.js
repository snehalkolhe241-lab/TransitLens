import { LABELS, PIN_COLORS, el, fmt, svgIcon, ICONS } from "./format.js";

function readout(rows) {
  return el(
    "dl",
    { class: "readout" },
    rows.flatMap(([term, value, note]) => [
      el("dt", { title: note }, term),
      el("dd", {}, value),
    ])
  );
}

function section(title, ...children) {
  return el("section", { class: "console-sec" }, el("h3", {}, title), ...children);
}

function emptyConsole(state) {
  const counts = Object.keys(LABELS).map((key) => [key, state.rows.filter((r) => r.label === key).length]);
  const stars = new Set(state.rows.map((r) => r.kepid)).size;
  return [
    el("h2", { class: "console-title" }, "No observation selected"),
    el(
      "p",
      { class: "console-note" },
      "Choose a signal in the navigator to fly to its star. Pin up to three to overlay their local views."
    ),
    section(
      "Cached sample",
      readout([
        ["Signals", String(state.rows.length)],
        ["Stars", String(stars)],
        ...counts.map(([key, n]) => [LABELS[key].name, String(n)]),
      ])
    ),
  ];
}

export function renderConsole(root, state, actions, position) {
  const row = state.rows.find((r) => r.id === state.selected);
  if (!row) {
    root.replaceChildren(...emptyConsole(state));
    return;
  }
  const label = LABELS[row.label];
  const pinIndex = state.pinned.indexOf(row.id);
  root.replaceChildren(
    el(
      "div",
      { class: "console-nav" },
      el("span", {}, position ? `${position.index + 1} of ${position.total}` : "Not in current filter"),
      el(
        "span",
        { class: "console-step" },
        el("button", { type: "button", class: "icon-btn", "aria-label": "Previous signal", onclick: () => actions.step(-1) }, svgIcon(ICONS.prev)),
        el("button", { type: "button", class: "icon-btn", "aria-label": "Next signal", onclick: () => actions.step(1) }, svgIcon(ICONS.next))
      )
    ),
    el("h2", { class: "console-title" }, `KIC ${row.kepid}`),
    el("p", { class: "console-sub" }, `TCE ${row.tce_plnt_num} · cross-validation fold ${row.fold}`),
    el(
      "p",
      { class: "console-class", title: "NASA Exoplanet Archive av_training_set: a classification, not a confirmation" },
      el("span", { class: "swatch", style: `background:${label.color}` }),
      `NASA DR24 label: ${label.name} (${row.label})`
    ),

    el(
      "section",
      { class: "console-sec score" },
      el("h3", {}, `TransitLens model score${state.run ? ` · ${state.run.model_version}` : ""}`),
      el("p", { class: "score-value" }, fmt(row.prob, 3)),
      el(
        "div",
        {
          class: "score-scale",
          role: "img",
          "aria-label": `CNN output ${fmt(row.prob, 3)} on a 0 to 1 scale, decision threshold 0.5`,
        },
        el("span", { class: "score-fill", style: `width:${(row.prob * 100).toFixed(1)}%` }),
        el("span", { class: "score-threshold" }),
        el("span", { class: "score-ticks" }, el("span", {}, "0"), el("span", {}, "0.5"), el("span", {}, "1"))
      ),
      el(
        "p",
        { class: "console-note" },
        row.prob >= 0.5 ? "Above the 0.5 threshold: the model reads this as a planet candidate signal. " : "Below the 0.5 threshold: the model does not read this as a planet candidate signal. ",
        `A score of ${fmt(row.prob, 2)} is the model's output for the planet-candidate class, not a ${(row.prob * 100).toFixed(0)}% chance that a planet exists. Neither the label nor the score confirms a planet.`
      )
    ),

    section(
      "Ephemeris · DR24 TCE table",
      readout([
        ["Period", fmt(row.period, 5, "d")],
        ["Duration", fmt(row.duration, 3, "h")],
        ["Epoch", fmt(row.epoch, 4, "BKJD")],
        ["Depth (pipeline)", fmt(row.depth_tce, 0, "ppm")],
        ["Depth (folded)", fmt(row.depth * 1e6, 0, "ppm"), "Median in-transit dip of the flattened light curve used for the views"],
      ])
    ),

    section(
      "Pipeline fit · not used by the CNN",
      readout([
        ["Model SNR", fmt(row.model_snr, 1)],
        ["Impact parameter", fmt(row.impact, 2)],
        ["Stellar T eff", fmt(row.steff, 0, "K")],
        ["Stellar radius", fmt(row.sradius, 2, "R☉")],
        ["Fitted radius", fmt(row.prad, 2, "R⊕"), "Only meaningful if the dip is a planet"],
        ["Equilibrium temp.", fmt(row.eqt, 0, "K")],
      ])
    ),

    section(
      "Model",
      el("p", { class: "console-note" }, `Two-view 1D CNN${state.run ? `, ${state.run.cnn_seeds}-seed ensemble, ${state.run.model_version}, seed ${state.run.seed}` : ""}. This score is out-of-fold: it comes from models trained on the other four folds, so the model never saw this star.`)
    ),

    el(
      "section",
      { class: "console-sec" },
      el(
        "h3",
        {},
        "Compare",
        el(
          "button",
          {
            type: "button",
            class: "link",
            disabled: pinIndex < 0 && state.pinned.length >= 3,
            onclick: () => actions.togglePin(row.id),
          },
          pinIndex >= 0 ? "Unpin this signal" : state.pinned.length >= 3 ? "Three pinned" : "Pin this signal"
        )
      ),
      state.pinned.length
        ? el(
            "ul",
            { class: "pins" },
            state.pinned.map((id, i) => {
              const pinned = state.rows.find((r) => r.id === id);
              return el(
                "li",
                {},
                el("span", { class: "swatch line", style: `background:${PIN_COLORS[i]}` }),
                el("button", { type: "button", class: "link pin-go", onclick: () => actions.select(id) }, `KIC ${pinned.kepid} · ${pinned.tce_plnt_num}`),
                el("span", { class: `tag tag-${pinned.label}` }, pinned.label),
                el("button", { type: "button", class: "link", "aria-label": `Unpin KIC ${pinned.kepid}`, onclick: () => actions.togglePin(id) }, "Unpin")
              );
            })
          )
        : el("p", { class: "console-note" }, "Pinned signals overlay the local view.")
    )
  );
}
