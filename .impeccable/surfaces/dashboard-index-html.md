---
version: 1
slug: "dashboard-index-html"
primary_target: "dashboard/index.html"
related_targets: ["dashboard/app.js","dashboard/scene.js","dashboard/styles.css"]
---

# Dashboard surface

Mode: operate. Visitor: the builder inspecting cached Kepler DR24 TCEs, CNN scores, and model evaluation. Constraints: local only, real cache and real `results/` only, illustrative 3D must say so.

## Direction contract

THESIS: A planetarium dome for Kepler signals. The 3D system fills the room and every selection is a flight to a new star. It refuses the three-column dashboard with a decorative scene in a card.

OWN-WORLD: Near-black dome #08090B, charcoal #101216 and #15171B consoles, warm off-white #E8E5DF, grey #92949A, champagne #C7A878 reserved for the active observation (orienteering raise: the course colour marks only the current leg), icy blue #8AAFC0 for data. Editorial serif headings, grotesk interface, mono for measurements only. Hairlines, square corners, no cards, no glow borders.

STORY: The visitor sees a lit star in a deep field, picks a signal from the navigator, rides the camera to the new system, reads the folded transit and the CNN score with its caveat, pins comparisons, then checks the Model and About views.

FIRST VIEWPORT: Full-bleed WebGL dome. Thin top bar with wordmark and four nav links. Left floating navigator rail (search, label and split filters, compact list). Right floating observation console (identity, score, ephemeris, DR24 fit). Bottom-centre light-curve deck spanning the stage. Primary action: choose a signal.

FORM: Planetarium dome show, fifth on the grounded list. Crouwel raise: console readouts sit on one measurement grid with tabular figures. seed:b2cd66dc7b0d9b00

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
