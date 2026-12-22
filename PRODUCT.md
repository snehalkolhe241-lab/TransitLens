# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: Python stdlib HTTP server plus a static HTML/CSS/JS dashboard with Three.js. Chosen because the science pipeline is already Python and the dashboard only needs to read the local cache.

## Users

The builder of TransitLens, sitting at a laptop, inspecting cached Kepler TCEs: which dips look like planets, what the CNN scored, and how a planet candidate differs from a false positive.

## Product Purpose

Make the trained exoplanet finder inspectable. Success is selecting a TCE, seeing its folded views and score, comparing a few pinned dips, and understanding the result without reading the training scripts.

## Positioning

The dashboard shows the same two folded views the CNN was trained on, not a generic chart of raw flux.

## Capabilities

- List the 59 cached TCEs with label, split, and CNN probability
- Filter by PC / AFP / NTP and train / val / test
- Select, deselect, and pin up to 3 TCEs
- Plot global and local views
- Show a 3D star-and-transit scene tied to the current selection

## Constraints

- Local only, no accounts
- Serves cached light curves and the out-of-fold scores in `results/oof_predictions.csv`
- Metrics carry confidence intervals; the UI must not present a cross-validated AUC as a settled scientific result

## Brand commitments

User asked for a cinematic 3D look, like a film observatory, and for the UI not to look AI-generated.

## Open decisions

- Hosting is undecided; local run is enough for now
