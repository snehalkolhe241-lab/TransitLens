---
name: TransitLens Observatory
description: Night-observatory console for inspecting cached Kepler TCEs.
colors:
  void: "#07080a"
  panel: "#101218"
  line: "#2a2d36"
  star: "#e8e2d4"
  mute: "#9a9386"
  brass: "#c4a574"
  cyan: "#7eb8c9"
  rust: "#c47a6a"
  ok: "#b7c49a"
typography:
  display:
    fontFamily: "Schibsted Grotesk, sans-serif"
    fontSize: "28px"
    fontWeight: 500
    letterSpacing: "-0.03em"
  body:
    fontFamily: "Schibsted Grotesk, sans-serif"
    fontSize: "16px"
    fontWeight: 400
  data:
    fontFamily: "Azeret Mono, monospace"
    fontSize: "12px"
    fontWeight: 400
rounded:
  none: "0px"
spacing:
  sm: "8px"
  md: "14px"
  lg: "22px"
components:
  button:
    backgroundColor: "#0c0e13"
    textColor: "{colors.star}"
    rounded: "{rounded.none}"
    padding: "8px 10px"
---

# Design System

## Overview

TransitLens is a local observatory console. The page is a three-column instrument: catalog, 3D transit, inspector.

## Colors

Void black ground, warm starlight text, brass for scores and labels, cyan for the selected dip, rust for false positives and noise.

## Typography

Schibsted Grotesk for interface copy. Azeret Mono for KIC IDs, probabilities, and the sample mark.

## Layout

Desktop: 280px catalog, flexible 3D stage, 380px inspector. Below 1100px the columns stack.

## Elevation & Depth

No cards. Separation is hairline rules and a slightly lifted panel fill.

## Shapes

Square corners. Instrument, not app-store chrome.

## Components

Catalog rows are full-width buttons. Pin is a sibling control. Selected rows use a cyan border; pinned rows use a brass border.

## Do's and Don'ts

- Do keep the 2D folded plots as the source of truth.
- Do use real KIC numbers and CNN scores.
- Don't add purple gradients, glass cards, or generic metric tiles.
