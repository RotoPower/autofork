---
name: AutoFork
colors:
  primary: "#0F172A"
  secondary: "#64748B"
  tertiary: "#2563EB"
  neutral: "#F4F5F7"
  surface: "#FFFFFF"
  ink: "#0B1220"
  border: "#E5E7EB"
  cyan: "#14B8A6"
  success: "#16A34A"
typography:
  h1:
    fontFamily: Geist
    fontSize: 2.5rem
  h2:
    fontFamily: Geist
    fontSize: 1.75rem
  body-md:
    fontFamily: Geist
    fontSize: 1rem
  body-sm:
    fontFamily: Geist
    fontSize: 0.875rem
  metric:
    fontFamily: Geist
    fontSize: 2.25rem
  label-caps:
    fontFamily: Geist Mono
    fontSize: 0.75rem
rounded:
  sm: 6px
  md: 10px
  lg: 14px
  full: 9999px
spacing:
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 32px
---

## Overview

Control-Room Precision meets Blueprint Minimalism. AutoFork — RotoPower's
automatic front-fork benchmark — is the control application for an automated
front-fork durability bench: it drives a robot that sweeps test angle and load,
reads ten strain-gauge channels live, and recommends the setup whose strain sits
closest to target — collapsing a manual, multi-day iteration into a supervised
loop. The interface reads like the instrumentation it fronts: engineered,
legible, and quietly confident. Nothing decorative earns its place unless it
clarifies a reading or an action.

The system runs two coordinated surfaces. **Authentication** lives on a deep
navy canvas etched with a faint technical grid and soft radial glows — a
blueprint under studio light. **The workspace** flips to a bright, structured
light theme: white panels on cool fog, hairline borders, and generous whitespace
that gives calibration, live monitoring, iteration control, and recommendation
readouts room to breathe. Both are held together by a single, disciplined
accent — Signal Blue — the only color permitted to mean "act."

The color, type, and shape tokens below are AutoFork's own system, not lifted
from any mockup; product screens should be built from these, using the vendor
UI concepts only as functional reference.

## Colors

The palette is a high-contrast neutral spine with one interaction color and two
status accents. Chrome stays quiet so data and state can speak.

- **Primary — Deep Slate (#0F172A):** Near-black navy for headlines, core text,
  and the foundation of dark surfaces. Carries authority without going pure black.
- **Secondary — Instrument Gray (#64748B):** Slate for captions, metadata, muted
  labels, and iconography. The connective tissue of the UI.
- **Tertiary — Signal Blue (#2563EB):** The sole driver of interaction — primary
  buttons, links, active navigation, focus rings, avatars. If it's blue, it's
  actionable. Used sparingly and never for decoration.
- **Neutral — Cool Fog (#F4F5F7):** The light workspace canvas. A cool, faintly
  cool-gray ground that makes white panels read as elevated.
- **Surface — White (#FFFFFF):** Cards, sidebar, inputs, and panels in the light
  theme. Separated from canvas by border, not shadow.
- **Ink — Blueprint Navy (#0B1220):** The deep auth/marketing backdrop. Hosts the
  technical grid texture and radial blue glows.
- **Border — Hairline (#E5E7EB):** One-pixel dividers and card outlines. Structure
  through line weight, not weight of shadow.
- **Cyan — Live Teal (#14B8A6):** Secondary accent for energy, throughput, and
  "live" status. A supporting voice to Signal Blue — never a second CTA color.
- **Success — Access Green (#16A34A):** Positive state and access badges
  (e.g. "Full Access"), rendered as green text on a pale green fill.

## Typography

One geometric-humanist sans does the heavy lifting; a monospace handles technical
labels. Both are from the Geist family (Next.js native); **Inter** and
**JetBrains Mono** are near-identical, freely available fallbacks.

- **Geist** — the primary UI and display face. Bold (700) for headings and metric
  numbers, tight leading (~1.15) at large sizes; Regular (400) for body at ~1.55
  leading. Ranges from a 2.5rem auth hero down to 0.875rem dense table text.
- **Geist Mono** — reserved for eyebrow labels and section headers set in
  UPPERCASE with wide tracking (0.08em): "CMMS PLATFORM", "OVERVIEW", "AREAS".
  The monospace signals a technical, instrument-panel register and separates
  navigation scaffolding from content.

Hierarchy is carried by weight and case far more than by scale — a small tracked
mono cap and a bold slate heading do most of the structural work.

## Shape & Space

Corners are soft but restrained — engineered, not playful.

- **Radii:** 6px on inputs and small tiles, 10px on buttons and fields, 14px on
  cards and panels, fully-round (9999px) on pills, badges, and avatars.
- **Spacing:** a 4px base scale (4 / 8 / 16 / 24 / 32) governs padding and gaps.
  Cards breathe on ~24px internal padding; forms stack on ~16px rhythm.
- **Elevation:** the light theme leans on hairline borders and near-invisible
  shadows for separation; the dark theme substitutes soft blue radial glows and
  translucent fills. Depth is implied, never heavy.

## Signature Motifs

- **The blueprint grid** — a faint square technical grid with occasional corner
  ticks behind the auth hero, evoking schematics and asset drawings.
- **Radial glows** — blurred Signal-Blue circles bleeding off-canvas edges to give
  the dark surface atmosphere without noise.
- **Tinted icon tiles** — rounded squares with a low-opacity accent fill (blue,
  teal) holding line icons; the primary way iconography is presented.
- **Metric-first cards** — an icon tile, a quiet label, a large bold number, a
  hairline rule, and a Signal-Blue "See all →" link. The atomic unit of the
  dashboard.
