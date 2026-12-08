# VisionCore Design System — Traffic Safety Telemetry Command Center

> Aesthetic & engineering specification for **VisionCore Portable Viva Edition**. Modeled after autonomous safety consoles and traffic operations telemetry monitors: high contrast, calm dark obsidian surfaces, strict semantic signal colors, tabular monospace telemetry, and zero decorative clutter.

---

## 1. Aesthetic Direction

- **Domain Archetype:** Traffic Operations & Autonomous Safety Telemetry Console.
- **Visual Principle:** Calm by default, unmistakable under incident load. Ambient controls stay low-chroma slate/obsidian so **Emerald (Safe)**, **Amber (Near-Miss)**, and **Crimson (Accident)** carry unambiguous operational meaning.
- **Anti-Patterns Avoided:** No purple/indigo SaaS gradients, no neon cyan card walls, no floating decorative confetti or gratuitous animations.

---

## 2. Color Tokens

| Token | Hex / Value | Role |
|---|---|---|
| `--vc-canvas` | `#090B10` | Primary deep obsidian viewport background |
| `--vc-surface` | `#11151E` | Elevated sidebar, tabs, and container chrome |
| `--vc-card` | `#161B26` | Interactive Bento KPI tiles and incident cards |
| `--vc-border` | `rgba(255, 255, 255, 0.08)` | Hairline structural separation (`1px solid`) |
| `--vc-border-active` | `rgba(255, 255, 255, 0.18)` | Hover/focus interactive border highlight |
| `--vc-ink` | `#F8FAFC` | Primary headings, labels, and KPI figures |
| `--vc-muted` | `#94A3B8` | Secondary captions, units, and timestamps |
| `--vc-safe` | `#10B981` | Safe Emerald — normal VRU/roadway clear state |
| `--vc-amber` | `#F59E0B` | Near-Miss Amber — elevated TTC / converging risk |
| `--vc-crimson` | `#EF4444` | Accident Crimson — collision alert & faulty party |
| `--vc-cyan` | `#06B6D4` | Telemetry Cyan — normal vehicle overlays & metadata |

---

## 3. Typography & Telemetry Precision

- **UI Sans-Serif:** `'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif` for titles, buttons, summaries, and forensic explanations.
- **Telemetry Monospace:** `'JetBrains Mono', 'Cascadia Code', 'Consolas', monospace` for IDs (`event_id`), timestamps, FPS, speeds (`km/h`), TTC (`s`), IoU, and fault scores.
- **Numeric Stability:** Every live number enforces `font-variant-numeric: tabular-nums` so streaming FPS, speed, and risk readouts never cause horizontal layout jitter.

---

## 4. Layout & Motion Discipline

- **Bento Telemetry Grid:** Modular fixed-height KPI tiles (`Stream FPS`, `Max Scene Speed`, `Clip Near-Misses`, `Clip Accidents`, `Active VRUs / Veh`) paired with a 2.2:1 video-to-telemetry workspace split.
- **Micro-Dot Status Pills:** Compact capsule badges (`border-radius: 999px`) pairing a 7px status dot with uppercase tracking (`0.05em`).
- **Motion Curve:** Interactive card and border transitions use `180ms cubic-bezier(0.22, 1, 0.36, 1)`.
- **Reduced Motion:** Global `@media (prefers-reduced-motion: reduce)` disables pulsing shadows, recording dot blinks, and transition motion.

---

## 5. Domain Visual Identity

- **Telemetry Header Mark:** Custom inline SVG Traffic Radar / Concentric Sweep mark in `--vc-cyan` and `--vc-safe`, paired with a subtle live-monitoring pulse dot when video analysis is active.
- **Live Alert Banner:** Full-width banner directly above the video player switching deterministically between calm Safe strip, Amber Near-Miss warning, and Crimson Collision Alert showing `[FAULTY PARTY] -> [VICTIM]`.
- **Forensic Incident Cards:** Expandable timeline cards displaying Faulty Party pill + confidence + 1-sentence reason, `Est. Speed (km/h)` comparison strip, physics metrics, and 3-frame Pre / Peak / Post evidence strip.
