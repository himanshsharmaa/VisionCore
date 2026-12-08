# VisionCore Design System - Optical Traffic Telemetry Console

UI architecture and visual specification for the VisionCore real-time road safety and optical telemetry console. Designed around a matte asphalt-carbon workstation palette with strict semantic traffic signal colors, tabular monospace telemetry, and zero decorative clutter.

---

## 1. Visual Direction

- **Workstation Archetype:** Autonomous Traffic Safety & Optical Telemetry Console.
- **Core Principle:** Low-chroma matte dark surfaces keep normal roadway monitoring calm so semantic alerts (**Safe**, **Near-Miss**, **Collision**) read unmistakably under incident load.
- **Restraint Rules:** No generic purple/indigo SaaS gradients, no decorative emoji icons, and no uncalibrated layout jitter when numeric telemetry updates per frame.

---

## 2. Color Tokens

| Token | Value | Role |
|---|---|---|
| `--bg-canvas` | `#0A0C0E` | Primary matte asphalt viewport background |
| `--bg-surface` | `#111418` | Sidebar drawer, tab chrome, and header bar |
| `--bg-elevated` | `#161B22` | Telemetry cards, dossier cards, and interactive tiles |
| `--border-subtle` | `rgba(255, 255, 255, 0.08)` | Hairline structural borders (`1px solid`) |
| `--border-active` | `rgba(255, 255, 255, 0.18)` | Hover/focus border highlight |
| `--text-primary` | `#F1F5F9` | Primary headings, KPI readouts, and body copy |
| `--text-secondary` | `#94A3B8` | Labels, units, and secondary descriptions |
| `--text-muted` | `#64748B` | Captions, axis metadata, and helper annotations |
| `--signal-safe` | `#10B981` | Nominal flow and VRU tracking |
| `--signal-warn` | `#F59E0B` | Near-miss risk, TTC convergence warnings |
| `--signal-critical` | `#EF4444` | Confirmed collision alerts and faulty-party badges |
| `--signal-optical` | `#38BDF8` | Optical reticle accent, hardware status, calibration |

---

## 3. Typography & Telemetry Discipline

- **UI Geometric Sans:** `'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif` for headings, controls, and narrative rationale.
- **Telemetry Monospace:** `'JetBrains Mono', 'Cascadia Code', 'Consolas', monospace` for `event_id`, timestamps (`T+00:12.4`), FPS, speeds (`km/h`), TTC (`s`), IoU, and fault scores.
- **Numeric Stability:** `font-variant-numeric: tabular-nums` is enforced on every streaming counter, speed pill, KPI tile, and metric readout so digits never shift column widths mid-stream.

---

## 4. Layout, Motion & Accessibility

- **Top Command Bar:** Compact workstation header combining an inline SVG optical reticle mark, stream/model status pills, and live incident count.
- **Live Monitor Split (~72% / 28%):** Left column docks the full-width Alert Ribbon directly above the bordered video viewfinder; right column houses the vertical 4-card Bento Telemetry Rail and live alert feed.
- **Forensic Incident Cards:** Left `3px` severity stripe (`--signal-warn` or `--signal-critical`), monospace `event_id` and timestamp, Likely Faulty Party badge with rationale, speed pills, and 3-frame `T-0.5s PRE / T=0.0 PEAK / T+0.5s POST` filmstrip.
- **Motion Curve:** Interactive surface transitions use `180ms cubic-bezier(0.22, 1, 0.36, 1)`.
- **Contrast & Reduced Motion:** Primary text exceeds WCAG AA contrast against dark surfaces; semantic colors are always paired with explicit status text labels. `@media (prefers-reduced-motion: reduce)` disables all pulse animations, strobe borders, and transitions.
