"""
Optical Traffic Telemetry Design System & UI Components for VisionCore.

Provides the matte asphalt-carbon CSS tokens, inline SVG optical reticle
command header, docked live alert ribbon, 4-card telemetry rail, forensic
incident dossier cards, and Web Audio alert tone synthesis.
"""

from __future__ import annotations

import base64
import html as html_lib
import inspect
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

if TYPE_CHECKING:
    from visioncore.viva.store_and_rag import VivaIncident

DEFAULT_ALERT_AUDIO_PATH = Path(__file__).resolve().parents[2] / "assets" / "alert_sound.mpeg"

OPTICAL_CSS = """
<style>
  :root {
    --bg-canvas: #0A0C0E;
    --bg-surface: #111418;
    --bg-elevated: #161B22;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-active: rgba(255, 255, 255, 0.18);
    --text-primary: #F1F5F9;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
    --signal-safe: #10B981;
    --signal-warn: #F59E0B;
    --signal-critical: #EF4444;
    --signal-optical: #38BDF8;
    --font-ui: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    --font-mono: 'JetBrains Mono', 'Cascadia Code', 'Consolas', monospace;
    --ease-optical: cubic-bezier(0.22, 1, 0.36, 1);
  }

  .stApp {
    background-color: var(--bg-canvas);
    color: var(--text-primary);
    font-family: var(--font-ui);
  }

  [data-testid="stDecoration"] {
    display: none;
  }

  #MainMenu, footer {
    visibility: hidden;
    height: 0;
  }

  header[data-testid="stHeader"] {
    background: transparent;
  }

  .block-container {
    padding-top: 1.15rem;
    padding-bottom: 2rem;
    max-width: 1480px;
  }

  section[data-testid="stSidebar"] {
    background-color: var(--bg-surface);
    border-right: 1px solid var(--border-subtle);
  }

  .vc-num, code, [data-testid="stMetricValue"] {
    font-family: var(--font-mono) !important;
    font-variant-numeric: tabular-nums !important;
  }

  /* Focus ring preservation for keyboard navigation */
  .stButton > button:focus-visible,
  .stDownloadButton > button:focus-visible,
  [data-baseweb="tab"]:focus-visible,
  input:focus-visible,
  select:focus-visible {
    outline: 2px solid var(--signal-optical) !important;
    outline-offset: 2px !important;
  }

  /* Native widget harmonizing */
  [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 4px;
    margin-bottom: 12px;
  }

  [data-baseweb="tab"] {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 7px 14px;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    transition: border-color 180ms var(--ease-optical), color 180ms var(--ease-optical), background-color 180ms var(--ease-optical);
  }

  [data-baseweb="tab"]:hover {
    border-color: var(--border-active);
    color: var(--text-primary);
  }

  [data-baseweb="tab"][aria-selected="true"] {
    background: var(--bg-elevated);
    border-color: rgba(56, 189, 248, 0.45);
    color: var(--text-primary);
  }

  [data-baseweb="select"] > div,
  [data-baseweb="input"] > div {
    background-color: var(--bg-surface);
    border-color: var(--border-subtle);
    border-radius: 6px;
    transition: border-color 180ms var(--ease-optical);
  }

  [data-baseweb="select"] > div:hover,
  [data-baseweb="input"] > div:hover {
    border-color: var(--border-active);
  }

  [data-testid="stFileUploaderDropzone"] {
    background-color: var(--bg-surface);
    border: 1px dashed var(--border-active);
    border-radius: 8px;
    padding: 10px 14px;
    transition: border-color 180ms var(--ease-optical), background-color 180ms var(--ease-optical);
  }

  [data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--signal-optical);
    background-color: var(--bg-elevated);
  }

  [data-testid="stExpander"] {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    transition: border-color 180ms var(--ease-optical);
  }

  [data-testid="stExpander"]:hover {
    border-color: var(--border-active);
  }

  .stButton > button,
  .stDownloadButton > button,
  .stFormSubmitButton > button {
    border-radius: 6px;
    border: 1px solid var(--border-subtle);
    font-weight: 500;
    transition: border-color 180ms var(--ease-optical), background-color 180ms var(--ease-optical);
  }

  .stButton > button:hover,
  .stDownloadButton > button:hover {
    border-color: var(--border-active);
  }

  /* Command bar */
  .vc-cmd-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 14px 20px;
    margin-bottom: 12px;
  }

  .vc-cmd-brand {
    display: flex;
    align-items: center;
    gap: 14px;
  }

  .vc-cmd-title {
    margin: 0;
    font-size: 1.28rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    line-height: 1.15;
  }

  .vc-cmd-sub {
    margin: 3px 0 0 0;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-secondary);
  }

  .vc-cmd-pills {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }

  .vc-hw-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 11px;
    border-radius: 999px;
    background: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.73rem;
    letter-spacing: 0.04em;
    color: var(--text-primary);
  }

  @keyframes vcDotPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.42; transform: scale(0.84); }
  }

  .vc-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
  }

  .vc-dot-green { background: var(--signal-safe); box-shadow: 0 0 7px rgba(16, 185, 129, 0.65); }
  .vc-dot-amber { background: var(--signal-warn); box-shadow: 0 0 7px rgba(245, 158, 11, 0.65); }
  .vc-dot-red   { background: var(--signal-critical); box-shadow: 0 0 9px rgba(239, 68, 68, 0.85); }
  .vc-dot-cyan  { background: var(--signal-optical); box-shadow: 0 0 7px rgba(56, 189, 248, 0.55); }
  .vc-dot-pulse { animation: vcDotPulse 1.15s ease-in-out infinite; }

  @keyframes vcAmberGlow {
    0%, 100% { box-shadow: 0 0 0 rgba(245, 158, 11, 0.0); }
    50% { box-shadow: 0 0 12px rgba(245, 158, 11, 0.28); }
  }

  @keyframes vcCrimsonAlert {
    0%, 100% { box-shadow: 0 0 6px rgba(239, 68, 68, 0.35); border-color: var(--signal-critical); }
    50% { box-shadow: 0 0 20px rgba(239, 68, 68, 0.72); border-color: #FCA5A5; }
  }

  /* Alert ribbon */
  .vc-ribbon {
    border-radius: 8px;
    padding: 9px 14px;
    margin-bottom: 10px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    border: 1px solid var(--border-subtle);
    transition: border-color 180ms var(--ease-optical), background-color 180ms var(--ease-optical);
  }

  .vc-ribbon-safe {
    background: rgba(16, 185, 129, 0.07);
    border-color: rgba(16, 185, 129, 0.35);
    color: #A7F3D0;
  }

  .vc-ribbon-nearmiss {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid var(--signal-warn);
    color: #FEF3C7;
    animation: vcAmberGlow 1.4s ease-in-out infinite;
  }

  .vc-ribbon-accident {
    background: rgba(239, 68, 68, 0.20);
    border: 1.5px solid var(--signal-critical);
    color: #FEE2E2;
    animation: vcCrimsonAlert 0.7s ease-in-out infinite;
  }

  .vc-ribbon-title {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }

  .vc-ribbon-msg {
    font-size: 0.84rem;
    color: var(--text-primary);
  }

  .vc-ribbon-meta {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.78rem;
    color: var(--text-secondary);
  }

  /* 4-card vertical telemetry rail */
  .vc-rail-stack {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-bottom: 10px;
  }

  .vc-rail-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 10px 12px;
    transition: border-color 180ms var(--ease-optical);
  }

  .vc-rail-card:hover {
    border-color: var(--border-active);
  }

  .vc-rail-safe { border-left: 3px solid var(--signal-safe); }
  .vc-rail-nearmiss { border-left: 3px solid var(--signal-warn); background: rgba(245, 158, 11, 0.08); }
  .vc-rail-accident { border-left: 3px solid var(--signal-critical); background: rgba(239, 68, 68, 0.12); }

  .vc-rail-eyebrow {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 5px;
  }

  .vc-rail-split {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }

  .vc-rail-kv small {
    display: block;
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 2px;
  }

  .vc-rail-kv strong {
    display: block;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.06rem;
    font-weight: 600;
    color: var(--text-primary);
  }

  /* Backward-compatible Bento KPI grid */
  .vc-bento-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 10px;
  }

  .vc-bento-tile {
    background: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 10px 12px;
    transition: border-color 180ms var(--ease-optical);
  }

  .vc-bento-tile:hover {
    border-color: var(--border-active);
  }

  .vc-bento-tile small {
    display: block;
    color: var(--text-secondary);
    font-size: 0.70rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 3px;
  }

  .vc-bento-tile strong {
    display: block;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.12rem;
    color: var(--text-primary);
  }

  .vc-status-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 8px;
  }

  .vc-status-safe     { border-color: rgba(16, 185, 129, 0.40); background: rgba(16, 185, 129, 0.07); }
  .vc-status-nearmiss { border-color: rgba(245, 158, 11, 0.55); background: rgba(245, 158, 11, 0.10); }
  .vc-status-accident { border-color: rgba(239, 68, 68, 0.75); background: rgba(239, 68, 68, 0.14); }

  /* Pills & badges */
  .vc-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-right: 6px;
    margin-bottom: 4px;
  }

  .vc-pill-green  { background: rgba(16, 185, 129, 0.14); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.45); }
  .vc-pill-amber  { background: rgba(245, 158, 11, 0.15); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.55); }
  .vc-pill-red    { background: rgba(239, 68, 68, 0.20);  color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.70); }
  .vc-pill-cyan   { background: rgba(56, 189, 248, 0.14); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.45); }
  .vc-pill-slate  { background: rgba(148, 163, 184, 0.12); color: #CBD5E1; border: 1px solid var(--border-subtle); }

  /* Forensic dossier card */
  .vc-dossier {
    background: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--signal-critical);
    border-radius: 8px;
    padding: 12px 15px;
    margin: 4px 0 10px 0;
  }

  .vc-dossier-amber {
    border-left-color: var(--signal-warn);
  }

  .vc-dossier-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
  }

  .vc-dossier-meta {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.76rem;
    color: var(--text-secondary);
  }

  .vc-dossier-summary {
    font-size: 0.90rem;
    line-height: 1.48;
    color: var(--text-primary);
    margin: 0 0 10px 0;
  }

  .vc-fault-box {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 9px 12px;
    margin-bottom: 10px;
  }

  .vc-speed-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
  }

  .vc-speed-chip {
    background: var(--bg-canvas);
    border: 1px solid var(--border-subtle);
    border-radius: 5px;
    padding: 3px 9px;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.77rem;
    color: var(--text-primary);
  }

  .vc-metrics-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
    gap: 8px;
    margin-top: 6px;
  }

  .vc-metric-cell {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 6px 9px;
  }

  .vc-metric-cell small {
    display: block;
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
  }

  .vc-metric-cell strong {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.90rem;
    color: var(--text-primary);
  }

  .vc-feed-card {
    background: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--border-subtle);
    border-radius: 7px;
    padding: 8px 10px;
    margin-bottom: 6px;
    font-size: 0.79rem;
    line-height: 1.38;
  }

  .vc-feed-acc { border-left-color: var(--signal-critical); background: rgba(239, 68, 68, 0.10); }
  .vc-feed-nm  { border-left-color: var(--signal-warn); background: rgba(245, 158, 11, 0.09); }

  /* Copilot verification card */
  .vc-copilot-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 9px 12px;
    margin: 8px 0 10px 0;
  }

  @media (prefers-reduced-motion: reduce) {
    .vc-dot-pulse, .vc-ribbon-nearmiss, .vc-ribbon-accident {
      animation: none !important;
    }
    .vc-rail-card, .vc-bento-tile, .vc-ribbon, [data-baseweb="tab"], [data-testid="stExpander"] {
      transition: none !important;
    }
  }
</style>
"""


_AUDIO_UNLOCK_HTML = """
<script>
(function(){
  if(window.__vcAudioUnlockBound)return;
  window.__vcAudioUnlockBound=true;
  function unlock(){
    try{
      var Ctx=window.AudioContext||window.webkitAudioContext;
      if(!Ctx)return;
      if(!window.__vcAudioCtx){window.__vcAudioCtx=new Ctx();}
      if(window.__vcAudioCtx.state==='suspended'&&window.__vcAudioCtx.resume){
        window.__vcAudioCtx.resume();
      }
    }catch(e){}
  }
  document.addEventListener('pointerdown',unlock,{passive:true});
  document.addEventListener('click',unlock,{passive:true});
  document.addEventListener('keydown',unlock,{passive:true});
})();
</script>
"""


def inject_optical_theme() -> None:
    """Inject the Optical Traffic Telemetry stylesheet and audio gesture hook."""
    st.html(OPTICAL_CSS)
    if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:
        st.html(_AUDIO_UNLOCK_HTML, unsafe_allow_javascript=True)


inject_telemetry_theme = inject_optical_theme


def _render_to_slot(slot: Any, html_markup: str) -> None:
    if slot is not None:
        slot.html(html_markup)
    else:
        st.html(html_markup)


def render_command_header(engine_status: str, active_model: str, total_incidents: int) -> None:
    """Render the top command bar with inline SVG optical reticle and hardware status pills."""
    status_upper = engine_status.strip().upper()
    if any(tok in status_upper for tok in ("LIVE", "STREAM", "ACCIDENT")):
        dot_cls = "vc-dot-red vc-dot-pulse"
    elif any(tok in status_upper for tok in ("MISSING", "ERROR", "WARN")):
        dot_cls = "vc-dot-amber"
    else:
        dot_cls = "vc-dot-green"

    svg_reticle = (
        '<svg width="38" height="38" viewBox="0 0 40 40" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<rect x="1.5" y="1.5" width="37" height="37" rx="8" fill="#0A0C0E" stroke="rgba(255,255,255,0.16)"/>'
        '<circle cx="20" cy="20" r="13" stroke="#38BDF8" stroke-opacity="0.40" stroke-width="1.2"/>'
        '<circle cx="20" cy="20" r="7.5" stroke="#10B981" stroke-opacity="0.72" stroke-width="1.2" stroke-dasharray="3 2"/>'
        '<line x1="20" y1="4" x2="20" y2="10" stroke="#38BDF8" stroke-width="1.3" stroke-linecap="round"/>'
        '<line x1="20" y1="30" x2="20" y2="36" stroke="#38BDF8" stroke-width="1.3" stroke-linecap="round"/>'
        '<line x1="4" y1="20" x2="10" y2="20" stroke="#38BDF8" stroke-width="1.3" stroke-linecap="round"/>'
        '<line x1="30" y1="20" x2="36" y2="20" stroke="#38BDF8" stroke-width="1.3" stroke-linecap="round"/>'
        '<circle cx="20" cy="20" r="2.4" fill="#10B981"/>'
        "</svg>"
    )

    header_html = (
        '<div class="vc-cmd-header">'
        '<div class="vc-cmd-brand">'
        f"{svg_reticle}"
        "<div>"
        '<h1 class="vc-cmd-title">VisionCore</h1>'
        '<p class="vc-cmd-sub">REAL-TIME VRU &amp; COLLISION TELEMETRY</p>'
        "</div>"
        "</div>"
        '<div class="vc-cmd-pills">'
        f'<span class="vc-hw-pill"><span class="vc-dot {dot_cls}"></span>{html_lib.escape(status_upper)}</span>'
        f'<span class="vc-hw-pill"><span class="vc-dot vc-dot-cyan"></span>OFFLINE SAFE &middot; {html_lib.escape(active_model)}</span>'
        f'<span class="vc-hw-pill">{int(total_incidents)} LOGGED</span>'
        "</div>"
        "</div>"
    )
    st.html(header_html)


def render_header(model_ready: bool, video_active: bool = False, total_incidents: int = 0) -> None:
    """Backward-compatible wrapper delegating to render_command_header."""
    if video_active:
        status = "LIVE OPTICS STREAM"
    elif model_ready:
        status = "ONNX CPU READY"
    else:
        status = "MODEL MISSING"
    render_command_header(
        engine_status=status,
        active_model="yolov8n.onnx" if model_ready else "no-model",
        total_incidents=total_incidents,
    )


def render_alert_ribbon(
    level: str,
    message: str,
    faulty_party: str | None = None,
    speed_kmh: float | None = None,
    *,
    slot: Any = None,
    detail: str | None = None,
) -> None:
    """Render the docked full-width alert ribbon directly above the optical viewport."""
    norm_level = level.strip().upper()
    if norm_level == "ACCIDENT":
        cls = "vc-ribbon-accident"
        dot_cls = "vc-dot-red vc-dot-pulse"
        tag = "[!] COLLISION DETECTED"
        msg = message or "Confirmed impact event"
    elif norm_level == "NEAR_MISS":
        cls = "vc-ribbon-nearmiss"
        dot_cls = "vc-dot-amber vc-dot-pulse"
        tag = "[!] NEAR-MISS WARNING"
        msg = message or "Converging trajectory hazard"
    else:
        cls = "vc-ribbon-safe"
        dot_cls = "vc-dot-green"
        tag = "OPTICAL FEED NOMINAL"
        msg = message or "MONITORING TRAFFIC FLOW"

    extra_parts: list[str] = []
    if faulty_party:
        extra_parts.append(
            f'<span class="vc-pill vc-pill-red" style="margin:0;">FAULTY: {html_lib.escape(faulty_party)}</span>'
        )
    if speed_kmh is not None and speed_kmh > 0:
        extra_parts.append(f"{speed_kmh:.0f} km/h")
    if detail:
        extra_parts.append(html_lib.escape(detail))

    right_html = " | ".join(extra_parts) if extra_parts else ""
    ribbon_html = (
        f'<div class="vc-ribbon {cls}">'
        '<span style="display:inline-flex; align-items:center; gap:9px; flex-wrap:wrap;">'
        f'<span class="vc-dot {dot_cls}"></span>'
        f'<span class="vc-ribbon-title">{tag}</span>'
        f'<span class="vc-ribbon-msg">&mdash; {html_lib.escape(msg)}</span>'
        "</span>"
        f'<span class="vc-ribbon-meta">{right_html}</span>'
        "</div>"
    )
    _render_to_slot(slot, ribbon_html)


def render_alert_banner(
    slot: Any,
    status: str,
    headline: str,
    detail: str,
    faulty_party: str | None = None,
    affected_party: str | None = None,
) -> None:
    """Backward-compatible wrapper delegating to render_alert_ribbon."""
    msg = headline
    if faulty_party and affected_party:
        msg = f"{headline} ({faulty_party} -> {affected_party})"
    render_alert_ribbon(
        level=status,
        message=msg,
        faulty_party=faulty_party,
        slot=slot,
        detail=detail,
    )


def render_telemetry_rail(
    status: str,
    fps: float,
    peak_speed_kmh: float,
    vru_count: int,
    vehicle_count: int,
    near_misses: int,
    accidents: int,
    *,
    risk_score: int = 0,
    lighting: str = "day",
    calibration_label: str = "Auto",
    slot: Any = None,
) -> None:
    """Render the vertical 4-card Bento Telemetry Rail alongside the viewport."""
    norm = status.strip().upper()
    if norm == "ACCIDENT":
        rail_cls = "vc-rail-accident"
        pill = '<span class="vc-pill vc-pill-red"><span class="vc-dot vc-dot-red vc-dot-pulse"></span>ACCIDENT</span>'
    elif norm == "NEAR_MISS":
        rail_cls = "vc-rail-nearmiss"
        pill = '<span class="vc-pill vc-pill-amber"><span class="vc-dot vc-dot-amber vc-dot-pulse"></span>NEAR-MISS</span>'
    else:
        rail_cls = "vc-rail-safe"
        pill = '<span class="vc-pill vc-pill-green"><span class="vc-dot vc-dot-green"></span>SAFE</span>'

    fps_disp = f"{fps:.1f}" if fps > 0 else "--"
    nm_color = "color:#F59E0B;" if near_misses > 0 else ""
    acc_color = "color:#EF4444;" if accidents > 0 else ""

    rail_html = (
        '<div class="vc-rail-stack">'
        f'<div class="vc-rail-card {rail_cls}">'
        '<div class="vc-rail-eyebrow">01 / Signal Status</div>'
        f'<div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">{pill}'
        f'<span class="vc-num" style="font-size:0.82rem; color:#94A3B8;">RISK {int(risk_score)}/100 &middot; {html_lib.escape(lighting.upper())}</span></div>'
        "</div>"
        '<div class="vc-rail-card">'
        '<div class="vc-rail-eyebrow">02 / Optical Throughput</div>'
        '<div class="vc-rail-split">'
        f'<div class="vc-rail-kv"><small>Stream FPS</small><strong>{fps_disp}</strong></div>'
        f'<div class="vc-rail-kv"><small>Scale Calib</small><strong>{html_lib.escape(calibration_label)}</strong></div>'
        "</div></div>"
        '<div class="vc-rail-card">'
        '<div class="vc-rail-eyebrow">03 / Scene Kinematics</div>'
        '<div class="vc-rail-split">'
        f'<div class="vc-rail-kv"><small>Peak Speed</small><strong>{peak_speed_kmh:.1f} km/h</strong></div>'
        f'<div class="vc-rail-kv"><small>VRUs / Vehicles</small><strong>{int(vru_count)} / {int(vehicle_count)}</strong></div>'
        "</div></div>"
        '<div class="vc-rail-card">'
        '<div class="vc-rail-eyebrow">04 / Clip Events</div>'
        '<div class="vc-rail-split">'
        f'<div class="vc-rail-kv"><small>Near-Misses</small><strong style="{nm_color}">{int(near_misses)}</strong></div>'
        f'<div class="vc-rail-kv"><small>Accidents</small><strong style="{acc_color}">{int(accidents)}</strong></div>'
        "</div></div>"
        "</div>"
    )
    _render_to_slot(slot, rail_html)


def render_status_html(status: str, risk_score: int, lighting: str) -> str:
    """Return HTML for the compact risk status card."""
    if status == "ACCIDENT":
        cls = "vc-status-accident"
        pill = '<span class="vc-pill vc-pill-red"><span class="vc-dot vc-dot-red vc-dot-pulse"></span>ACCIDENT DETECTED</span>'
    elif status == "NEAR_MISS":
        cls = "vc-status-nearmiss"
        pill = '<span class="vc-pill vc-pill-amber"><span class="vc-dot vc-dot-amber vc-dot-pulse"></span>NEAR-MISS RISK</span>'
    else:
        cls = "vc-status-safe"
        pill = '<span class="vc-pill vc-pill-green"><span class="vc-dot vc-dot-green"></span>SAFE</span>'
    return (
        f'<div class="vc-status-card {cls}">'
        f"{pill}"
        f'<div class="vc-num" style="margin-top:6px; font-size:0.84rem; color:#CBD5E1;">'
        f"Risk Score: <strong>{risk_score}/100</strong> &middot; Lighting: <strong>{html_lib.escape(lighting.upper())}</strong>"
        f"</div></div>"
    )


def render_bento_kpis(items: list[tuple[str, str]]) -> str:
    """Return HTML for a 2-column telemetry KPI grid with tabular numerals."""
    tiles = "".join(
        f'<div class="vc-bento-tile"><small>{html_lib.escape(lbl)}</small>'
        f"<strong>{html_lib.escape(val)}</strong></div>"
        for lbl, val in items
    )
    return f'<div class="vc-bento-grid">{tiles}</div>'


def render_feed_card_html(event_type: str, event_id: str, t_sec: float, summary: str) -> str:
    """Return compact HTML alert card for the live alert ticker."""
    is_acc = event_type == "ACCIDENT"
    cls = "vc-feed-acc" if is_acc else "vc-feed-nm"
    label = "ACCIDENT" if is_acc else "NEAR-MISS"
    dot_cls = "vc-dot-red" if is_acc else "vc-dot-amber"
    return (
        f'<div class="vc-feed-card {cls}">'
        f'<span class="vc-dot {dot_cls}" style="margin-right:6px;"></span>'
        f"<strong>{label}</strong> &middot; <code>{html_lib.escape(event_id)}</code> "
        f'@ <span class="vc-num">T+{t_sec:.1f}s</span><br/>'
        f'<span style="color:#CBD5E1;">{html_lib.escape(summary)}</span>'
        f"</div>"
    )


def render_forensic_incident_card(incident: VivaIncident, expanded: bool = False) -> None:
    """Render an editorial forensic dossier card with fault attribution, speeds, and 3-frame strip."""
    is_acc = incident.event_type == "ACCIDENT"
    tag_prefix = "ACCIDENT" if is_acc else "NEAR-MISS"
    fault_snip = (
        f" | Fault: {incident.faulty_party}" if getattr(incident, "faulty_party", "") else ""
    )
    expander_label = (
        f"[{tag_prefix}] {incident.severity} | {incident.event_id} | "
        f"{incident.video_name} @ T+{incident.video_timestamp_sec:.1f}s | "
        f"{', '.join(incident.involved_objects)}{fault_snip}"
    )

    with st.expander(expander_label, expanded=expanded):
        dossier_cls = "vc-dossier" if is_acc else "vc-dossier vc-dossier-amber"
        pill_cls = "vc-pill-red" if is_acc else "vc-pill-amber"
        dot_cls = "vc-dot-red" if is_acc else "vc-dot-amber"
        max_spd = float(getattr(incident, "max_impact_speed_kmh", 0.0) or 0.0)
        ttc_disp = f"{incident.min_ttc_sec:.2f}s" if incident.min_ttc_sec is not None else "N/A"

        pills_html = (
            f'<span class="vc-pill {pill_cls}"><span class="vc-dot {dot_cls}"></span>{html_lib.escape(incident.event_type)}</span>'
            f'<span class="vc-pill vc-pill-cyan">{html_lib.escape(incident.severity)}</span>'
            f'<span class="vc-pill vc-pill-slate">{html_lib.escape(incident.lighting.upper())}</span>'
        )
        if max_spd > 0.0:
            pills_html += f'<span class="vc-pill vc-pill-cyan">Peak {max_spd:.1f} km/h</span>'

        faulty_party = getattr(incident, "faulty_party", "")
        fault_conf = getattr(incident, "fault_confidence", "")
        fault_score = int(getattr(incident, "fault_score", 0) or 0)
        fault_reason = getattr(incident, "fault_reason", "")
        fault_disclaimer = getattr(
            incident,
            "fault_disclaimer",
            "Preliminary computer-vision heuristic estimate based on monocular trajectory & speed.",
        )
        speeds_map = getattr(incident, "involved_speeds_kmh", {}) or {}

        fault_section = ""
        if faulty_party or speeds_map:
            fault_hdr = (
                f'<div><span class="vc-pill {"vc-pill-red" if is_acc else "vc-pill-amber"}">'
                f"Likely Faulty Party: {html_lib.escape(faulty_party)}"
                f"</span>"
                f'<span class="vc-pill vc-pill-slate">Confidence: {html_lib.escape(fault_conf or "N/A")} ({fault_score}/100)</span></div>'
                if faulty_party
                else ""
            )
            reason_html = (
                f'<div style="margin-top:5px; font-size:0.86rem; color:#F1F5F9;">{html_lib.escape(fault_reason)}</div>'
                if fault_reason
                else ""
            )
            speed_chips = "".join(
                f'<span class="vc-speed-chip">{html_lib.escape(obj)}: <strong>{spd:.1f} km/h</strong></span>'
                for obj, spd in speeds_map.items()
            )
            speeds_html = f'<div class="vc-speed-row">{speed_chips}</div>' if speed_chips else ""
            disc_html = (
                f'<div style="margin-top:6px; font-size:0.73rem; color:#64748B;"><em>{html_lib.escape(fault_disclaimer)}</em></div>'
                if faulty_party
                else ""
            )
            fault_section = (
                f'<div class="vc-fault-box">{fault_hdr}{reason_html}{speeds_html}{disc_html}</div>'
            )

        metrics_strip = (
            '<div class="vc-metrics-strip">'
            f'<div class="vc-metric-cell"><small>Risk Score</small><strong>{incident.risk_score}/100</strong></div>'
            f'<div class="vc-metric-cell"><small>Peak Speed</small><strong>{max_spd:.1f} km/h</strong></div>'
            f'<div class="vc-metric-cell"><small>Min TTC</small><strong>{ttc_disp}</strong></div>'
            f'<div class="vc-metric-cell"><small>Overlap IoU</small><strong>{incident.overlap_iou:.2f}</strong></div>'
            f'<div class="vc-metric-cell"><small>Speed Drop</small><strong>{incident.speed_drop_pct:.1f}%</strong></div>'
            f'<div class="vc-metric-cell"><small>Timestamp</small><strong>T+{incident.video_timestamp_sec:.2f}s</strong></div>'
            "</div>"
        )

        card_html = (
            f'<div class="{dossier_cls}">'
            '<div class="vc-dossier-head">'
            f"<div>{pills_html}</div>"
            f'<span class="vc-dossier-meta"><code>{html_lib.escape(incident.event_id)}</code> &middot; {html_lib.escape(incident.video_name)}</span>'
            "</div>"
            f'<p class="vc-dossier-summary">{html_lib.escape(incident.summary_text)}</p>'
            f"{fault_section}"
            f"{metrics_strip}"
            "</div>"
        )
        st.html(card_html)

        c_pre, c_peak, c_post = st.columns(3)
        for col, slot_key, caption in (
            (c_pre, "pre", "T-0.5s PRE"),
            (c_peak, "peak", "T=0.0 PEAK"),
            (c_post, "post", "T+0.5s POST"),
        ):
            shot_path = incident.screenshots.get(slot_key, "")
            with col:
                if shot_path and Path(shot_path).is_file():
                    st.image(
                        shot_path,
                        caption=caption,
                        width="stretch",
                        alt=f"{incident.event_id} {caption} evidence frame",
                    )
                else:
                    st.caption(f"{caption} unavailable")


render_incident_card = render_forensic_incident_card


def detect_audio_mime(raw_bytes: bytes) -> str:
    """Detect browser audio MIME type from the first 12 header bytes."""
    head = raw_bytes[:12]
    if head.startswith(b"OggS"):
        return "audio/ogg"
    if len(head) >= 12 and b"ftyp" in head[4:12]:
        return "audio/mp4"
    if head.startswith(b"RIFF"):
        return "audio/wav"
    return "audio/mpeg"


@st.cache_data(show_spinner=False)
def _encode_alert_audio_b64(path_str: str, mtime_ns: int) -> tuple[str, str]:
    raw = Path(path_str).read_bytes()
    return detect_audio_mime(raw[:12]), base64.b64encode(raw).decode("ascii")


def load_alert_audio_b64(audio_path: Path | None = None) -> tuple[str, str] | None:
    """Load and base64-encode custom alert audio if present on disk."""
    target = DEFAULT_ALERT_AUDIO_PATH if audio_path is None else Path(audio_path)
    if not target.is_file():
        return None
    try:
        mtime_ns = target.stat().st_mtime_ns
    except OSError:
        return None
    return _encode_alert_audio_b64(str(target.resolve()), mtime_ns)


def _build_webaudio_fallback_html(event_type: str, nonce: str) -> str:
    if event_type == "ACCIDENT":
        tone_js = (
            "var seq=[880,660,880,660,880,660];"
            "seq.forEach(function(f,i){playTone(f, i*0.20, 0.19, 'sawtooth', 0.14);});"
        )
    else:
        tone_js = (
            "playTone(880, 0.00, 0.13, 'triangle', 0.11);"
            "playTone(880, 0.18, 0.14, 'triangle', 0.11);"
        )

    return (
        f'<div data-audio-nonce="{html_lib.escape(nonce)}" style="display:none;"></div>'
        "<script>"
        "(function(){"
        "try{"
        "var Ctx=window.AudioContext||window.webkitAudioContext;"
        "if(!Ctx)return;"
        "var ctx=new Ctx();"
        "if(ctx.state==='suspended'&&ctx.resume){ctx.resume();}"
        "function playTone(freq,offset,dur,type,vol){"
        "var osc=ctx.createOscillator();var gain=ctx.createGain();"
        "osc.type=type;osc.frequency.setValueAtTime(freq,ctx.currentTime+offset);"
        "gain.gain.setValueAtTime(vol,ctx.currentTime+offset);"
        "gain.gain.exponentialRampToValueAtTime(0.001,ctx.currentTime+offset+dur);"
        "osc.connect(gain);gain.connect(ctx.destination);"
        "osc.start(ctx.currentTime+offset);osc.stop(ctx.currentTime+offset+dur);"
        "}"
        f"{tone_js}"
        "}catch(e){}"
        "})();"
        "</script>"
    )


def build_mute_audio_html(muted: bool, nonce: str | None = None) -> str:
    """Build DOMPurify-safe JS snippet to toggle mute state and halt active audio immediately."""
    safe_nonce = nonce if nonce is not None else str(time.time_ns())
    esc_nonce = html_lib.escape(safe_nonce)
    mute_js = "true" if muted else "false"
    stop_js = (
        "try{"
        "if(host.__vcActiveAlertTimer){clearTimeout(host.__vcActiveAlertTimer);host.__vcActiveAlertTimer=null;}"
        "if(host.__vcActiveAudioSource){try{host.__vcActiveAudioSource.stop();}catch(e){}host.__vcActiveAudioSource=null;}"
        "if(host.__vcActiveAlertAudio){host.__vcActiveAlertAudio.pause();host.__vcActiveAlertAudio.currentTime=0;}"
        "}catch(e){}"
        if muted
        else ""
    )
    return (
        f'<div data-audio-mute="{mute_js}" data-audio-nonce="{esc_nonce}" style="display:none;"></div>'
        "<script>"
        "(function(){"
        f"var _nonce='{esc_nonce}';"
        "var host=window;"
        "try{if(window.parent&&window.parent.document){host=window.parent;}}catch(e){host=window;}"
        f"host.__vcAudioMuted={mute_js};"
        f"{stop_js}"
        "})();"
        "</script>"
    )


def sync_audio_mute_state(muted: bool, slot: Any = None, nonce: str | None = None) -> None:
    """Propagate mute flag into browser window and immediately stop active playback if muted."""
    mute_html = build_mute_audio_html(muted=muted, nonce=nonce)
    if slot is not None:
        with slot:
            _embed_audio_html(mute_html)
    else:
        _embed_audio_html(mute_html)


def build_audio_alert_html(
    event_type: str = "ACCIDENT",
    nonce: str | None = None,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    audio_path: Path | None = None,
) -> str:
    """
    Build standalone HTML/JS alert playback snippet.

    Uses Web Audio API decodeAudioData on an unlocked main-window AudioContext
    (with HTMLAudioElement fallback) to play the bundled warning clip from `start_sec`,
    or falls back to Web Audio tone synthesis if the audio asset is missing.
    """
    resolved_type = (event_type or "ACCIDENT").strip().upper()
    safe_nonce = nonce if nonce is not None else str(time.time_ns())
    audio_payload = load_alert_audio_b64(audio_path=audio_path)
    if audio_payload is None:
        return _build_webaudio_fallback_html(resolved_type, safe_nonce)

    mime_type, b64_audio = audio_payload
    seek_val = max(0.0, float(start_sec))
    dur_val = max(0.0, float(duration_sec)) if duration_sec is not None else 0.0
    esc_nonce = html_lib.escape(safe_nonce)

    return (
        f'<div data-audio-nonce="{esc_nonce}" style="display:none;"></div>'
        "<script>"
        "(function(){"
        f"var _nonce='{esc_nonce}';"
        "var host=window;"
        "try{if(window.parent&&window.parent.document){host=window.parent;}}catch(e){host=window;}"
        "try{"
        "if(host.__vcAudioMuted)return;"
        "if(host.__vcActiveAlertTimer){clearTimeout(host.__vcActiveAlertTimer);host.__vcActiveAlertTimer=null;}"
        "if(host.__vcActiveAudioSource){try{host.__vcActiveAudioSource.stop();}catch(e){}host.__vcActiveAudioSource=null;}"
        "if(host.__vcActiveAlertAudio){"
        "host.__vcActiveAlertAudio.pause();"
        "host.__vcActiveAlertAudio.currentTime=0;"
        "}"
        "}catch(e){}"
        f"var startAt={seek_val:.3f};"
        f"var durSec={dur_val:.3f};"
        f"var mime='{mime_type}';"
        f"var dataUri='data:{mime_type};base64,{b64_audio}';"
        "function fallbackHtmlAudio(){"
        "try{"
        "if(host.__vcAudioMuted)return;"
        "var audio=new Audio(dataUri);"
        "audio.preload='auto';"
        "host.__vcActiveAlertAudio=audio;"
        "var started=false;"
        "function go(){"
        "if(started||host.__vcAudioMuted)return;started=true;"
        "try{"
        "var d=audio.duration;"
        "var t=startAt;"
        "if(isFinite(d)&&d&&Math.max(t,d)===t){t=0;}"
        "if(t){audio.currentTime=t;}"
        "}catch(e){}"
        "var p=audio.play();"
        "if(p&&typeof p.catch==='function'){p.catch(function(){});}"
        "if(durSec){"
        "host.__vcActiveAlertTimer=setTimeout(function(){"
        "try{if(host.__vcActiveAlertAudio===audio){audio.pause();audio.currentTime=0;}}catch(e){}"
        "},durSec*1000);"
        "}"
        "}"
        "audio.addEventListener('loadedmetadata',go,{once:true});"
        "if(audio.readyState){go();}"
        "}catch(e){}"
        "}"
        "try{"
        "var Ctx=host.AudioContext||host.webkitAudioContext;"
        "if(!Ctx){fallbackHtmlAudio();return;}"
        "var ctx=host.__vcAudioCtx||(host.__vcAudioCtx=new Ctx());"
        "var playDecoded=function(decoded){"
        "try{"
        "if(host.__vcAudioMuted)return;"
        "var src=ctx.createBufferSource();"
        "src.buffer=decoded;"
        "src.connect(ctx.destination);"
        "var cd=decoded.duration||0;"
        "var off=(startAt&&cd&&Math.min(startAt,cd)===startAt&&startAt!==cd)?startAt:0;"
        "host.__vcActiveAudioSource=src;"
        "if(durSec){"
        "src.start(0,off,Math.min(durSec,Math.max(0.05,cd-off)));"
        "}else{"
        "src.start(0,off);"
        "}"
        "}catch(e){fallbackHtmlAudio();}"
        "};"
        "var startDecode=function(){"
        "fetch(dataUri).then(function(r){return r.arrayBuffer();}).then(function(buf){"
        "ctx.decodeAudioData(buf,playDecoded,fallbackHtmlAudio);"
        "}).catch(fallbackHtmlAudio);"
        "};"
        "if(ctx.state==='suspended'&&ctx.resume){"
        "ctx.resume().then(startDecode).catch(fallbackHtmlAudio);"
        "}else{"
        "startDecode();"
        "}"
        "}catch(e){fallbackHtmlAudio();}"
        "})();"
        "</script>"
    )


def _embed_audio_html(audio_html: str) -> None:
    if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:
        st.html(audio_html, unsafe_allow_javascript=True)
    else:
        import streamlit.components.v1 as components

        components.html(audio_html, height=0, width=0)


def trigger_audio_alert(
    slot: Any = None,
    event_type: str | None = None,
    nonce: str | None = None,
    enabled: bool = True,
    now_ts: float | None = None,
    last_played_ts: float | None = None,
    cooldown_sec: float = 0.0,
    bypass_cooldown: bool = False,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    audio_path: Path | None = None,
) -> float | None:
    """
    Play warning/accident audio directly in the Streamlit page without echo or layout shift.

    Supports both `with audio_slot: trigger_audio_alert(level)` and
    explicit `trigger_audio_alert(audio_slot, level, ...)`.
    Returns the monotonic timestamp when audio fired, or `last_played_ts` if throttled/muted.
    """
    if isinstance(slot, str) and event_type is None:
        event_type = slot
        slot = None

    resolved_type = (event_type or "ACCIDENT").strip().upper()
    if not enabled:
        return last_played_ts

    current_ts = time.monotonic() if now_ts is None else now_ts
    if (
        not bypass_cooldown
        and last_played_ts is not None
        and (current_ts - last_played_ts) < cooldown_sec
    ):
        return last_played_ts

    safe_nonce = nonce if nonce is not None else str(time.time_ns())
    audio_html = build_audio_alert_html(
        event_type=resolved_type,
        nonce=safe_nonce,
        start_sec=start_sec,
        duration_sec=duration_sec,
        audio_path=audio_path,
    )
    if slot is not None:
        with slot:
            _embed_audio_html(audio_html)
    else:
        _embed_audio_html(audio_html)
    return current_ts
