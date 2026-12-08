"""
Traffic Safety Telemetry Design System & Reusable UI Components for VisionCore.

Implements the obsidian telemetry theme tokens, SVG header mark, Bento KPI grid,
live visual alert banners, forensic incident cards (with speed & fault attribution),
and zero-dependency Web Audio API alert chimes.
"""

from __future__ import annotations

import html as html_lib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st
import streamlit.components.v1 as components

if TYPE_CHECKING:
    from visioncore.viva.store_and_rag import VivaIncident

TELEMETRY_CSS = """
<style>
  :root {
    --vc-canvas: #090B10;
    --vc-surface: #11151E;
    --vc-card: #161B26;
    --vc-border: rgba(255, 255, 255, 0.08);
    --vc-border-active: rgba(255, 255, 255, 0.18);
    --vc-ink: #F8FAFC;
    --vc-muted: #94A3B8;
    --vc-safe: #10B981;
    --vc-amber: #F59E0B;
    --vc-crimson: #EF4444;
    --vc-cyan: #06B6D4;
    --vc-font-ui: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    --vc-font-mono: 'JetBrains Mono', 'Cascadia Code', 'Consolas', monospace;
  }

  .stApp {
    background-color: var(--vc-canvas);
    color: var(--vc-ink);
    font-family: var(--vc-font-ui);
  }

  section[data-testid="stSidebar"] {
    background-color: var(--vc-surface);
    border-right: 1px solid var(--vc-border);
  }

  .vc-num, code, .stMetric [data-testid="stMetricValue"] {
    font-family: var(--vc-font-mono) !important;
    font-variant-numeric: tabular-nums !important;
  }

  .vc-header-shell {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    background: linear-gradient(135deg, #11151E 0%, #161B26 100%);
    border: 1px solid var(--vc-border);
    border-radius: 14px;
    padding: 16px 22px;
    margin-bottom: 16px;
  }

  .vc-header-brand {
    display: flex;
    align-items: center;
    gap: 14px;
  }

  .vc-header-title {
    margin: 0;
    font-size: 1.42rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--vc-ink);
  }

  .vc-header-sub {
    margin: 3px 0 0 0;
    font-size: 0.85rem;
    color: var(--vc-muted);
  }

  .vc-live-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    background: var(--vc-card);
    border: 1px solid var(--vc-border);
    font-family: var(--vc-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.76rem;
    letter-spacing: 0.04em;
    color: var(--vc-ink);
  }

  @keyframes vcDotPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.82); }
  }

  .vc-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }
  .vc-dot-green { background: var(--vc-safe); box-shadow: 0 0 8px rgba(16, 185, 129, 0.7); }
  .vc-dot-amber { background: var(--vc-amber); box-shadow: 0 0 8px rgba(245, 158, 11, 0.7); }
  .vc-dot-red   { background: var(--vc-crimson); box-shadow: 0 0 10px rgba(239, 68, 68, 0.9); }
  .vc-dot-cyan  { background: var(--vc-cyan); }
  .vc-dot-pulse { animation: vcDotPulse 1.1s ease-in-out infinite; }

  .vc-bento-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 10px;
  }

  .vc-bento-tile {
    background: var(--vc-card);
    border: 1px solid var(--vc-border);
    border-radius: 10px;
    padding: 10px 12px;
    transition: border-color 180ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  .vc-bento-tile:hover {
    border-color: var(--vc-border-active);
  }
  .vc-bento-tile small {
    display: block;
    color: var(--vc-muted);
    font-size: 0.71rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 3px;
  }
  .vc-bento-tile strong {
    display: block;
    font-family: var(--vc-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.18rem;
    color: var(--vc-ink);
  }

  .vc-status-card {
    background: var(--vc-card);
    border: 1px solid var(--vc-border);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 10px;
    transition: border-color 180ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  .vc-status-safe     { border-color: rgba(16, 185, 129, 0.45); background: rgba(16, 185, 129, 0.08); }
  .vc-status-nearmiss { border-color: rgba(245, 158, 11, 0.65); background: rgba(245, 158, 11, 0.12); }
  .vc-status-accident { border-color: rgba(239, 68, 68, 0.85); background: rgba(239, 68, 68, 0.16); }

  .vc-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-right: 6px;
    margin-bottom: 4px;
  }
  .vc-pill-green  { background: rgba(16, 185, 129, 0.15); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.55); }
  .vc-pill-amber  { background: rgba(245, 158, 11, 0.15); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.65); }
  .vc-pill-red    { background: rgba(239, 68, 68, 0.22);  color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.80); }
  .vc-pill-cyan   { background: rgba(6, 182, 212, 0.14);  color: #67e8f9; border: 1px solid rgba(6, 182, 212, 0.45); }
  .vc-pill-slate  { background: rgba(148, 163, 184, 0.12); color: #cbd5e1; border: 1px solid var(--vc-border); }

  @keyframes vcAmberGlow {
    0%, 100% { box-shadow: 0 0 0 rgba(245, 158, 11, 0.0); }
    50% { box-shadow: 0 0 14px rgba(245, 158, 11, 0.35); }
  }
  @keyframes vcCrimsonAlert {
    0%, 100% { box-shadow: 0 0 8px rgba(239, 68, 68, 0.40); border-color: #EF4444; }
    50% { box-shadow: 0 0 24px rgba(239, 68, 68, 0.88); border-color: #FCA5A5; }
  }

  .vc-alert-banner {
    position: relative;
    border-radius: 12px;
    padding: 11px 16px;
    margin-bottom: 12px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    border: 1px solid var(--vc-border);
    transition: all 180ms cubic-bezier(0.22, 1, 0.36, 1);
  }
  .vc-alert-safe {
    background: rgba(16, 185, 129, 0.08);
    border-color: rgba(16, 185, 129, 0.40);
    color: #A7F3D0;
  }
  .vc-alert-nearmiss {
    background: rgba(245, 158, 11, 0.16);
    border: 1.5px solid #F59E0B;
    color: #FEF3C7;
    animation: vcAmberGlow 1.4s ease-in-out infinite;
  }
  .vc-alert-accident {
    background: rgba(239, 68, 68, 0.24);
    border: 2px solid #EF4444;
    color: #FEE2E2;
    animation: vcCrimsonAlert 0.65s ease-in-out infinite;
  }

  .vc-fault-panel {
    background: #0D1119;
    border: 1px solid var(--vc-border);
    border-left: 3px solid var(--vc-crimson);
    border-radius: 8px;
    padding: 10px 14px;
    margin: 10px 0 12px 0;
  }
  .vc-fault-panel-amber {
    border-left-color: var(--vc-amber);
  }
  .vc-speed-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
  }
  .vc-speed-chip {
    background: var(--vc-card);
    border: 1px solid var(--vc-border);
    border-radius: 6px;
    padding: 4px 10px;
    font-family: var(--vc-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.80rem;
    color: var(--vc-ink);
  }

  .vc-feed-card {
    background: var(--vc-card);
    border: 1px solid var(--vc-border);
    border-left: 3px solid var(--vc-border);
    border-radius: 8px;
    padding: 8px 10px;
    margin-bottom: 8px;
    font-size: 0.81rem;
    line-height: 1.38;
  }
  .vc-feed-acc { border-left-color: var(--vc-crimson); background: rgba(239, 68, 68, 0.11); }
  .vc-feed-nm  { border-left-color: var(--vc-amber); background: rgba(245, 158, 11, 0.10); }

  @media (prefers-reduced-motion: reduce) {
    .vc-dot-pulse, .vc-alert-nearmiss, .vc-alert-accident {
      animation: none !important;
    }
    .vc-bento-tile, .vc-status-card, .vc-alert-banner {
      transition: none !important;
    }
  }
</style>
"""


def inject_telemetry_theme() -> None:
    """Inject the obsidian Traffic Safety Telemetry CSS design system."""
    st.markdown(TELEMETRY_CSS, unsafe_allow_html=True)


def render_header(model_ready: bool, video_active: bool = False) -> None:
    """Render the custom inline SVG Traffic Radar header mark and live status pill."""
    svg_logo = """
    <svg width="40" height="40" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect x="1.5" y="1.5" width="37" height="37" rx="9" fill="#090B10" stroke="rgba(255,255,255,0.16)"/>
      <circle cx="20" cy="20" r="13" stroke="#06B6D4" stroke-opacity="0.35" stroke-width="1.3"/>
      <circle cx="20" cy="20" r="8" stroke="#10B981" stroke-opacity="0.65" stroke-width="1.3" stroke-dasharray="3 2"/>
      <path d="M20 20L30 11" stroke="#06B6D4" stroke-width="1.8" stroke-linecap="round"/>
      <circle cx="20" cy="20" r="2.6" fill="#10B981"/>
      <circle cx="29" cy="12" r="2.2" fill="#F59E0B"/>
    </svg>
    """
    if video_active:
        badge_dot = '<span class="vc-dot vc-dot-red vc-dot-pulse"></span>LIVE STREAM'
    elif model_ready:
        badge_dot = '<span class="vc-dot vc-dot-green"></span>ONNX CPU STANDBY'
    else:
        badge_dot = '<span class="vc-dot vc-dot-amber"></span>MODEL MISSING'

    st.markdown(
        f"""
        <div class="vc-header-shell">
          <div class="vc-header-brand">
            {svg_logo}
            <div>
              <h1 class="vc-header-title">VisionCore Telemetry Console</h1>
              <p class="vc-header-sub">CPU-Only YOLOv8n ONNX &bull; Est. Speed &amp; Fault Attribution &bull; 3-Frame Evidence &bull; Offline Cited RAG</p>
            </div>
          </div>
          <div class="vc-live-badge">{badge_dot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_html(status: str, risk_score: int, lighting: str) -> str:
    """Return HTML for the telemetry risk status card."""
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
        f'<div class="vc-num" style="margin-top:6px; font-size:0.86rem; color:#CBD5E1;">'
        f"Risk Score: <strong>{risk_score}/100</strong> &bull; Lighting: <strong>{html_lib.escape(lighting.upper())}</strong>"
        f"</div></div>"
    )


def render_bento_kpis(items: list[tuple[str, str]]) -> str:
    """Return HTML for a modular 2-column Bento KPI grid with tabular-nums."""
    tiles = "".join(
        f'<div class="vc-bento-tile"><small>{html_lib.escape(lbl)}</small>'
        f"<strong>{html_lib.escape(val)}</strong></div>"
        for lbl, val in items
    )
    return f'<div class="vc-bento-grid">{tiles}</div>'


def render_alert_banner(
    slot: Any,
    status: str,
    headline: str,
    detail: str,
    faulty_party: str | None = None,
    affected_party: str | None = None,
) -> None:
    """Render the dedicated live alert banner directly above the video player."""
    if status == "ACCIDENT":
        cls = "vc-alert-accident"
        if faulty_party and affected_party:
            title = f"CRITICAL ALERT: COLLISION DETECTED &mdash; {html_lib.escape(faulty_party)} &rarr; {html_lib.escape(affected_party)}"
        else:
            title = "CRITICAL ALERT: COLLISION DETECTED"
        dot = '<span class="vc-dot vc-dot-red vc-dot-pulse"></span>'
    elif status == "NEAR_MISS":
        cls = "vc-alert-nearmiss"
        title = "WARNING: NEAR-MISS RISK"
        dot = '<span class="vc-dot vc-dot-amber vc-dot-pulse"></span>'
    else:
        cls = "vc-alert-safe"
        title = "MONITORING &mdash; NO ACTIVE THREATS"
        dot = '<span class="vc-dot vc-dot-green"></span>'

    slot.markdown(
        f"""
        <div class="vc-alert-banner {cls}">
          <span style="display:inline-flex; align-items:center; gap:9px;">
            {dot}
            <span><strong>{title}</strong> &bull; {html_lib.escape(headline)}</span>
          </span>
          <span class="vc-num" style="font-size:0.82rem; opacity:0.95;">{html_lib.escape(detail)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feed_card_html(event_type: str, event_id: str, t_sec: float, summary: str) -> str:
    """Return compact HTML alert card for the live alert feed."""
    is_acc = event_type == "ACCIDENT"
    cls = "vc-feed-acc" if is_acc else "vc-feed-nm"
    label = "ACCIDENT" if is_acc else "NEAR-MISS"
    dot_cls = "vc-dot-red" if is_acc else "vc-dot-amber"
    return (
        f'<div class="vc-feed-card {cls}">'
        f'<span class="vc-dot {dot_cls}" style="margin-right:6px;"></span>'
        f"<strong>{label}</strong> &bull; <code>{html_lib.escape(event_id)}</code> "
        f'@ <span class="vc-num">{t_sec:.1f}s</span><br/>'
        f'<span style="color:#CBD5E1;">{html_lib.escape(summary)}</span>'
        f"</div>"
    )


def render_incident_card(inc: VivaIncident, expanded: bool = False) -> None:
    """Render a forensic incident evidence card with speeds, fault attribution, and 3-frame strip."""
    is_acc = inc.event_type == "ACCIDENT"
    tag_prefix = "ACCIDENT" if is_acc else "NEAR-MISS"
    fault_snip = f" | Fault: {inc.faulty_party}" if getattr(inc, "faulty_party", "") else ""
    label = (
        f"{'🔴' if is_acc else '🟠'} {tag_prefix} ({inc.severity}) | "
        f"{inc.event_id} | {inc.video_name} @ {inc.video_timestamp_sec:.1f}s | "
        f"{', '.join(inc.involved_objects)}{fault_snip}"
    )

    with st.expander(label, expanded=expanded):
        pill_cls = "vc-pill-red" if is_acc else "vc-pill-amber"
        dot_cls = "vc-dot-red" if is_acc else "vc-dot-amber"
        pills_html = (
            f'<span class="vc-pill {pill_cls}"><span class="vc-dot {dot_cls}"></span>{inc.event_type}</span>'
            f'<span class="vc-pill vc-pill-cyan">{inc.severity}</span>'
            f'<span class="vc-pill vc-pill-slate">Lighting: {html_lib.escape(inc.lighting.upper())}</span>'
        )
        max_spd = float(getattr(inc, "max_impact_speed_kmh", 0.0) or 0.0)
        if max_spd > 0.0:
            pills_html += (
                f'<span class="vc-pill vc-pill-cyan">Max Est. Speed: {max_spd:.1f} km/h</span>'
            )
        st.markdown(pills_html, unsafe_allow_html=True)

        st.write(inc.summary_text)

        # Fault Attribution + Speed Comparison Panel
        faulty_party = getattr(inc, "faulty_party", "")
        fault_conf = getattr(inc, "fault_confidence", "")
        fault_score = int(getattr(inc, "fault_score", 0) or 0)
        fault_reason = getattr(inc, "fault_reason", "")
        fault_disclaimer = getattr(
            inc,
            "fault_disclaimer",
            "Preliminary computer-vision heuristic estimate based on monocular trajectory & speed.",
        )
        speeds_map = getattr(inc, "involved_speeds_kmh", {}) or {}

        if faulty_party or speeds_map:
            panel_cls = "vc-fault-panel" if is_acc else "vc-fault-panel vc-fault-panel-amber"
            speed_chips = "".join(
                f'<span class="vc-speed-chip">{html_lib.escape(obj)}: <strong>{spd:.1f} km/h</strong></span>'
                for obj, spd in speeds_map.items()
            )
            fault_header = (
                f'<span class="vc-pill {"vc-pill-red" if is_acc else "vc-pill-amber"}">'
                f"Likely Faulty Party: {html_lib.escape(faulty_party)}"
                f"</span>"
                f'<span class="vc-pill vc-pill-slate">Confidence: {html_lib.escape(fault_conf or "N/A")} ({fault_score}/100)</span>'
                if faulty_party
                else ""
            )
            reason_html = (
                f'<div style="margin-top:6px; font-size:0.88rem; color:#E2E8F0;">{html_lib.escape(fault_reason)}</div>'
                if fault_reason
                else ""
            )
            speeds_html = (
                f'<div style="margin-top:8px; font-size:0.76rem; color:#94A3B8; text-transform:uppercase;">Est. Pre-Impact Speed (km/h)</div>'
                f'<div class="vc-speed-row">{speed_chips}</div>'
                if speed_chips
                else ""
            )
            disc_html = (
                f'<div style="margin-top:6px; font-size:0.74rem; color:#94A3B8;"><em>{html_lib.escape(fault_disclaimer)}</em></div>'
                if faulty_party
                else ""
            )
            st.markdown(
                f'<div class="{panel_cls}">{fault_header}{reason_html}{speeds_html}{disc_html}</div>',
                unsafe_allow_html=True,
            )

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        ttc_disp = f"{inc.min_ttc_sec:.2f}s" if inc.min_ttc_sec is not None else "N/A"
        m1.metric("Risk Score", f"{inc.risk_score}/100")
        m2.metric("Est. Max Speed", f"{max_spd:.1f} km/h")
        m3.metric("Min TTC", ttc_disp)
        m4.metric("Overlap IoU", f"{inc.overlap_iou:.2f}")
        m5.metric("Speed Drop", f"{inc.speed_drop_pct:.1f}%")
        m6.metric("Video Time", f"{inc.video_timestamp_sec:.2f}s")

        c_pre, c_peak, c_post = st.columns(3)
        for col, slot_key, caption in (
            (c_pre, "pre", "01 Pre-Impact (~-0.5s)"),
            (c_peak, "peak", "02 Peak Trigger Frame"),
            (c_post, "post", "03 Post-Impact (+0.5s)"),
        ):
            shot_path = inc.screenshots.get(slot_key, "")
            with col:
                if shot_path and Path(shot_path).is_file():
                    st.image(shot_path, caption=caption, use_container_width=True)
                else:
                    st.info(f"{caption} pending / unavailable")


def trigger_audio_alert(
    slot: Any,
    event_type: str,
    nonce: str,
    enabled: bool = True,
    now_ts: float | None = None,
    last_played_ts: float | None = None,
    cooldown_sec: float = 3.0,
    bypass_cooldown: bool = False,
) -> float | None:
    """
    Play a zero-dependency Web Audio API alert signal inside a 0px iframe slot.

    Returns the timestamp when audio fired, or last_played_ts if suppressed by cooldown/toggle.
    """
    if not enabled:
        return last_played_ts

    import time

    current_ts = time.monotonic() if now_ts is None else now_ts
    if (
        not bypass_cooldown
        and last_played_ts is not None
        and (current_ts - last_played_ts) < cooldown_sec
    ):
        return last_played_ts

    if event_type == "ACCIDENT":
        # Urgent alternating dual-tone siren (880 Hz <-> 660 Hz, 1.2s burst)
        tone_js = (
            "var seq=[880,660,880,660,880,660];"
            "seq.forEach(function(f,i){playTone(f, i*0.20, 0.19, 'sawtooth', 0.14);});"
        )
    else:
        # Crisp 2-beep amber warning chime (880 Hz)
        tone_js = (
            "playTone(880, 0.00, 0.13, 'triangle', 0.11);"
            "playTone(880, 0.18, 0.14, 'triangle', 0.11);"
        )

    html_snippet = f"""
    <div data-audio-nonce="{html_lib.escape(nonce)}"></div>
    <script>
      (function() {{
        try {{
          var Ctx = window.AudioContext || window.webkitAudioContext;
          if (!Ctx) return;
          var ctx = new Ctx();
          if (ctx.state === 'suspended' && ctx.resume) {{ ctx.resume(); }}
          function playTone(freq, offset, dur, type, vol) {{
            var osc = ctx.createOscillator();
            var gain = ctx.createGain();
            osc.type = type;
            osc.frequency.setValueAtTime(freq, ctx.currentTime + offset);
            gain.gain.setValueAtTime(vol, ctx.currentTime + offset);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + offset + dur);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(ctx.currentTime + offset);
            osc.stop(ctx.currentTime + offset + dur);
          }}
          {tone_js}
        }} catch (e) {{}}
      }})();
    </script>
    """
    with slot:
        components.html(html_snippet, height=0, width=0)
    return current_ts
