"""
VisionCore Portable Viva Edition — Streamlit Dashboard.

Zero-Docker, CPU-only, offline-ready traffic safety & accident detection demo:
- Tab 1: Live Accident Monitor (ONNX CPU streaming + 3-frame evidence + HTML/JSON export)
- Tab 2: Safety Copilot (Offline BM25 Hybrid RAG + strict grounding/abstention + citations)
- Tab 3: Eval Scorecard (Real saved benchmarks + 1-click deterministic live self-test)
"""

from __future__ import annotations

import html as html_lib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import streamlit as st
import streamlit.components.v1 as components
from visioncore.viva.onnx_detector import ONNXYOLODetector
from visioncore.viva.overlay import render_overlay_frame
from visioncore.viva.risk_engine import EvidenceRingBuffer, RiskEngine, resolve_preset
from visioncore.viva.store_and_rag import (
    VivaIncident,
    VivaIncidentStore,
    VivaSafetyCopilot,
    generate_html_report,
    run_viva_self_test,
)

# ==============================================================================
# PAGE CONFIG & DARK-MODE STYLING
# ==============================================================================

st.set_page_config(
    page_title="VisionCore Portable Viva",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  :root {
    --vc-bg: #0b111e;
    --vc-panel: #121b2d;
    --vc-border: #24324c;
    --vc-text: #eef3fb;
    --vc-muted: #93a4bf;
  }
  .stApp {
    background-color: var(--vc-bg);
    color: var(--vc-text);
  }
  section[data-testid="stSidebar"] {
    background-color: #0e1626;
    border-right: 1px solid var(--vc-border);
  }
  .vc-hero {
    background: linear-gradient(135deg, #132038 0%, #0f172a 100%);
    border: 1px solid var(--vc-border);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 16px;
  }
  .vc-hero h1 {
    margin: 0;
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .vc-hero p {
    margin: 4px 0 0 0;
    color: var(--vc-muted);
    font-size: 0.92rem;
  }
  .vc-status-card {
    border-radius: 12px;
    padding: 14px 16px;
    border: 1px solid var(--vc-border);
    margin-bottom: 10px;
  }
  .vc-status-safe {
    background: rgba(34, 197, 94, 0.12);
    border-color: rgba(34, 197, 94, 0.45);
  }
  .vc-status-nearmiss {
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.55);
  }
  .vc-status-accident {
    background: rgba(239, 68, 68, 0.18);
    border-color: rgba(239, 68, 68, 0.75);
  }
  .vc-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    margin-right: 6px;
  }
  .vc-pill-green { background: rgba(34,197,94,0.18); color: #86efac; border: 1px solid #22c55e; }
  .vc-pill-amber { background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid #f59e0b; }
  .vc-pill-red   { background: rgba(239,68,68,0.22); color: #fca5a5; border: 1px solid #ef4444; }
  .vc-pill-cyan  { background: rgba(56,189,248,0.16); color: #7dd3fc; border: 1px solid #38bdf8; }
  .vc-metric-box {
    background: var(--vc-panel);
    border: 1px solid var(--vc-border);
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 8px;
  }
  .vc-metric-box small {
    color: var(--vc-muted);
    font-size: 0.75rem;
    text-transform: uppercase;
    display: block;
  }
  .vc-metric-box strong {
    font-size: 1.25rem;
    color: var(--vc-text);
  }
  @keyframes vcPulseRed {
    from { box-shadow: 0 0 8px rgba(239, 68, 68, 0.45); border-color: rgba(239, 68, 68, 0.9); }
    to   { box-shadow: 0 0 22px rgba(239, 68, 68, 0.95); border-color: #ff6b6b; }
  }
  .vc-alert-banner {
    border-radius: 12px;
    padding: 12px 18px;
    margin-bottom: 12px;
    font-weight: 600;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    border: 1px solid var(--vc-border);
  }
  .vc-alert-safe {
    background: rgba(34, 197, 94, 0.10);
    border-color: rgba(34, 197, 94, 0.40);
    color: #bbf7d0;
  }
  .vc-alert-nearmiss {
    background: rgba(245, 158, 11, 0.18);
    border: 2px solid #f59e0b;
    color: #fef08a;
  }
  .vc-alert-accident {
    background: rgba(239, 68, 68, 0.25);
    border: 2px solid #ef4444;
    color: #fee2e2;
    animation: vcPulseRed 0.65s infinite alternate;
  }
  .vc-feed-card {
    border-radius: 9px;
    padding: 8px 10px;
    margin-bottom: 7px;
    font-size: 0.82rem;
    line-height: 1.35;
    border-left: 4px solid transparent;
    background: #0e1627;
  }
  .vc-feed-acc { border-left-color: #ef4444; background: rgba(239, 68, 68, 0.12); }
  .vc-feed-nm  { border-left-color: #f59e0b; background: rgba(245, 158, 11, 0.11); }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "yolov8n.onnx"
DEMO_VIDEOS_DIR = BASE_DIR / "demo_videos"
UPLOAD_DIR = BASE_DIR / "artifacts" / "viva_uploads"
EVIDENCE_DIR = BASE_DIR / "artifacts" / "viva_evidence"
DB_PATH = BASE_DIR / "artifacts" / "viva_incidents.db"
JSON_PATH = BASE_DIR / "artifacts" / "viva_incidents.json"
SELF_TEST_CACHE_PATH = BASE_DIR / "artifacts" / "viva_self_test.json"


def get_store() -> VivaIncidentStore:
    return VivaIncidentStore(db_path=DB_PATH, json_path=JSON_PATH)


def list_demo_videos() -> list[Path]:
    if not DEMO_VIDEOS_DIR.is_dir():
        return []
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return sorted(p for p in DEMO_VIDEOS_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts)


def _save_uploaded_video(uploaded_file: Any) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    dest = UPLOAD_DIR / safe_name
    data = uploaded_file.getvalue()
    if not dest.exists() or dest.stat().st_size != len(data):
        dest.write_bytes(data)
    return dest


def _status_html(status: str, risk_score: int, lighting: str) -> str:
    if status == "ACCIDENT":
        cls = "vc-status-accident"
        pill = '<span class="vc-pill vc-pill-red">ACCIDENT DETECTED</span>'
    elif status == "NEAR_MISS":
        cls = "vc-status-nearmiss"
        pill = '<span class="vc-pill vc-pill-amber">NEAR-MISS RISK</span>'
    else:
        cls = "vc-status-safe"
        pill = '<span class="vc-pill vc-pill-green">SAFE</span>'
    return (
        f'<div class="vc-status-card {cls}">'
        f"{pill}"
        f'<div style="margin-top:8px; font-size:0.9rem;">'
        f"Risk Score: <strong>{risk_score}/100</strong> &bull; Lighting: <strong>{lighting.upper()}</strong>"
        f"</div></div>"
    )


def _metric_html(label: str, value: str) -> str:
    return f'<div class="vc-metric-box"><small>{label}</small><strong>{value}</strong></div>'


def _alert_banner_html(
    status: str,
    headline: str,
    detail: str,
) -> str:
    if status == "ACCIDENT":
        cls = "vc-alert-accident"
        badge = "🚨 ACCIDENT DETECTED"
    elif status == "NEAR_MISS":
        cls = "vc-alert-nearmiss"
        badge = "⚠️ COLLISION IMMINENT / NEAR-MISS"
    else:
        cls = "vc-alert-safe"
        badge = "🟢 ROADWAY CLEAR"
    return (
        f'<div class="vc-alert-banner {cls}">'
        f"<span><strong>{badge}</strong> &mdash; {html_lib.escape(headline)}</span>"
        f'<span style="font-size:0.85rem; opacity:0.9;">{html_lib.escape(detail)}</span>'
        f"</div>"
    )


def _feed_card_html(event_type: str, event_id: str, t_sec: float, summary: str) -> str:
    is_acc = event_type == "ACCIDENT"
    cls = "vc-feed-acc" if is_acc else "vc-feed-nm"
    icon = "🚨 ACCIDENT" if is_acc else "⚠️ NEAR-MISS"
    return (
        f'<div class="vc-feed-card {cls}">'
        f"<strong>{icon}</strong> &bull; <code>{html_lib.escape(event_id)}</code> "
        f"@ <strong>{t_sec:.1f}s</strong><br/>"
        f'<span style="color:#cbd5e1;">{html_lib.escape(summary)}</span>'
        f"</div>"
    )


def _emit_audio_chime(slot: Any, event_type: str, nonce: str) -> None:
    """Trigger a lightweight offline Web Audio API alert chime in the user's browser."""
    if event_type == "ACCIDENT":
        script = (
            "playBeep(880, 0.00, 0.16, 'sawtooth', 0.12);"
            "playBeep(660, 0.18, 0.16, 'sawtooth', 0.12);"
            "playBeep(880, 0.36, 0.22, 'sawtooth', 0.14);"
        )
    else:
        script = (
            "playBeep(587, 0.00, 0.12, 'triangle', 0.10);"
            "playBeep(784, 0.14, 0.14, 'triangle', 0.10);"
        )
    html_snippet = f"""
    <div data-alert-nonce="{html_lib.escape(nonce)}"></div>
    <script>
      (function() {{
        try {{
          var Ctx = window.AudioContext || window.webkitAudioContext;
          if (!Ctx) return;
          var ctx = new Ctx();
          function playBeep(freq, offset, dur, type, vol) {{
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
          {script}
        }} catch (e) {{}}
      }})();
    </script>
    """
    with slot:
        components.html(html_snippet, height=0, width=0)


def _render_incident_card(inc: VivaIncident, expanded: bool = False) -> None:
    is_acc = inc.event_type == "ACCIDENT"
    icon = "🔴" if is_acc else "🟠"
    label = (
        f"{icon} {inc.event_type.replace('_', '-')} ({inc.severity}) | "
        f"{inc.event_id} | {inc.video_name} @ {inc.video_timestamp_sec:.1f}s | "
        f"{', '.join(inc.involved_objects)}"
    )
    with st.expander(label, expanded=expanded):
        pill_cls = "vc-pill-red" if is_acc else "vc-pill-amber"
        st.markdown(
            f'<span class="vc-pill {pill_cls}">{inc.event_type}</span>'
            f'<span class="vc-pill vc-pill-cyan">{inc.severity}</span>'
            f'<span class="vc-pill vc-pill-cyan">Lighting: {inc.lighting.upper()}</span>',
            unsafe_allow_html=True,
        )
        st.write(inc.summary_text)

        m1, m2, m3, m4, m5 = st.columns(5)
        ttc_disp = f"{inc.min_ttc_sec:.2f}s" if inc.min_ttc_sec is not None else "N/A"
        m1.metric("Risk Score", f"{inc.risk_score}/100")
        m2.metric("Min TTC", ttc_disp)
        m3.metric("Overlap IoU", f"{inc.overlap_iou:.2f}")
        m4.metric("Speed Drop", f"{inc.speed_drop_pct:.1f}%")
        m5.metric("Video Time", f"{inc.video_timestamp_sec:.2f}s")

        # 3-frame evidence strip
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


# ==============================================================================
# TAB 1: LIVE ACCIDENT MONITOR
# ==============================================================================


def _ordinal(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def render_live_monitor(
    store: VivaIncidentStore,
    sidebar_acc_slot: Any = None,
    sidebar_nm_slot: Any = None,
) -> None:
    st.subheader("🎥 Live Accident & Near-Miss Monitor")
    st.caption(
        "Pure CPU ONNX YOLOv8n inference with persistent tracking, two-tier safety physics, "
        "and 30-frame ring-buffer screenshot capture."
    )

    if not MODEL_PATH.is_file():
        st.error(
            f"Missing ONNX model at `{MODEL_PATH}`. Run `python scripts/prepare_viva_model.py` "
            "on a setup machine and copy `models/yolov8n.onnx` here."
        )
        return

    demo_files = list_demo_videos()
    src_col1, src_col2 = st.columns([1.2, 2.0])

    selected_video_path: Path | None = None
    with src_col1:
        source_mode = st.radio(
            "Video Source",
            ["Pre-bundled Demo Clip", "Upload Video (.mp4/.avi/.mov)"]
            if demo_files
            else ["Upload Video (.mp4/.avi/.mov)"],
            horizontal=True,
        )

    with src_col2:
        if source_mode == "Pre-bundled Demo Clip" and demo_files:
            chosen = st.selectbox(
                "Select clip from demo_videos/",
                demo_files,
                format_func=lambda p: p.name,
            )
            selected_video_path = chosen
        else:
            uploaded = st.file_uploader(
                "Upload traffic / dashcam / CCTV clip",
                type=["mp4", "avi", "mov", "mkv"],
                help="Processed completely locally on CPU — no external server required.",
            )
            if uploaded is not None:
                selected_video_path = _save_uploaded_video(uploaded)

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.4, 1.4, 0.8, 0.8])
    with ctrl1:
        sensitivity = st.select_slider(
            "Sensitivity Preset",
            options=["Strict", "Balanced", "High Sensitivity"],
            value="Balanced",
            help="Tunes detector confidence, TTC horizon, IoU overlap, and deceleration thresholds live.",
        )
    with ctrl2:
        frame_skip = st.select_slider(
            "Frame Skip (CPU Speed)",
            options=[1, 2, 3],
            value=2,
            format_func=lambda n: (
                "1 (All frames)" if n == 1 else f"{n} (Every {_ordinal(n)} frame)"
            ),
            help="Increase frame skip for smoother playback on slower CPU laptops.",
        )
    with ctrl3:
        st.write("")
        st.write("")
        start_clicked = st.button(
            "▶ Start Demo",
            type="primary",
            disabled=selected_video_path is None,
            use_container_width=True,
        )
    with ctrl4:
        st.write("")
        st.write("")
        stop_clicked = st.button("⏹ Stop", use_container_width=True)

    if stop_clicked:
        st.session_state["viva_last_run_summary"] = "Stream stopped by user."

    enable_alerts = st.checkbox(
        "🔔 Live Popups & Audio Alert Chime (on Accident or Near-Miss)",
        value=True,
        help="Triggers prominent alert banners, toast notifications, and browser audio chimes when collisions or near-misses occur.",
    )

    alert_banner_slot = st.empty()
    audio_alert_slot = st.empty()

    # Streaming Layout
    canvas_col, metrics_col = st.columns([2.2, 1.0])
    with canvas_col:
        video_slot = st.empty()
        progress_slot = st.empty()
    with metrics_col:
        status_slot = st.empty()
        m_row1_a, m_row1_b = st.columns(2)
        fps_slot = m_row1_a.empty()
        nm_slot = m_row1_b.empty()
        m_row2_a, m_row2_b = st.columns(2)
        acc_slot = m_row2_a.empty()
        vru_slot = m_row2_b.empty()
        live_feed_slot = st.empty()

    if not start_clicked:
        if "viva_last_frame_rgb" in st.session_state:
            video_slot.image(st.session_state["viva_last_frame_rgb"], use_container_width=True)
        elif selected_video_path is not None and selected_video_path.is_file():
            cap_preview = cv2.VideoCapture(str(selected_video_path))
            ok, first_frame = cap_preview.read()
            cap_preview.release()
            if ok:
                video_slot.image(
                    cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB),
                    caption=f"Ready: {selected_video_path.name} — Click 'Start Demo'",
                    use_container_width=True,
                )
        else:
            video_slot.info(
                "Select a demo clip or upload a traffic video, then click **Start Demo**."
            )

        summary_msg = st.session_state.get("viva_last_run_summary")
        if summary_msg:
            progress_slot.success(summary_msg)

        status_slot.markdown(_status_html("SAFE", 0, "day"), unsafe_allow_html=True)
        fps_slot.markdown(_metric_html("Stream FPS", "—"), unsafe_allow_html=True)
        nm_slot.markdown(_metric_html("Clip Near-Misses", "0"), unsafe_allow_html=True)
        acc_slot.markdown(_metric_html("Clip Accidents", "0"), unsafe_allow_html=True)
        vru_slot.markdown(_metric_html("Active VRUs / Veh", "0 / 0"), unsafe_allow_html=True)
        saved_alerts = st.session_state.get("viva_last_alerts", [])
        if saved_alerts:
            last_status, last_head, last_detail = st.session_state.get(
                "viva_last_banner",
                ("SAFE", "Monitoring idle", "Ready for next clip"),
            )
            alert_banner_slot.markdown(
                _alert_banner_html(last_status, last_head, last_detail),
                unsafe_allow_html=True,
            )
            live_feed_slot.markdown(
                "**Recent Alerts:**\n" + "".join(saved_alerts[:4]),
                unsafe_allow_html=True,
            )
        else:
            alert_banner_slot.markdown(
                _alert_banner_html(
                    "SAFE",
                    "Ready to monitor traffic stream",
                    "Alerts trigger automatically on collision or TTC < 1.5s",
                ),
                unsafe_allow_html=True,
            )
    else:
        assert selected_video_path is not None
        preset = resolve_preset(sensitivity)
        detector = ONNXYOLODetector(model_path=MODEL_PATH, conf_threshold=preset.conf_threshold)

        cap = cv2.VideoCapture(str(selected_video_path))
        if not cap.isOpened():
            st.error(f"Could not open video file: {selected_video_path}")
            return

        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not source_fps or source_fps <= 1.0 or source_fps > 120.0:
            source_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        risk_engine = RiskEngine(preset_name=sensitivity, fps=source_fps)
        evidence_buf = EvidenceRingBuffer(evidence_root=EVIDENCE_DIR, maxlen=30)

        clip_nm_count = 0
        clip_acc_count = 0
        recent_alerts: list[str] = []
        processed_count = 0
        frame_idx = 0
        t_start = time.perf_counter()

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if frame_idx % int(frame_skip) != 0:
                    frame_idx += 1
                    continue

                if processed_count == 0:
                    detector.warmup(frame_bgr.shape[:2])

                video_t = frame_idx / source_fps
                fd = detector.predict(
                    frame_bgr,
                    frame_idx=frame_idx,
                    timestamp_sec=video_t,
                    conf_threshold=preset.conf_threshold,
                )
                assessment = risk_engine.process_frame(frame_bgr, fd)

                processed_count += 1
                elapsed = max(time.perf_counter() - t_start, 1e-4)
                stream_fps = processed_count / elapsed

                annotated = render_overlay_frame(frame_bgr, assessment, fps_display=stream_fps)
                captured = evidence_buf.record_and_capture(
                    frame_idx=frame_idx,
                    timestamp_sec=video_t,
                    annotated_bgr=annotated,
                    assessment=assessment,
                    on_post_saved=store.update_post_screenshot,
                )

                for trig in assessment.triggered_incidents:
                    shots = captured.get(trig.event_id, {"pre": "", "peak": "", "post": ""})
                    incident = VivaIncident(
                        event_id=trig.event_id,
                        video_name=selected_video_path.name,
                        event_type=trig.event_type,
                        severity=trig.severity,
                        video_timestamp_sec=trig.video_timestamp_sec,
                        involved_objects=trig.involved_objects,
                        min_ttc_sec=trig.min_ttc_sec,
                        overlap_iou=trig.overlap_iou,
                        speed_drop_pct=trig.speed_drop_pct,
                        risk_score=trig.risk_score,
                        lighting=trig.lighting,
                        summary_text=trig.summary_text,
                        screenshots=shots,
                    )
                    store.upsert_incident(incident)
                    if sidebar_acc_slot is not None and sidebar_nm_slot is not None:
                        all_inc = store.list_incidents()
                        sidebar_acc_slot.metric(
                            "Accidents",
                            sum(1 for i in all_inc if i.event_type == "ACCIDENT"),
                        )
                        sidebar_nm_slot.metric(
                            "Near-Misses",
                            sum(1 for i in all_inc if i.event_type == "NEAR_MISS"),
                        )
                    if trig.event_type == "ACCIDENT":
                        clip_acc_count += 1
                        recent_alerts.insert(
                            0,
                            _feed_card_html(
                                trig.event_type, trig.event_id, video_t, trig.summary_text
                            ),
                        )
                        if enable_alerts:
                            st.toast(
                                f"ACCIDENT DETECTED ({video_t:.1f}s): {', '.join(trig.involved_objects)}",
                                icon="🚨",
                            )
                            _emit_audio_chime(audio_alert_slot, "ACCIDENT", trig.event_id)
                    else:
                        clip_nm_count += 1
                        recent_alerts.insert(
                            0,
                            _feed_card_html(
                                trig.event_type, trig.event_id, video_t, trig.summary_text
                            ),
                        )
                        if enable_alerts:
                            ttc_msg = (
                                f" | TTC {trig.min_ttc_sec:.2f}s"
                                if trig.min_ttc_sec is not None
                                else ""
                            )
                            st.toast(
                                f"NEAR-MISS RISK ({video_t:.1f}s): {', '.join(trig.involved_objects)}{ttc_msg}",
                                icon="⚠️",
                            )
                            _emit_audio_chime(audio_alert_slot, "NEAR_MISS", trig.event_id)

                if assessment.status == "ACCIDENT" and assessment.accidents:
                    a0 = assessment.accidents[0]
                    b_head = f"{', '.join(a0.involved_objects)} collided!"
                    b_det = f"IoU {a0.overlap_iou:.2f} | Speed drop {a0.speed_drop_pct:.0f}% | Risk {assessment.risk_score}/100"
                elif assessment.status == "NEAR_MISS" and assessment.near_misses:
                    nm0 = assessment.near_misses[0]
                    ttc_s = f"{nm0.min_ttc_sec:.2f}s" if nm0.min_ttc_sec is not None else "N/A"
                    b_head = f"{', '.join(nm0.involved_objects)} closing fast!"
                    b_det = f"Est. TTC {ttc_s} | Risk {assessment.risk_score}/100"
                else:
                    b_head = f"Monitoring {selected_video_path.name} ({video_t:.1f}s)"
                    b_det = f"VRUs: {assessment.vru_count} | Vehicles: {assessment.vehicle_count} | Risk {assessment.risk_score}/100"

                alert_banner_slot.markdown(
                    _alert_banner_html(assessment.status, b_head, b_det),
                    unsafe_allow_html=True,
                )
                st.session_state["viva_last_banner"] = (assessment.status, b_head, b_det)
                st.session_state["viva_last_alerts"] = list(recent_alerts[:6])

                rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.session_state["viva_last_frame_rgb"] = rgb_frame
                video_slot.image(rgb_frame, use_container_width=True)

                if total_frames > 0:
                    pct = min(1.0, (frame_idx + 1) / float(total_frames))
                    progress_slot.progress(
                        pct,
                        text=f"Processing {selected_video_path.name}: {frame_idx + 1}/{total_frames} frames ({video_t:.1f}s)",
                    )

                status_slot.markdown(
                    _status_html(assessment.status, assessment.risk_score, assessment.lighting),
                    unsafe_allow_html=True,
                )
                fps_slot.markdown(
                    _metric_html("Stream FPS", f"{stream_fps:.1f}"), unsafe_allow_html=True
                )
                nm_slot.markdown(
                    _metric_html("Clip Near-Misses", str(clip_nm_count)), unsafe_allow_html=True
                )
                acc_slot.markdown(
                    _metric_html("Clip Accidents", str(clip_acc_count)), unsafe_allow_html=True
                )
                vru_slot.markdown(
                    _metric_html(
                        "VRUs / Vehicles", f"{assessment.vru_count} / {assessment.vehicle_count}"
                    ),
                    unsafe_allow_html=True,
                )

                if recent_alerts:
                    live_feed_slot.markdown(
                        "**Live Alert Feed:**\n" + "".join(recent_alerts[:4]),
                        unsafe_allow_html=True,
                    )

                frame_idx += 1

            st.session_state["viva_last_run_summary"] = (
                f"Completed {selected_video_path.name}: {processed_count} frames analyzed | "
                f"{clip_nm_count} near-miss(es), {clip_acc_count} accident(s) logged."
            )
            progress_slot.success(st.session_state["viva_last_run_summary"])
        finally:
            cap.release()
            evidence_buf.flush_pending(on_post_saved=store.update_post_screenshot)

    # Incident Timeline + Downloads below player
    st.divider()
    incidents = store.list_incidents()

    dl_head, dl_btn1, dl_btn2 = st.columns([2.2, 1.0, 1.0])
    with dl_head:
        st.subheader(f"📋 Incident Evidence Timeline ({len(incidents)} logged)")
    with dl_btn1:
        html_report = generate_html_report(incidents)
        st.download_button(
            "📄 Download HTML Evidence Report",
            data=html_report.encode("utf-8"),
            file_name="visioncore_viva_evidence_report.html",
            mime="text/html",
            use_container_width=True,
        )
    with dl_btn2:
        st.download_button(
            "📦 Download JSON Log",
            data=store.export_json_text().encode("utf-8"),
            file_name="viva_incidents.json",
            mime="application/json",
            use_container_width=True,
        )

    if not incidents:
        st.info("No incidents logged yet. Start a demo clip or upload a video above.")
    else:
        for idx, inc in enumerate(incidents):
            _render_incident_card(inc, expanded=(idx == 0))


# ==============================================================================
# TAB 2: SAFETY COPILOT (CITED RAG)
# ==============================================================================


def render_safety_copilot(
    store: VivaIncidentStore,
    api_key: str,
    base_url: str,
    model_name: str,
) -> None:
    st.subheader("🤖 Safety Copilot (Cited Offline Hybrid RAG)")
    st.caption(
        "Metadata-filtered + BM25-ranked retrieval over SQLite incidents with strict grounding and abstention."
    )

    sample_prompts = [
        "Summarize all accidents detected",
        "Show critical pedestrian near-misses",
        "List high-risk vehicle interactions",
        "Any snowstorm truck crashes?",
    ]

    st.markdown("**Quick Prompts:**")
    p_cols = st.columns(len(sample_prompts))
    chosen_prompt: str | None = None
    for col, prompt_text in zip(p_cols, sample_prompts, strict=False):
        if col.button(prompt_text, use_container_width=True):
            chosen_prompt = prompt_text

    with st.form("copilot_query_form", clear_on_submit=False):
        q_col, btn_col = st.columns([4.5, 1.0])
        user_query = q_col.text_input(
            "Ask a safety question about logged footage",
            value=chosen_prompt or st.session_state.get("copilot_query_input", ""),
            placeholder="e.g., Summarize all accidents detected or Show pedestrian near-misses at dusk",
        )
        submitted = btn_col.form_submit_button(
            "Ask Copilot", type="primary", use_container_width=True
        )

    active_query = chosen_prompt or (user_query.strip() if submitted else None)
    if active_query:
        st.session_state["copilot_query_input"] = active_query
        copilot = VivaSafetyCopilot(store)
        response = copilot.ask(
            query=active_query,
            top_k=5,
            api_key=api_key,
            base_url=base_url,
            model=model_name,
        )
        st.session_state["copilot_last_response"] = response

    resp = st.session_state.get("copilot_last_response")
    if resp is None:
        st.info("Click a sample prompt above or ask a question about the logged incidents.")
        return

    # Badges & Latency
    b1, b2, b3 = st.columns([1.2, 1.2, 2.0])
    if resp.abstained:
        b1.markdown(
            '<span class="vc-pill vc-pill-amber">ABSTAINED: TRUE</span>', unsafe_allow_html=True
        )
    else:
        b1.markdown(
            '<span class="vc-pill vc-pill-green">GROUNDED • ABSTAINED: FALSE</span>',
            unsafe_allow_html=True,
        )
    b2.caption(f"Retrieval Latency: **{resp.latency_ms:.2f} ms** | Mode: `{resp.mode}`")
    b3.caption(f"Parsed Filters: `{json.dumps(resp.parsed_filters)}`")

    if resp.abstained:
        st.warning(f"⚠️ **Abstained:** {resp.answer}")
    else:
        st.markdown(resp.answer)

    if resp.cited_incidents:
        st.divider()
        st.markdown(f"**Cited Evidence Screenshots ({len(resp.cited_incidents)}):**")
        for inc in resp.cited_incidents:
            _render_incident_card(inc, expanded=True)


# ==============================================================================
# TAB 3: EVAL SCORECARD
# ==============================================================================


def _load_saved_eval_files() -> list[tuple[str, Any]]:
    artifacts_dir = BASE_DIR / "artifacts"
    if not artifacts_dir.is_dir():
        return []
    found: list[tuple[str, Any]] = []
    for p in sorted(artifacts_dir.glob("eval_*.json")):
        try:
            found.append((p.name, json.loads(p.read_text(encoding="utf-8"))))
        except Exception:
            continue
    return found


def render_eval_scorecard() -> None:
    st.subheader("📊 Eval Scorecard & Deterministic Self-Test")
    st.caption(
        "Loads saved benchmark artifacts if present, or runs a fast 1-click CPU ONNX + "
        "15-query Golden RAG/Citation/Abstention check against isolated SQLite."
    )

    saved_benchmarks = _load_saved_eval_files()
    if saved_benchmarks:
        st.markdown("### Saved Benchmark Artifacts")
        for fname, payload in saved_benchmarks:
            with st.expander(f"📁 {fname}", expanded=False):
                st.json(payload)
        st.divider()

    run_btn = st.button("🚀 Run Live Deterministic Self-Test", type="primary")
    if run_btn:
        if not MODEL_PATH.is_file():
            st.error(f"Cannot run ONNX self-test: `{MODEL_PATH}` not found.")
        else:
            with st.spinner(
                "Benchmarking ONNX CPU latency and 15 golden RAG/abstention queries..."
            ):
                result = run_viva_self_test(onnx_model_path=MODEL_PATH, onnx_runs=15)
                st.session_state["viva_eval_result"] = result
                SELF_TEST_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                SELF_TEST_CACHE_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    eval_res = st.session_state.get("viva_eval_result")
    if eval_res is None and SELF_TEST_CACHE_PATH.is_file():
        try:
            eval_res = json.loads(SELF_TEST_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            eval_res = None

    if eval_res is None:
        st.info(
            "Click **Run Live Deterministic Self-Test** above to benchmark ONNX CPU speed and RAG regression gates."
        )
        return

    cv = eval_res["cv"]
    rag = eval_res["rag"]
    gates = eval_res["gates"]

    if eval_res.get("all_passed"):
        st.success(
            f"✅ All {len(gates)} regression gates PASSED (ran at {eval_res['timestamp_utc']})"
        )
    else:
        st.error("⚠️ One or more regression gates FAILED")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("ONNX CPU FPS", f"{cv['fps']:.1f}")
    k2.metric("ONNX p95 Latency", f"{cv['p95_ms']:.1f} ms")
    k3.metric("RAG Recall@5", f"{rag['recall_at_5']:.3f}")
    k4.metric("Citation Precision", f"{rag['citation_precision']:.3f}")
    k5.metric("Abstention Accuracy", f"{rag['abstention_accuracy']:.3f}")

    st.markdown("### Regression Gates")
    gate_rows = [
        {
            "Gate": g["gate"],
            "Measured Value": g["value"],
            "Status": "✅ PASS" if g["passed"] else "❌ FAIL",
        }
        for g in gates
    ]
    st.dataframe(gate_rows, use_container_width=True, hide_index=True)

    with st.expander("📋 15-Query Golden Retrieval & Abstention Breakdown", expanded=False):
        case_rows = [
            {
                "ID": c["id"],
                "Type": c["type"],
                "Query": c["query"],
                "Abstained": c["abstained"],
                "Cited": c["cited_count"],
                "Latency (ms)": c["latency_ms"],
                "Result": "✅ PASS" if c["passed"] else "❌ FAIL",
            }
            for c in rag["cases"]
        ]
        st.dataframe(case_rows, use_container_width=True, hide_index=True)


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================


def main() -> None:
    store = get_store()

    with st.sidebar:
        st.title("🚦 VisionCore Viva")
        st.caption("Portable CPU Edition • Zero Docker • Zero PyTorch")

        if MODEL_PATH.is_file():
            size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
            st.success(f"ONNX Ready ({size_mb:.1f} MB, CPU)")
        else:
            st.error("Missing models/yolov8n.onnx")

        st.divider()
        st.markdown("**Optional LLM Enhancement**")
        api_key = st.text_input(
            "OpenAI-Compatible API Key",
            type="password",
            placeholder="Leave empty for 100% offline RAG",
        )
        with st.expander("API Endpoint Settings", expanded=False):
            base_url = st.text_input("Base URL", value="https://api.openai.com/v1")
            model_name = st.text_input("Model", value="gpt-4o-mini")

        if api_key.strip():
            st.info("Copilot Mode: LLM + Citation Verifier")
        else:
            st.caption("Copilot Mode: 100% Offline Deterministic BM25")

        st.divider()
        incidents = store.list_incidents()
        acc_total = sum(1 for i in incidents if i.event_type == "ACCIDENT")
        nm_total = sum(1 for i in incidents if i.event_type == "NEAR_MISS")
        c1, c2 = st.columns(2)
        sidebar_acc_slot = c1.empty()
        sidebar_nm_slot = c2.empty()
        sidebar_acc_slot.metric("Accidents", acc_total)
        sidebar_nm_slot.metric("Near-Misses", nm_total)

        if st.button("🗑️ Clear Logged Incidents", use_container_width=True):
            store.clear_incidents()
            if EVIDENCE_DIR.is_dir():
                shutil.rmtree(EVIDENCE_DIR, ignore_errors=True)
                EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
            st.session_state.pop("copilot_last_response", None)
            st.session_state.pop("viva_last_run_summary", None)
            st.session_state.pop("viva_last_alerts", None)
            st.session_state.pop("viva_last_banner", None)
            st.session_state.pop("viva_last_frame_rgb", None)
            st.rerun()

    st.markdown(
        """
        <div class="vc-hero">
          <h1>VisionCore Portable Viva — Real-Time Accident & Near-Miss Safety Monitor</h1>
          <p>CPU-only YOLOv8n ONNX • Two-Tier Collision Physics • 3-Frame Ring-Buffer Evidence • Offline Cited RAG • Zero Docker</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🎥 Live Accident Monitor",
            "🤖 Safety Copilot (Cited RAG)",
            "📊 Eval Scorecard",
        ]
    )

    with tab1:
        render_live_monitor(
            store,
            sidebar_acc_slot=sidebar_acc_slot,
            sidebar_nm_slot=sidebar_nm_slot,
        )
    with tab2:
        render_safety_copilot(store, api_key=api_key, base_url=base_url, model_name=model_name)
    with tab3:
        render_eval_scorecard()


if __name__ == "__main__":
    main()
