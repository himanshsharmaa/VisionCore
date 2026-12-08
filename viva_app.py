"""
VisionCore Optical Traffic Telemetry & Safety Monitor.

Standalone CPU-only traffic safety and accident analysis workstation:
- Tab 1 (01 LIVE MONITOR): ONNX CPU detection, speed estimation, fault attribution,
  docked alert ribbon, 4-card telemetry rail, and 3-frame evidence timeline
- Tab 2 (02 SAFETY COPILOT): Offline BM25 Hybrid RAG with strict grounding & abstention
- Tab 3 (03 EVAL SCORECARD): Latency/retrieval Bento summary and Altair regression gate charts
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import altair as alt
import cv2
import streamlit as st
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
from visioncore.viva.theme import (
    inject_optical_theme,
    render_alert_ribbon,
    render_command_header,
    render_feed_card_html,
    render_forensic_incident_card,
    render_telemetry_rail,
    sync_audio_mute_state,
    trigger_audio_alert,
)

# ==============================================================================
# PAGE CONFIG & OPTICAL TELEMETRY DESIGN SYSTEM
# ==============================================================================

st.set_page_config(
    page_title="VisionCore - Optical Traffic Telemetry",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_optical_theme()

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


def _ordinal(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def _toggle_audio_mute() -> None:
    new_muted = not bool(st.session_state.get("viva_audio_muted", False))
    st.session_state["viva_audio_muted"] = new_muted
    st.session_state["viva_mute_sync_pending"] = True


def _build_ribbon_text(
    status: str,
    video_name: str,
    video_t: float,
    vru_count: int,
    vehicle_count: int,
    risk_score: int,
    accidents: Any,
    near_misses: Any,
    fault_obj: Any,
) -> tuple[str, str, str | None, float | None]:
    if status == "ACCIDENT" and accidents:
        a0 = accidents[0]
        fault_p = fault_obj.faulty_party if fault_obj is not None else None
        msg = f"{', '.join(a0.involved_objects)} collision"
        detail = f"IoU {a0.overlap_iou:.2f} | Drop {a0.speed_drop_pct:.0f}%"
        return msg, detail, fault_p, float(getattr(a0, "max_speed_kmh", 0.0) or 0.0)
    if status == "NEAR_MISS" and near_misses:
        nm0 = near_misses[0]
        ttc_s = f"{nm0.min_ttc_sec:.2f}s" if nm0.min_ttc_sec is not None else "N/A"
        msg = f"{', '.join(nm0.involved_objects)} - TTC {ttc_s}"
        detail = f"Risk {risk_score}/100"
        return msg, detail, None, None
    msg = f"{video_name} (T+{video_t:.1f}s)"
    detail = f"VRU {vru_count} | VEH {vehicle_count}"
    return msg, detail, None, None


# ==============================================================================
# TAB 1: 01 LIVE MONITOR
# ==============================================================================


def render_live_monitor(
    store: VivaIncidentStore,
    sensitivity: str = "Balanced",
    frame_skip: int = 2,
    audio_enabled: bool = True,
    manual_px_per_meter: float | None = None,
    audio_slot: Any = None,
    sidebar_acc_slot: Any = None,
    sidebar_nm_slot: Any = None,
) -> None:
    if not MODEL_PATH.is_file():
        st.error(
            f"Missing ONNX model at `{MODEL_PATH}`. Run `python scripts/prepare_viva_model.py` "
            "and place `models/yolov8n.onnx` in the workspace."
        )
        return

    demo_files = list_demo_videos()
    source_options = ["Demo Clips", "Upload Video"] if demo_files else ["Upload Video"]
    is_muted = bool(st.session_state.get("viva_audio_muted", False)) or (not bool(audio_enabled))

    # Compact source strip directly above the optical viewport
    src_col, clip_col, start_col, stop_col, mute_col = st.columns(
        [1.10, 2.00, 0.70, 0.70, 0.85], vertical_alignment="bottom"
    )
    with src_col:
        chosen_src = st.segmented_control(
            "Video source",
            options=source_options,
            default=source_options[0],
            key="viva_video_source_mode",
        )
        source_mode = chosen_src or source_options[0]

    selected_video_path: Path | None = None
    with clip_col:
        if source_mode == "Demo Clips" and demo_files:
            selected_video_path = st.selectbox(
                "Select demo clip",
                demo_files,
                format_func=lambda p: p.name,
                key="viva_demo_clip_select",
            )
        else:
            uploaded = st.file_uploader(
                "Upload traffic clip (.mp4, .avi, .mov, .mkv)",
                type=["mp4", "avi", "mov", "mkv"],
                help="Processed locally on CPU with zero external uploads.",
                key="viva_video_uploader",
            )
            if uploaded is not None:
                selected_video_path = _save_uploaded_video(uploaded)

    with start_col:
        start_clicked = st.button(
            "Start",
            type="primary",
            disabled=selected_video_path is None,
            width="stretch",
            key="viva_start_btn",
        )
    with stop_col:
        stop_clicked = st.button("Stop", width="stretch", key="viva_stop_btn")
    with mute_col:
        st.button(
            "Unmute Audio" if is_muted else "Mute Audio",
            width="stretch",
            key="monitor_mute_btn",
            on_click=_toggle_audio_mute,
            help="Mute or unmute warning sound playback immediately.",
        )

    if stop_clicked:
        st.session_state["viva_last_run_summary"] = "Stream halted by operator."

    # 72% / 28% split: Optical Viewport + Telemetry Rail
    viewport_col, rail_col = st.columns([2.55, 1.0])
    with viewport_col:
        alert_ribbon_slot = st.empty()
        with st.container(border=True):
            video_slot = st.empty()
            progress_slot = st.empty()
    with rail_col:
        rail_slot = st.empty()
        live_feed_slot = st.empty()

    if audio_slot is None:
        audio_slot = st.empty()

    effective_audio = not is_muted
    if st.session_state.pop("viva_mute_sync_pending", False):
        sync_audio_mute_state(muted=is_muted, slot=audio_slot)

    if st.session_state.pop("viva_test_audio_pending", False):
        if effective_audio:
            with audio_slot:
                st.session_state["viva_last_audio_ts"] = trigger_audio_alert(
                    "ACCIDENT",
                    enabled=True,
                    bypass_cooldown=True,
                    cooldown_sec=0.0,
                    start_sec=0.0,
                )
        else:
            sync_audio_mute_state(muted=True, slot=audio_slot)

    calib_disp = f"{manual_px_per_meter:.0f} px/m" if manual_px_per_meter else "Auto"

    if not start_clicked:
        if "viva_last_frame_rgb" in st.session_state:
            video_slot.image(
                st.session_state["viva_last_frame_rgb"],
                width="stretch",
                alt="Latest analyzed optical traffic frame with telemetry overlays",
            )
        elif selected_video_path is not None and selected_video_path.is_file():
            cap_preview = cv2.VideoCapture(str(selected_video_path))
            ok, first_frame = cap_preview.read()
            cap_preview.release()
            if ok:
                video_slot.image(
                    cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB),
                    caption=f"Standby: {selected_video_path.name} - click Start to run optical inference",
                    width="stretch",
                    alt=f"Preview frame of {selected_video_path.name}",
                )
        else:
            video_slot.info("Select a demo clip or upload a traffic video, then click **Start**.")

        summary_msg = st.session_state.get("viva_last_run_summary")
        if summary_msg:
            progress_slot.success(summary_msg)

        saved_telemetry = st.session_state.get("viva_last_telemetry")
        if saved_telemetry:
            render_telemetry_rail(**saved_telemetry, calibration_label=calib_disp, slot=rail_slot)
        else:
            render_telemetry_rail(
                status="SAFE",
                fps=0.0,
                peak_speed_kmh=0.0,
                vru_count=0,
                vehicle_count=0,
                near_misses=0,
                accidents=0,
                risk_score=0,
                lighting="day",
                calibration_label=calib_disp,
                slot=rail_slot,
            )

        saved_alerts = st.session_state.get("viva_last_alerts", [])
        if saved_alerts:
            last_banner = st.session_state.get(
                "viva_last_banner",
                ("SAFE", "OPTICAL FEED NOMINAL - MONITORING TRAFFIC FLOW", None, None, "Standby"),
            )
            b_lvl, b_msg, b_fault, b_spd, b_det = (
                last_banner
                if len(last_banner) == 5
                else (last_banner[0], last_banner[1], last_banner[3], None, last_banner[2])
            )
            render_alert_ribbon(
                b_lvl,
                b_msg,
                faulty_party=b_fault,
                speed_kmh=b_spd,
                detail=b_det,
                slot=alert_ribbon_slot,
            )
            live_feed_slot.html(
                "<div style='font-size:0.74rem; color:#94A3B8; text-transform:uppercase; "
                "letter-spacing:0.06em; margin-bottom:6px;'>Recent Alerts</div>"
                + "".join(saved_alerts[:4])
            )
        else:
            render_alert_ribbon(
                "SAFE",
                "MONITORING TRAFFIC FLOW",
                detail="TTC < 1.5s & impact triggers armed",
                slot=alert_ribbon_slot,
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

        risk_engine = RiskEngine(
            preset_name=sensitivity,
            fps=source_fps,
            manual_px_per_meter=manual_px_per_meter,
        )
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
                        involved_speeds_kmh=trig.involved_speeds_kmh,
                        max_impact_speed_kmh=trig.max_impact_speed_kmh,
                        faulty_party=trig.faulty_party,
                        affected_party=trig.affected_party,
                        fault_confidence=trig.fault_confidence,
                        fault_score=trig.fault_score,
                        fault_reason=trig.fault_reason,
                        fault_disclaimer=trig.fault_disclaimer,
                    )
                    store.upsert_incident(incident)

                    if sidebar_acc_slot is not None and sidebar_nm_slot is not None:
                        all_inc = store.list_incidents()
                        sidebar_acc_slot.metric(
                            "Accidents",
                            sum(1 for i in all_inc if i.event_type == "ACCIDENT"),
                        )
                        sidebar_nm_slot.metric(
                            "Near-misses",
                            sum(1 for i in all_inc if i.event_type == "NEAR_MISS"),
                        )

                    recent_alerts.insert(
                        0,
                        render_feed_card_html(
                            trig.event_type, trig.event_id, video_t, trig.summary_text
                        ),
                    )
                    if trig.event_type == "ACCIDENT":
                        clip_acc_count += 1
                        fault_note = f" | Fault: {trig.faulty_party}" if trig.faulty_party else ""
                        st.toast(
                            f"ACCIDENT DETECTED ({video_t:.1f}s): "
                            f"{', '.join(trig.involved_objects)}{fault_note}",
                        )
                        if effective_audio:
                            with audio_slot:
                                st.session_state["viva_last_audio_ts"] = trigger_audio_alert(
                                    "ACCIDENT",
                                    enabled=True,
                                    bypass_cooldown=True,
                                    cooldown_sec=0.0,
                                    start_sec=0.0,
                                )
                    else:
                        clip_nm_count += 1
                        ttc_msg = (
                            f" | TTC {trig.min_ttc_sec:.2f}s"
                            if trig.min_ttc_sec is not None
                            else ""
                        )
                        st.toast(
                            f"NEAR-MISS RISK ({video_t:.1f}s): "
                            f"{', '.join(trig.involved_objects)}{ttc_msg}",
                        )
                        if effective_audio:
                            with audio_slot:
                                st.session_state["viva_last_audio_ts"] = trigger_audio_alert(
                                    "NEAR_MISS",
                                    enabled=True,
                                    bypass_cooldown=True,
                                    cooldown_sec=0.0,
                                    start_sec=0.0,
                                )

                b_msg, b_det, fault_p, _ = _build_ribbon_text(
                    status=assessment.status,
                    video_name=selected_video_path.name,
                    video_t=video_t,
                    vru_count=assessment.vru_count,
                    vehicle_count=assessment.vehicle_count,
                    risk_score=assessment.risk_score,
                    accidents=assessment.accidents,
                    near_misses=assessment.near_misses,
                    fault_obj=assessment.active_fault,
                )
                spd_arg = (
                    assessment.max_scene_speed_kmh
                    if assessment.status in ("ACCIDENT", "NEAR_MISS")
                    else None
                )
                render_alert_ribbon(
                    assessment.status,
                    b_msg,
                    faulty_party=fault_p,
                    speed_kmh=spd_arg,
                    detail=b_det,
                    slot=alert_ribbon_slot,
                )
                st.session_state["viva_last_banner"] = (
                    assessment.status,
                    b_msg,
                    fault_p,
                    spd_arg,
                    b_det,
                )
                st.session_state["viva_last_alerts"] = list(recent_alerts[:6])

                rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.session_state["viva_last_frame_rgb"] = rgb_frame
                video_slot.image(
                    rgb_frame,
                    width="stretch",
                    alt="Live annotated optical traffic frame",
                )

                if total_frames > 0:
                    pct = min(1.0, (frame_idx + 1) / float(total_frames))
                    progress_slot.progress(
                        pct,
                        text=(
                            f"Processing {selected_video_path.name}: "
                            f"{frame_idx + 1}/{total_frames} frames (T+{video_t:.1f}s)"
                        ),
                    )

                calib_str = (
                    f"{assessment.px_per_meter:.1f} px/m"
                    if manual_px_per_meter is None
                    else f"{manual_px_per_meter:.0f} px/m (Man)"
                )
                render_telemetry_rail(
                    status=assessment.status,
                    fps=stream_fps,
                    peak_speed_kmh=assessment.max_scene_speed_kmh,
                    vru_count=assessment.vru_count,
                    vehicle_count=assessment.vehicle_count,
                    near_misses=clip_nm_count,
                    accidents=clip_acc_count,
                    risk_score=assessment.risk_score,
                    lighting=assessment.lighting,
                    calibration_label=calib_str,
                    slot=rail_slot,
                )
                st.session_state["viva_last_telemetry"] = {
                    "status": assessment.status,
                    "fps": stream_fps,
                    "peak_speed_kmh": assessment.max_scene_speed_kmh,
                    "vru_count": assessment.vru_count,
                    "vehicle_count": assessment.vehicle_count,
                    "near_misses": clip_nm_count,
                    "accidents": clip_acc_count,
                    "risk_score": assessment.risk_score,
                    "lighting": assessment.lighting,
                }

                if recent_alerts:
                    live_feed_slot.html(
                        "<div style='font-size:0.74rem; color:#94A3B8; text-transform:uppercase; "
                        "letter-spacing:0.06em; margin-bottom:6px;'>Live Alert Feed</div>"
                        + "".join(recent_alerts[:4])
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

    # Forensic Incident Evidence Timeline + Exports
    st.space("small")
    incidents = store.list_incidents()

    dl_head, dl_btn1, dl_btn2, clr_btn = st.columns(
        [2.0, 1.05, 0.85, 0.70], vertical_alignment="bottom"
    )
    with dl_head:
        st.subheader(f"Forensic Incident Timeline ({len(incidents)} logged)")
    with dl_btn1:
        html_report = generate_html_report(incidents)
        st.download_button(
            "Export HTML Evidence Dossier",
            data=html_report.encode("utf-8"),
            file_name="visioncore_evidence_report.html",
            mime="text/html",
            width="stretch",
            key="viva_export_html",
        )
    with dl_btn2:
        st.download_button(
            "Export JSON Log",
            data=store.export_json_text().encode("utf-8"),
            file_name="viva_incidents.json",
            mime="application/json",
            width="stretch",
            key="viva_export_json",
        )
    with clr_btn:
        if st.button("Clear Log", width="stretch", key="viva_clear_log"):
            store.clear_incidents()
            if EVIDENCE_DIR.is_dir():
                shutil.rmtree(EVIDENCE_DIR, ignore_errors=True)
                EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
            st.session_state.pop("copilot_last_response", None)
            st.session_state.pop("viva_last_run_summary", None)
            st.session_state.pop("viva_last_alerts", None)
            st.session_state.pop("viva_last_banner", None)
            st.session_state.pop("viva_last_telemetry", None)
            st.session_state.pop("viva_last_frame_rgb", None)
            st.rerun()

    if not incidents:
        st.caption(
            "No incidents logged yet. Select a clip or upload footage above to run detection."
        )
    else:
        for idx, inc in enumerate(incidents):
            render_forensic_incident_card(inc, expanded=(idx == 0))


# ==============================================================================
# TAB 2: 02 SAFETY COPILOT
# ==============================================================================


def render_safety_copilot(
    store: VivaIncidentStore,
    api_key: str = "",
    base_url: str = "https://api.openai.com/v1",
    model_name: str = "gpt-4o-mini",
) -> None:
    st.subheader("Safety Copilot")
    st.caption(
        "Metadata-filtered BM25 hybrid retrieval over local incident evidence with speed, "
        "fault attribution context, citation verification, and strict abstention."
    )

    preset_prompts = [
        "Who caused the accident and at what speed?",
        "Summarize all critical incidents",
        "Any snowstorm truck crashes?",
    ]

    p_cols = st.columns(len(preset_prompts))
    chosen_prompt: str | None = None
    for idx, (col, prompt_text) in enumerate(zip(p_cols, preset_prompts, strict=False)):
        if col.button(prompt_text, width="stretch", key=f"copilot_chip_{idx}"):
            chosen_prompt = prompt_text

    with st.form("copilot_query_form", clear_on_submit=False):
        q_col, btn_col = st.columns([4.5, 1.0], vertical_alignment="bottom")
        user_query = q_col.text_input(
            "Ask a safety question about logged footage",
            value=chosen_prompt or st.session_state.get("copilot_query_input", ""),
            placeholder="e.g., Who caused the accident and at what speed?",
            key="copilot_query_field",
        )
        submitted = btn_col.form_submit_button("Ask Copilot", type="primary", width="stretch")

    with st.expander("Optional External LLM Enhancement", expanded=False):
        llm_c1, llm_c2, llm_c3 = st.columns([1.4, 1.4, 1.0])
        opt_api_key = llm_c1.text_input(
            "OpenAI-compatible API key",
            value=api_key,
            type="password",
            placeholder="Leave empty for 100% offline RAG",
            key="copilot_api_key",
        )
        opt_base_url = llm_c2.text_input("Base URL", value=base_url, key="copilot_base_url")
        opt_model = llm_c3.text_input("Model name", value=model_name, key="copilot_model_name")
        if opt_api_key.strip():
            st.caption("Copilot Mode: LLM + Deterministic Citation Verifier")
        else:
            st.caption("Copilot Mode: 100% Offline Deterministic BM25 Hybrid")

    active_query = chosen_prompt or (user_query.strip() if submitted else None)
    if active_query:
        st.session_state["copilot_query_input"] = active_query
        copilot = VivaSafetyCopilot(store)
        response = copilot.ask(
            query=active_query,
            top_k=5,
            api_key=opt_api_key,
            base_url=opt_base_url,
            model=opt_model,
        )
        st.session_state["copilot_last_response"] = response

    resp = st.session_state.get("copilot_last_response")
    if resp is None:
        st.caption("Choose a preset prompt above or submit a safety question.")
        return

    if resp.abstained:
        badge_html = '<span class="vc-pill vc-pill-amber"><span class="vc-dot vc-dot-amber"></span>ABSTAINED</span>'
    else:
        badge_html = '<span class="vc-pill vc-pill-green"><span class="vc-dot vc-dot-green"></span>GROUNDED</span>'
    cited_pills = "".join(
        f'<span class="vc-pill vc-pill-cyan">{eid}</span>' for eid in resp.cited_event_ids
    )
    st.html(
        '<div class="vc-copilot-meta">'
        f"{badge_html}"
        f'<span class="vc-pill vc-pill-slate">Latency {resp.latency_ms:.2f} ms</span>'
        f'<span class="vc-pill vc-pill-slate">Mode: {resp.mode}</span>'
        f"{cited_pills}"
        "</div>"
    )
    st.caption(f"Parsed Filters: `{json.dumps(resp.parsed_filters)}`")

    if resp.abstained:
        st.warning(resp.answer, title="Abstained - Insufficient Grounded Evidence")
    else:
        with st.container(border=True):
            st.markdown(resp.answer)

    if resp.cited_incidents:
        st.space("small")
        st.markdown(f"**Cited Evidence ({len(resp.cited_incidents)})**")
        for inc in resp.cited_incidents:
            render_forensic_incident_card(inc, expanded=True)


# ==============================================================================
# TAB 3: 03 EVAL SCORECARD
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


def _render_eval_charts(eval_res: dict[str, Any]) -> None:
    cv = eval_res["cv"]
    rag = eval_res["rag"]

    rag_rows = [
        {"Metric": "RAG Recall@5", "Measured": float(rag["recall_at_5"]), "Threshold": 0.90},
        {"Metric": "RAG MRR@5", "Measured": float(rag.get("mrr_at_5", 0.0)), "Threshold": 0.90},
        {
            "Metric": "Citation Precision",
            "Measured": float(rag["citation_precision"]),
            "Threshold": 0.90,
        },
        {
            "Metric": "Abstention Accuracy",
            "Measured": float(rag["abstention_accuracy"]),
            "Threshold": 0.95,
        },
    ]
    for r in rag_rows:
        r["Status"] = "PASS" if r["Measured"] >= r["Threshold"] else "FAIL"

    rag_data = alt.Data(values=rag_rows)
    base_rag = alt.Chart(rag_data).encode(
        y=alt.Y(
            "Metric:N",
            sort=["RAG Recall@5", "RAG MRR@5", "Citation Precision", "Abstention Accuracy"],
            title=None,
            axis=alt.Axis(labelColor="#F1F5F9", labelFontSize=12),
        )
    )
    bars_rag = base_rag.mark_bar(cornerRadiusEnd=4, height=22).encode(
        x=alt.X(
            "Measured:Q",
            scale=alt.Scale(domain=[0, 1.05]),
            title="Score (0.0 - 1.0)",
            axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1F2937"),
        ),
        color=alt.Color(
            "Status:N",
            scale=alt.Scale(domain=["PASS", "FAIL"], range=["#38BDF8", "#EF4444"]),
            legend=None,
        ),
        tooltip=["Metric:N", "Measured:Q", "Threshold:Q", "Status:N"],
    )
    thresh_ticks = base_rag.mark_tick(color="#F59E0B", thickness=2.5, size=28).encode(
        x="Threshold:Q",
        tooltip=["Metric:N", "Threshold:Q"],
    )
    rag_chart = (
        (bars_rag + thresh_ticks)
        .properties(height=210, title="Retrieval & Grounding Metrics vs. Regression Threshold")
        .configure(background="#111418", padding={"left": 10, "right": 14, "top": 12, "bottom": 10})
        .configure_title(color="#F1F5F9", fontSize=13, anchor="start")
        .configure_view(stroke=None)
    )

    lat_rows = [
        {"Stage": "ONNX CPU p50 Latency", "Latency_ms": float(cv["p50_ms"]), "Budget_ms": 150.0},
        {"Stage": "ONNX CPU p95 Latency", "Latency_ms": float(cv["p95_ms"]), "Budget_ms": 150.0},
        {
            "Stage": "RAG p95 Latency",
            "Latency_ms": float(rag.get("p95_latency_ms", 0.0)),
            "Budget_ms": 150.0,
        },
    ]
    for r in lat_rows:
        r["Status"] = "PASS" if r["Latency_ms"] < r["Budget_ms"] else "FAIL"

    lat_data = alt.Data(values=lat_rows)
    max_lat = max(165.0, float(cv["p95_ms"]) * 1.15)
    base_lat = alt.Chart(lat_data).encode(
        y=alt.Y(
            "Stage:N",
            sort=["ONNX CPU p50 Latency", "ONNX CPU p95 Latency", "RAG p95 Latency"],
            title=None,
            axis=alt.Axis(labelColor="#F1F5F9", labelFontSize=12),
        )
    )
    bars_lat = base_lat.mark_bar(cornerRadiusEnd=4, height=22).encode(
        x=alt.X(
            "Latency_ms:Q",
            scale=alt.Scale(domain=[0, max_lat]),
            title="Milliseconds (lower is faster; budget < 150 ms)",
            axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="#1F2937"),
        ),
        color=alt.Color(
            "Status:N",
            scale=alt.Scale(domain=["PASS", "FAIL"], range=["#10B981", "#EF4444"]),
            legend=None,
        ),
        tooltip=["Stage:N", "Latency_ms:Q", "Budget_ms:Q", "Status:N"],
    )
    budget_rule = base_lat.mark_tick(color="#F59E0B", thickness=2.5, size=28).encode(
        x="Budget_ms:Q"
    )
    lat_chart = (
        (bars_lat + budget_rule)
        .properties(height=210, title="Pipeline Latency Benchmarks vs. 150 ms CPU Budget")
        .configure(background="#111418", padding={"left": 10, "right": 14, "top": 12, "bottom": 10})
        .configure_title(color="#F1F5F9", fontSize=13, anchor="start")
        .configure_view(stroke=None)
    )

    ch1, ch2 = st.columns([1.15, 1.0])
    with ch1:
        st.altair_chart(
            rag_chart,
            width="stretch",
            alt="RAG retrieval and citation metrics compared against minimum regression thresholds",
        )
    with ch2:
        st.altair_chart(
            lat_chart,
            width="stretch",
            alt="ONNX CPU and RAG latency measurements compared against the 150 ms budget",
        )


def render_eval_scorecard() -> None:
    st.subheader("Evaluation Scorecard")
    st.caption(
        "Benchmarks ONNX CPU latency and runs the 15-query golden retrieval, citation, "
        "and abstention suite against an isolated SQLite store."
    )

    run_btn = st.button("Run Live Self-Test", type="primary", key="eval_run_selftest_btn")
    if run_btn:
        if not MODEL_PATH.is_file():
            st.error(f"Cannot run ONNX self-test: `{MODEL_PATH}` not found.")
        else:
            with st.spinner("Running ONNX CPU latency and 15-query RAG regression checks..."):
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

    if eval_res is not None:
        cv = eval_res["cv"]
        rag = eval_res["rag"]
        gates = eval_res["gates"]
        passed_n = sum(1 for g in gates if g["passed"])

        if eval_res.get("all_passed"):
            st.success(
                f"All {len(gates)} regression gates passed (ran at {eval_res['timestamp_utc']})"
            )
        else:
            st.error("One or more regression gates failed.")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "ONNX CPU p95",
            f"{cv['p95_ms']:.1f} ms",
            f"{cv['fps']:.1f} FPS",
            border=True,
            height="stretch",
        )
        k2.metric(
            "RAG Recall@5",
            f"{rag['recall_at_5']:.3f}",
            "Gate >= 0.90",
            border=True,
            height="stretch",
        )
        k3.metric(
            "Citation Precision",
            f"{rag['citation_precision']:.3f}",
            "Gate >= 0.90",
            border=True,
            height="stretch",
        )
        k4.metric(
            "Abstention Accuracy",
            f"{rag['abstention_accuracy']:.3f}",
            "Gate >= 0.95",
            border=True,
            height="stretch",
        )
        k5.metric(
            "Regression Gates",
            f"{passed_n}/{len(gates)}",
            "PASS" if eval_res.get("all_passed") else "FAIL",
            border=True,
            height="stretch",
        )

        st.space("small")
        _render_eval_charts(eval_res)

        st.markdown("### Regression Gates")
        gate_rows = [
            {
                "Gate": g["gate"],
                "Measured Value": g["value"],
                "Status": "PASS" if g["passed"] else "FAIL",
            }
            for g in gates
        ]
        st.dataframe(
            gate_rows,
            width="stretch",
            hide_index=True,
            alt="Regression gate pass/fail status summary table",
        )

        with st.expander("15-Query Golden Retrieval & Abstention Breakdown", expanded=False):
            case_rows = [
                {
                    "ID": c["id"],
                    "Type": c["type"],
                    "Query": c["query"],
                    "Abstained": c["abstained"],
                    "Cited": c["cited_count"],
                    "Latency (ms)": c["latency_ms"],
                    "Result": "PASS" if c["passed"] else "FAIL",
                }
                for c in rag["cases"]
            ]
            st.dataframe(
                case_rows,
                width="stretch",
                hide_index=True,
                alt="Per-query results across 15 golden retrieval and abstention checks",
            )
    else:
        st.caption(
            "Click **Run Live Self-Test** above to benchmark ONNX CPU speed and RAG regression gates."
        )

    saved_benchmarks = _load_saved_eval_files()
    if saved_benchmarks:
        with st.expander(f"Saved Benchmark Artifacts ({len(saved_benchmarks)})", expanded=False):
            for fname, payload in saved_benchmarks:
                st.markdown(f"**{fname}**")
                st.json(payload)


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================


def main() -> None:
    store = get_store()
    incidents = store.list_incidents()

    # Slim Calibration Drawer Sidebar (2 clean sections)
    with st.sidebar:
        st.markdown("### VisionCore Calibration")
        if MODEL_PATH.is_file():
            size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
            st.caption(f"ONNX Runtime CPU Ready ({size_mb:.1f} MB)")
        else:
            st.error("Missing models/yolov8n.onnx")

        st.markdown("**Detection & Calibration**")
        sensitivity = st.select_slider(
            "Sensitivity preset",
            options=["Strict", "Balanced", "High Sensitivity"],
            value="Balanced",
            help="Scales detector confidence, TTC horizon, IoU overlap, and deceleration thresholds live.",
            key="sidebar_sensitivity_preset",
        )
        frame_skip = st.select_slider(
            "Frame skip",
            options=[1, 2, 3],
            value=2,
            format_func=lambda n: (
                "1 (All frames)" if n == 1 else f"{n} (Every {_ordinal(n)} frame)"
            ),
            help="Increase frame skip on slower CPU machines.",
            key="sidebar_frame_skip",
        )
        calib_choice = st.select_slider(
            "Speed calibration (px/m)",
            options=["Auto", 8, 10, 12, 16, 20, 25, 30, 40],
            value="Auto",
            help="Auto calibrates from median car length (4.5 m). Set manually for fixed mounts.",
            key="sidebar_speed_calib",
        )
        manual_px_per_m = None if calib_choice == "Auto" else float(calib_choice)

        st.markdown("**Alert Signal**")
        st.session_state.setdefault("viva_audio_muted", False)
        is_sidebar_muted = bool(st.session_state["viva_audio_muted"])
        audio_enabled = not is_sidebar_muted
        st.caption("Status: MUTED" if is_sidebar_muted else "Status: ACTIVE (plays on each alert)")
        st.button(
            "Unmute Audio" if is_sidebar_muted else "Mute Audio",
            width="stretch",
            key="sidebar_mute_btn",
            on_click=_toggle_audio_mute,
            help="Silence alert audio immediately or re-enable playback.",
        )
        if st.button("Test Alert Signal", width="stretch", key="sidebar_test_tone"):
            if is_sidebar_muted:
                st.toast("Audio is muted - click Unmute Audio to hear alert playback")
            else:
                st.toast("Test alert signal - playing warning sound")
                st.session_state["viva_test_audio_pending"] = True

    render_command_header(
        engine_status="ONNX CPU READY" if MODEL_PATH.is_file() else "MODEL MISSING",
        active_model="yolov8n.onnx" if MODEL_PATH.is_file() else "unavailable",
        total_incidents=len(incidents),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "01 LIVE MONITOR",
            "02 SAFETY COPILOT",
            "03 EVAL SCORECARD",
        ]
    )

    with tab1:
        render_live_monitor(
            store,
            sensitivity=sensitivity,
            frame_skip=int(frame_skip),
            audio_enabled=audio_enabled,
            manual_px_per_meter=manual_px_per_m,
        )
    with tab2:
        render_safety_copilot(store)
    with tab3:
        render_eval_scorecard()


if __name__ == "__main__":
    main()
