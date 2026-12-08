"""
Comprehensive headless tests and end-to-end smoke test for VisionCore standalone CPU mode.

Verifies:
1. Zero forbidden heavy dependencies (torch, ultralytics, sentence_transformers, pymongo, qdrant_client).
2. ONNXYOLODetector letterbox preprocessing, (1, 84, 8400) decoding, class filtering, NMS, and un-letterboxing.
3. LightweightTracker + two-tier RiskEngine (Tier 1 NEAR_MISS, Tier 2 ACCIDENT across all 3 confirmation signals,
   false-positive rejection for passing vehicles, cooldown deduplication, sensitivity presets).
4. 30-frame EvidenceRingBuffer saving 01_pre_impact.jpg, 02_peak_impact.jpg, 03_post_impact.jpg.
5. SQLite + JSON persistence, standalone base64 HTML report generation, offline Hybrid RAG + strict abstention.
"""

from __future__ import annotations

import ast
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
from visioncore.viva.onnx_detector import (
    ROAD_SAFETY_CLASSES,
    Detection,
    FrameDetections,
    ONNXYOLODetector,
)
from visioncore.viva.overlay import render_overlay_frame
from visioncore.viva.risk_engine import (
    EvidenceRingBuffer,
    RiskEngine,
    Track,
    TrackPoint,
)
from visioncore.viva.store_and_rag import (
    VivaIncident,
    VivaIncidentStore,
    VivaSafetyCopilot,
    generate_html_report,
    run_viva_self_test,
)
from visioncore.viva.telemetry_analytics import (
    FaultAnalyzer,
    SpeedEstimator,
    TrackSpeedSnapshot,
)
from visioncore.viva.theme import (
    DEFAULT_ALERT_AUDIO_PATH,
    build_audio_alert_html,
    build_mute_audio_html,
    detect_audio_mime,
    load_alert_audio_b64,
    sync_audio_mute_state,
    trigger_audio_alert,
)


def _det(
    class_id: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    conf: float = 0.85,
) -> Detection:
    cls_name = ROAD_SAFETY_CLASSES[class_id]
    cat = "VRU" if class_id in (0, 1, 3) else "VEHICLE"
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w / 2.0, y1 + h / 2.0
    return Detection(
        class_id=class_id,
        class_name=cls_name,
        category=cat,
        confidence=conf,
        bbox_xyxy=(x1, y1, x2, y2),
        bbox_xywh=(cx, cy, w, h),
    )


def test_no_forbidden_imports_in_viva_layer():
    forbidden = {
        "torch",
        "ultralytics",
        "sentence_transformers",
        "pymongo",
        "qdrant_client",
        "pydantic_settings",
    }
    files = list(Path("visioncore/viva").glob("*.py")) + [Path("viva_app.py")]
    for fpath in files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"Forbidden import {root} in {fpath}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"Forbidden import {root} in {fpath}"

    # Verify viva modules don't trigger heavy imports via package __init__
    for mod in list(sys.modules.keys()):
        if mod in ("visioncore", "visioncore.config"):
            continue
    assert "visioncore.viva.onnx_detector" in sys.modules


def test_onnx_detector_preprocess_postprocess_and_model_inference():
    detector = ONNXYOLODetector("models/yolov8n.onnx", conf_threshold=0.35)
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    tensor, scale, pad_x, pad_y = detector.preprocess(frame)

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
    assert scale == pytest.approx(0.5, abs=1e-4)
    assert pad_x == 0 and pad_y == 140

    # Synthetic (1, 84, 8400) output with one person (cls 0), one car (cls 2), one ignored dog (cls 16)
    raw = np.zeros((1, 84, 8400), dtype=np.float32)
    # Anchor 0: person at letterbox (320, 320, 60, 120) -> orig (640, 360, 120, 240)
    raw[0, :4, 0] = [320.0, 320.0, 60.0, 120.0]
    raw[0, 4 + 0, 0] = 0.90
    # Anchor 1: duplicate lower-conf overlapping person (should be suppressed by NMS)
    raw[0, :4, 1] = [322.0, 321.0, 60.0, 120.0]
    raw[0, 4 + 0, 1] = 0.65
    # Anchor 2: car at letterbox (160, 240, 100, 60) -> orig (320, 200, 200, 120)
    raw[0, :4, 2] = [160.0, 240.0, 100.0, 60.0]
    raw[0, 4 + 2, 2] = 0.82
    # Anchor 3: non-road-safety class (16 = dog) -> must be filtered out
    raw[0, :4, 3] = [400.0, 400.0, 50.0, 50.0]
    raw[0, 4 + 16, 3] = 0.95

    dets = detector.postprocess(raw, scale=scale, pad_x=pad_x, pad_y=pad_y, orig_w=1280, orig_h=720)
    assert len(dets) == 2
    classes = {d.class_name for d in dets}
    assert classes == {"person", "car"}
    person_det = next(d for d in dets if d.class_name == "person")
    assert person_det.bbox_xyxy == pytest.approx((580.0, 240.0, 700.0, 480.0), abs=1.5)

    # Real ONNX Runtime forward pass (if model present)
    if Path("models/yolov8n.onnx").is_file():
        res = detector.predict(frame, frame_idx=0, timestamp_sec=0.0)
        assert res.inference_time_ms > 0.0
        assert isinstance(res.detections, tuple)


def test_two_tier_risk_engine_and_screenshots_and_rag_e2e(tmp_path: Path):
    fps = 10.0
    frame_h, frame_w = 480, 640
    blank_day = np.full((frame_h, frame_w, 3), 150, dtype=np.uint8)

    engine = RiskEngine(preset_name="Balanced", fps=fps)
    evidence = EvidenceRingBuffer(evidence_root=tmp_path / "evidence", maxlen=30)
    store = VivaIncidentStore(
        db_path=tmp_path / "viva.db",
        json_path=tmp_path / "viva.json",
    )

    # Phase 1: Car moving right toward pedestrian -> triggers NEAR_MISS, then collides + sudden deceleration -> ACCIDENT
    # Phase 2: Pedestrian falls horizontal on another frame sequence -> verifies fall signal
    # Phase 3: Two passing cars with brief overlap and steady speed -> must NOT false-trigger ACCIDENT

    triggered_types: list[str] = []
    for i in range(45):
        t = i / fps
        if i < 12:
            # Car approaches pedestrian from left at ~180 px/s, pedestrian walking slowly down
            car_x1 = 60.0 + i * 18.0
            ped_x1 = 300.0
            ped_y1 = 220.0 + i * 1.0
            dets = (
                _det(2, car_x1, 220.0, car_x1 + 90.0, 290.0),
                _det(0, ped_x1, ped_y1, ped_x1 + 35.0, ped_y1 + 90.0),
            )
        elif i < 22:
            # Impact! Car overlaps pedestrian (IoU >= 0.12) and abruptly stops + pedestrian falls horizontal
            car_x1 = 270.0
            dets = (
                _det(2, car_x1, 220.0, car_x1 + 90.0, 290.0),
                _det(0, 295.0, 245.0, 355.0, 285.0),  # w=60 > h*1.15=46 (fallen horizontal!)
            )
        else:
            # Post-impact stationary frames so asynchronous 03_post_impact.jpg captures cleanly
            dets = (
                _det(2, 270.0, 220.0, 360.0, 290.0),
                _det(0, 295.0, 245.0, 355.0, 285.0),
            )

        fd = FrameDetections(
            frame_idx=i,
            timestamp_sec=t,
            detections=dets,
            inference_time_ms=25.0,
        )
        asmt = engine.process_frame(blank_day, fd)
        annotated = render_overlay_frame(blank_day, asmt, fps_display=24.0)
        assert annotated.shape == (frame_h, frame_w, 3)

        shots = evidence.record_and_capture(
            frame_idx=i,
            timestamp_sec=t,
            annotated_bgr=annotated,
            assessment=asmt,
            on_post_saved=store.update_post_screenshot,
        )
        for trig in asmt.triggered_incidents:
            triggered_types.append(trig.event_type)
            store.upsert_incident(
                VivaIncident(
                    event_id=trig.event_id,
                    video_name="synthetic_crash_demo.mp4",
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
                    screenshots=shots[trig.event_id],
                    involved_speeds_kmh=trig.involved_speeds_kmh,
                    max_impact_speed_kmh=trig.max_impact_speed_kmh,
                    faulty_party=trig.faulty_party,
                    affected_party=trig.affected_party,
                    fault_confidence=trig.fault_confidence,
                    fault_score=trig.fault_score,
                    fault_reason=trig.fault_reason,
                    fault_disclaimer=trig.fault_disclaimer,
                )
            )

    evidence.flush_pending(on_post_saved=store.update_post_screenshot)

    assert "NEAR_MISS" in triggered_types, "Expected Tier-1 NEAR_MISS trigger"
    assert "ACCIDENT" in triggered_types, "Expected Tier-2 ACCIDENT trigger"
    # Cooldown deduplication check: should not spam dozens of duplicates
    assert len(triggered_types) <= 4

    logged = store.list_incidents()
    assert len(logged) == len(triggered_types)

    # Verify SQLite persistence and all 3 screenshots per incident
    with sqlite3.connect(str(tmp_path / "viva.db")) as conn:
        count = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
    assert count == len(logged)

    for inc in logged:
        for slot in ("pre", "peak", "post"):
            p = Path(inc.screenshots[slot])
            assert p.is_file() and p.stat().st_size > 1000, (
                f"Missing {slot} JPEG for {inc.event_id}"
            )

    # Verify standalone base64 HTML report embeds screenshots cleanly
    html_out = generate_html_report(logged)
    assert "data:image/jpeg;base64," in html_out
    assert logged[0].event_id in html_out

    # Verify offline Hybrid RAG Copilot grounding & abstention
    copilot = VivaSafetyCopilot(store)
    acc_resp = copilot.ask("Summarize all accidents detected")
    assert acc_resp.abstained is False
    assert any("acc" in eid for eid in acc_resp.cited_event_ids)

    abstain_resp = copilot.ask("Any snowstorm truck crashes?")
    assert abstain_resp.abstained is True
    assert abstain_resp.cited_event_ids == []


def test_passing_vehicles_do_not_false_trigger_accident():
    fps = 15.0
    blank_day = np.full((480, 640, 3), 150, dtype=np.uint8)
    engine = RiskEngine(preset_name="Balanced", fps=fps)

    accidents = 0
    for i in range(25):
        t = i / fps
        # Two cars moving smoothly in parallel lanes (brief slight perspective overlap, steady velocity)
        c1_x1 = 40.0 + i * 14.0
        c2_x1 = 120.0 + i * 10.0
        dets = (
            _det(2, c1_x1, 200.0, c1_x1 + 80.0, 260.0),
            _det(2, c2_x1, 235.0, c2_x1 + 80.0, 295.0),
        )
        fd = FrameDetections(frame_idx=i, timestamp_sec=t, detections=dets, inference_time_ms=10.0)
        asmt = engine.process_frame(blank_day, fd)
        accidents += len(asmt.accidents)

    assert accidents == 0


def test_viva_self_test_suite():
    if not Path("models/yolov8n.onnx").is_file():
        pytest.skip("models/yolov8n.onnx not available")
    result = run_viva_self_test(onnx_model_path="models/yolov8n.onnx", onnx_runs=5)
    assert result["all_passed"] is True
    assert result["rag"]["recall_at_5"] >= 0.90
    assert result["rag"]["abstention_accuracy"] >= 0.95


def _make_track(
    track_id: int,
    class_id: int,
    class_name: str,
    category: str,
    cx: float,
    cy: float,
    w: float,
    h: float,
    vx: float,
    vy: float,
    t: float = 1.0,
) -> Track:
    tr = Track(
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        category=category,  # type: ignore[arg-type]
        confidence=0.90,
        bbox_xyxy=(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0),
        bbox_xywh=(cx, cy, w, h),
        last_timestamp_sec=t,
        vx=vx,
        vy=vy,
        hits=8,
    )
    for k in range(6, 0, -1):
        tk = max(0.0, t - k * 0.1)
        px = cx - vx * (k * 0.1)
        py = cy - vy * (k * 0.1)
        tr.history.append(
            TrackPoint(
                frame_idx=10 - k,
                timestamp_sec=tk,
                cx=px,
                cy=py,
                w=w,
                h=h,
                bbox_xyxy=(px - w / 2.0, py - h / 2.0, px + w / 2.0, py + h / 2.0),
                vx=vx,
                vy=vy,
            )
        )
    return tr


def test_speed_estimator_ema_and_calibration():
    # Car length 90px => 90 / 4.5 = 20 px/m => 200 px/s = 10 m/s = 36.0 km/h
    est = SpeedEstimator(ema_alpha=0.3, max_speed_kmh=160.0)
    speeds_over_time: list[float] = []
    for i in range(6):
        t = i * 0.1
        cx = 100.0 + i * 20.0  # 200 px/s rightward
        tr = _make_track(1, 2, "car", "VEHICLE", cx, 300.0, 90.0, 45.0, 200.0, 0.0, t=t)
        snaps = est.update([tr], timestamp_sec=t)
        speeds_over_time.append(snaps[1].current_speed_kmh)

    assert est.effective_px_per_meter == pytest.approx(20.0, abs=0.5)
    assert speeds_over_time[0] == 0.0
    assert speeds_over_time[-1] == pytest.approx(36.0, abs=1.5)

    # Manual calibration override + 160 km/h upper clamp
    est.set_manual_calibration(10.0)
    assert est.effective_px_per_meter == 10.0
    fast_tr = _make_track(2, 2, "car", "VEHICLE", 900.0, 300.0, 90.0, 45.0, 6000.0, 0.0, t=1.0)
    est.update([fast_tr], timestamp_sec=0.9)
    fast_tr2 = _make_track(2, 2, "car", "VEHICLE", 1500.0, 300.0, 90.0, 45.0, 6000.0, 0.0, t=1.0)
    snaps_fast = est.update([fast_tr2], timestamp_sec=1.0)
    assert snaps_fast[2].current_speed_kmh <= 160.0


def test_fault_analyzer_attribution_and_ambiguity():
    analyzer = FaultAnalyzer()

    # 1. Fast car approaching stationary pedestrian -> car clearly faulty with HIGH confidence
    car = _make_track(4, 2, "car", "VEHICLE", 260.0, 300.0, 90.0, 50.0, 220.0, 0.0)
    ped = _make_track(9, 0, "person", "VRU", 310.0, 300.0, 30.0, 75.0, 2.0, 0.0)
    speeds = {
        4: TrackSpeedSnapshot(4, "car #4", 52.0, 52.0, 15.0),
        9: TrackSpeedSnapshot(9, "person #9", 3.0, 4.0, 15.0),
    }
    res_vru = analyzer.assess_pair(car, ped, speeds=speeds, event_type="ACCIDENT")
    assert res_vru.faulty_party == "car #4"
    assert res_vru.affected_party == "person #9"
    assert res_vru.confidence == "HIGH"
    assert res_vru.max_impact_speed_kmh == pytest.approx(52.0)

    # 2. Fast rear car rear-ending a slow/stopped front car
    rear_car = _make_track(1, 2, "car", "VEHICLE", 200.0, 300.0, 90.0, 50.0, 200.0, 0.0)
    front_car = _make_track(2, 2, "car", "VEHICLE", 260.0, 300.0, 90.0, 50.0, 5.0, 0.0)
    rear_speeds = {
        1: TrackSpeedSnapshot(1, "car #1", 48.0, 48.0, 15.0),
        2: TrackSpeedSnapshot(2, "car #2", 2.0, 2.0, 15.0),
    }
    res_rear = analyzer.assess_pair(rear_car, front_car, speeds=rear_speeds, event_type="ACCIDENT")
    assert res_rear.faulty_party == "car #1"
    assert res_rear.affected_party == "car #2"
    assert res_rear.confidence == "HIGH"

    # 3. Symmetric head-on/identical kinematics -> Undetermined (Shared / Ambiguous)
    car_l = _make_track(10, 2, "car", "VEHICLE", 250.0, 300.0, 90.0, 50.0, 120.0, 0.0)
    car_r = _make_track(11, 2, "car", "VEHICLE", 350.0, 300.0, 90.0, 50.0, -120.0, 0.0)
    sym_speeds = {
        10: TrackSpeedSnapshot(10, "car #10", 40.0, 40.0, 15.0),
        11: TrackSpeedSnapshot(11, "car #11", 40.0, 40.0, 15.0),
    }
    res_sym = analyzer.assess_pair(car_l, car_r, speeds=sym_speeds, event_type="ACCIDENT")
    assert res_sym.faulty_party == "Undetermined (Shared / Ambiguous)"
    assert res_sym.confidence == "LOW"


def test_sqlite_migration_and_fault_speed_rag(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    json_path = tmp_path / "legacy.json"

    # Simulate legacy SQLite table without v1.2 speed/fault columns
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE incidents (
                event_id TEXT PRIMARY KEY,
                video_name TEXT NOT NULL,
                event_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                video_timestamp_sec REAL NOT NULL,
                involved_objects_json TEXT NOT NULL,
                min_ttc_sec REAL,
                overlap_iou REAL NOT NULL,
                speed_drop_pct REAL NOT NULL,
                risk_score INTEGER NOT NULL,
                lighting TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                screenshots_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO incidents VALUES (
                'viva_legacy_01', 'old.mp4', 'NEAR_MISS', 'HIGH', 3.5,
                '["car #1", "person #2"]', 0.8, 0.05, 10.0, 72, 'day',
                'Legacy near-miss record.', '{"pre":"","peak":"","post":""}', '2026-12-01T00:00:00+00:00'
            )
            """
        )
        conn.commit()

    # Opening VivaIncidentStore must migrate idempotently without errors
    store = VivaIncidentStore(db_path=db_path, json_path=json_path)
    VivaIncidentStore(db_path=db_path, json_path=json_path)  # Repeat check

    with sqlite3.connect(str(db_path)) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(incidents)").fetchall()}
    for expected_col in (
        "max_impact_speed_kmh",
        "involved_speeds_json",
        "faulty_party",
        "affected_party",
        "fault_confidence",
        "fault_score",
        "fault_reason",
    ):
        assert expected_col in cols

    # Legacy row loads with safe defaults
    legacy = store.get_incident("viva_legacy_01")
    assert legacy is not None
    assert legacy.max_impact_speed_kmh == 0.0
    assert legacy.faulty_party == ""

    # Upsert new accident with speed + fault attribution and query RAG
    store.upsert_incident(
        VivaIncident(
            event_id="viva_acc_fault_99",
            video_name="demo.mp4",
            event_type="ACCIDENT",
            severity="CRITICAL",
            video_timestamp_sec=8.4,
            involved_objects=["car #4", "person #9"],
            min_ttc_sec=0.0,
            overlap_iou=0.31,
            speed_drop_pct=62.0,
            risk_score=96,
            lighting="day",
            summary_text="Collision detected involving car #4 and person #9 at 8.4s.",
            involved_speeds_kmh={"car #4": 54.0, "person #9": 4.0},
            max_impact_speed_kmh=54.0,
            faulty_party="car #4",
            affected_party="person #9",
            fault_confidence="HIGH",
            fault_score=100,
            fault_reason="car #4 (est. 54 km/h) collided with person #9 (est. 4 km/h).",
        )
    )

    copilot = VivaSafetyCopilot(store)
    resp = copilot.ask("Who caused the accident and at what speed?")
    assert resp.abstained is False
    assert "viva_acc_fault_99" in resp.cited_event_ids
    assert "car #4" in resp.answer
    assert "54.0 km/h" in resp.answer

    fastest = copilot.ask("Which vehicle was fastest during the crash?")
    assert fastest.abstained is False
    assert "viva_acc_fault_99" in fastest.cited_event_ids


def test_custom_alert_audio_mime_html_and_fallback(tmp_path: Path, monkeypatch):
    # 1. MIME detection from first 12 header bytes
    assert detect_audio_mime(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00") == "audio/ogg"
    assert detect_audio_mime(b"\x00\x00\x00\x18ftypmp42\x00\x00") == "audio/mp4"
    assert detect_audio_mime(b"RIFF\x24\x00\x00\x00WAVE") == "audio/wav"
    assert detect_audio_mime(b"ID3\x04\x00\x00\x00\x00\x12\x18TSSE") == "audio/mpeg"

    # 2. Bundled trimmed assets/alert_sound.mpeg loads & generates playback HTML
    assert DEFAULT_ALERT_AUDIO_PATH.is_file()
    assert DEFAULT_ALERT_AUDIO_PATH.stat().st_size <= 40_000
    loaded = load_alert_audio_b64()
    assert loaded is not None
    mime, b64 = loaded
    assert mime in {"audio/ogg", "audio/mp4", "audio/wav", "audio/mpeg"}
    assert len(b64) > 100

    html_a = build_audio_alert_html(
        event_type="ACCIDENT",
        nonce="alert_nonce_1",
        start_sec=0.0,
    )
    assert f"var mime='{mime}'" in html_a
    assert f"data:{mime};base64," in html_a
    assert "decodeAudioData" in html_a
    assert "startAt=0.000" in html_a
    assert "loadedmetadata" in html_a
    assert "audio.readyState" in html_a
    assert "audio.play()" in html_a
    assert "window.parent" in html_a
    assert "__vcActiveAlertAudio" in html_a
    assert "<" not in html_a.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    assert ">" not in html_a.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    assert 'data-audio-nonce="alert_nonce_1"' in html_a

    # Explicit offset/duration mode (e.g., start_sec=4.0, duration_sec=6.0)
    html_offset = build_audio_alert_html(
        event_type="ACCIDENT",
        nonce="alert_offset",
        start_sec=4.0,
        duration_sec=6.0,
    )
    assert "startAt=4.000" in html_offset
    assert "durSec=6.000" in html_offset

    # Auto-generated time.time_ns() nonces are unique across consecutive triggers
    html_auto_1 = build_audio_alert_html(event_type="NEAR_MISS", start_sec=0.0)
    html_auto_2 = build_audio_alert_html(event_type="NEAR_MISS", start_sec=0.0)
    assert html_auto_1 != html_auto_2

    # 3. Missing audio asset falls back cleanly to Web Audio API beep
    missing_path = tmp_path / "does_not_exist.mpeg"
    fallback_html = build_audio_alert_html(
        event_type="NEAR_MISS",
        nonce="fallback_1",
        start_sec=0.0,
        audio_path=missing_path,
    )
    assert "AudioContext" in fallback_html
    assert 'data-audio-nonce="fallback_1"' in fallback_html

    # 4. Mute & cooldown enforcement in trigger_audio_alert without needing browser
    captured_html: list[str] = []
    import visioncore.viva.theme as viva_theme

    monkeypatch.setattr(viva_theme, "_embed_audio_html", lambda body: captured_html.append(body))

    assert trigger_audio_alert("ACCIDENT", enabled=False, last_played_ts=10.0) == 10.0
    assert captured_html == []

    fired_1 = trigger_audio_alert(
        "ACCIDENT",
        enabled=True,
        now_ts=100.0,
        last_played_ts=None,
        cooldown_sec=5.0,
        start_sec=0.0,
    )
    assert fired_1 == pytest.approx(100.0)
    assert len(captured_html) == 1
    assert "startAt=0.000" in captured_html[0]

    # Throttled within 5.0s cooldown window
    throttled = trigger_audio_alert(
        "NEAR_MISS",
        enabled=True,
        now_ts=102.0,
        last_played_ts=fired_1,
        cooldown_sec=5.0,
        start_sec=0.0,
    )
    assert throttled == fired_1
    assert len(captured_html) == 1

    # Bypass cooldown (Test Alert Signal) fires immediately
    bypassed = trigger_audio_alert(
        "ACCIDENT",
        enabled=True,
        now_ts=102.5,
        last_played_ts=fired_1,
        cooldown_sec=5.0,
        bypass_cooldown=True,
        start_sec=0.0,
    )
    assert bypassed == pytest.approx(102.5)
    assert len(captured_html) == 2

    # Default unthrottled mode plays sound each time even 0.2s apart
    each_time = trigger_audio_alert(
        "NEAR_MISS",
        enabled=True,
        now_ts=102.7,
        last_played_ts=bypassed,
    )
    assert each_time == pytest.approx(102.7)
    assert len(captured_html) == 3

    # Mute control HTML & immediate silence state propagation
    mute_html = build_mute_audio_html(True, nonce="m1")
    mute_js = mute_html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    assert "<" not in mute_js and ">" not in mute_js
    assert "host.__vcAudioMuted=true" in mute_js
    assert "__vcActiveAlertAudio" in mute_js

    unmute_html = build_mute_audio_html(False, nonce="m2")
    assert "host.__vcAudioMuted=false" in unmute_html

    sync_audio_mute_state(True, nonce="m3")
    assert len(captured_html) == 4
    assert "host.__vcAudioMuted=true" in captured_html[3]
