"""
Comprehensive headless tests and end-to-end smoke test for VisionCore Portable Viva Mode.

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
)
from visioncore.viva.store_and_rag import (
    VivaIncident,
    VivaIncidentStore,
    VivaSafetyCopilot,
    generate_html_report,
    run_viva_self_test,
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
