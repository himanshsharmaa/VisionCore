"""
Unit tests for Sprint 1: Perception Hot Path.

Tests TTC calculation, polygon hit logic, lighting classification,
event deduplication, and tracker behavior on synthetic tracks.
"""

from __future__ import annotations

import numpy as np
import pytest
from visioncore.perception.detector import Detection, FrameDetections, ONNXDetector
from visioncore.perception.lighting import (
    IncidentBuilder,
    LightingClassifier,
    LightingCondition,
)
from visioncore.perception.tracker_risk import (
    ByteTracker,
    RiskEngine,
    RiskSeverity,
    TrackState,
    bbox_polygon_overlap,
    calculate_ttc_proxy,
    classify_risk,
    iou_xywh,
    point_in_polygon,
)


class TestGeometry:
    """Tests for geometric utilities."""

    def test_iou_xywh_perfect_overlap(self):
        box = (100, 100, 50, 50)
        assert iou_xywh(box, box) == 1.0

    def test_iou_xywh_no_overlap(self):
        box1 = (0, 0, 10, 10)
        box2 = (100, 100, 10, 10)
        assert iou_xywh(box1, box2) == 0.0

    def test_iou_xywh_partial_overlap(self):
        box1 = (0, 0, 10, 10)
        box2 = (5, 5, 10, 10)
        iou = iou_xywh(box1, box2)
        assert 0.0 < iou < 1.0
        # Intersection: 5x5=25, Union: 100+100-25=175, IoU=25/175≈0.143
        assert abs(iou - 25 / 175) < 0.01

    def test_point_in_polygon_square(self):
        poly = [(0, 0), (10, 0), (10, 10), (0, 10)]
        assert point_in_polygon((5, 5), poly) is True
        assert point_in_polygon((15, 5), poly) is False
        assert point_in_polygon((-1, 5), poly) is False
        # Edge cases
        assert point_in_polygon((0, 5), poly) is True
        assert point_in_polygon((10, 5), poly) is True

    def test_bbox_polygon_overlap(self):
        # Polygon covering left half of 640x480 image
        poly = [(0, 0), (0.5, 0), (0.5, 1), (0, 1)]
        img_shape = (480, 640)

        # Bbox fully in left half
        bbox_left = (160, 240, 100, 100)  # center at 160,240
        overlap = bbox_polygon_overlap(bbox_left, poly, img_shape)
        assert overlap > 0.5  # Should be mostly inside

        # Bbox fully in right half
        bbox_right = (480, 240, 100, 100)  # center at 480,240
        overlap = bbox_polygon_overlap(bbox_right, poly, img_shape)
        assert overlap < 0.5  # Should be mostly outside


class TestONNXPreprocessing:
    def test_letterbox_padding_and_offsets_match(self):
        detector = ONNXDetector(input_size=(640, 640))
        frame = np.full((360, 640, 3), 255, dtype=np.uint8)

        tensor, scale, pad_w, pad_h = detector._preprocess(frame)

        assert tensor.shape == (1, 3, 640, 640)
        assert scale == 1.0
        assert pad_w == 0
        assert pad_h == 140
        assert np.allclose(tensor[0, :, 0, 0], 114 / 255)
        assert np.allclose(tensor[0, :, 140, 0], 1.0)


class TestTTCProxy:
    """Tests for TTC proxy calculation."""

    def test_ttc_proxy_approaching(self):
        """Object approaching - area increasing."""
        track = TrackState(
            track_id=1,
            bbox_xywh=(320, 240, 50, 100),
            history=(
                (320, 240, 20, 40),  # frame -4: area=800
                (320, 240, 25, 50),  # frame -3: area=1250
                (320, 240, 32, 64),  # frame -2: area=2048
                (320, 240, 40, 80),  # frame -1: area=3200
                (320, 240, 50, 100),  # frame 0: area=5000
            ),
        )
        ttc = calculate_ttc_proxy(track, (480, 640), fps=30.0)
        assert ttc is not None
        assert ttc > 0
        # Area growing ~1000/frame, current=5000 -> ~5 frames -> ~0.17s
        assert ttc < 1.0  # Should be critical

    def test_ttc_proxy_receding(self):
        """Object receding - area decreasing."""
        track = TrackState(
            track_id=1,
            bbox_xywh=(320, 240, 100, 50),
            history=(
                (320, 240, 100, 100),  # frame -2: area=10000
                (320, 240, 80, 80),  # frame -1: area=6400
                (320, 240, 60, 60),  # frame 0: area=3600
            ),
        )
        ttc = calculate_ttc_proxy(track, (480, 640), fps=30.0)
        assert ttc is None or ttc == float("inf")

    def test_ttc_proxy_insufficient_history(self):
        """Less than 3 history points returns None."""
        track = TrackState(
            track_id=1,
            bbox_xywh=(320, 240, 50, 50),
            history=(  # Only 2 points
                (320, 240, 40, 40),
                (320, 240, 50, 50),
            ),
        )
        ttc = calculate_ttc_proxy(track, (480, 640), fps=30.0)
        assert ttc is None


class TestRiskClassification:
    """Tests for risk severity classification."""

    def test_critical_ttc(self):
        sev = classify_risk(1.0, 0.0, [])  # 1s < 1.5s critical
        assert sev == RiskSeverity.CRITICAL

    def test_high_ttc(self):
        sev = classify_risk(2.0, 0.0, [])  # 2s < 3s high
        assert sev == RiskSeverity.HIGH

    def test_medium_ttc(self):
        sev = classify_risk(4.0, 0.0, [])  # 4s < 5s medium
        assert sev == RiskSeverity.MEDIUM

    def test_low_ttc(self):
        sev = classify_risk(10.0, 0.0, [])  # 10s > 5s low
        assert sev == RiskSeverity.LOW

    def test_zone_escalation_low_to_medium(self):
        sev = classify_risk(10.0, 0.8, [])  # Low TTC but high zone overlap
        assert sev == RiskSeverity.MEDIUM

    def test_zone_escalation_medium_to_high(self):
        sev = classify_risk(4.0, 0.8, [])  # Medium TTC + zone -> HIGH
        assert sev == RiskSeverity.HIGH

    def test_zone_escalation_high_to_critical(self):
        sev = classify_risk(2.0, 0.8, [])  # High TTC + zone -> CRITICAL
        assert sev == RiskSeverity.CRITICAL


class TestByteTracker:
    """Tests for ByteTracker behavior."""

    def test_default_match_threshold_preserves_moving_track(self):
        """The default match cost should permit ordinary frame-to-frame motion."""
        tracker = ByteTracker(match_thresh=0.8)
        first = Detection(0, "person", 0.9, (100, 100, 150, 200), (125, 150, 50, 100))
        moved = Detection(0, "person", 0.9, (120, 100, 170, 200), (145, 150, 50, 100))

        first_tracks = tracker.update(FrameDetections(0, 0, (first,), 10.0))
        track_id = next(iter(first_tracks))
        moved_tracks = tracker.update(FrameDetections(1, 33, (moved,), 10.0))

        assert len(moved_tracks) == 1
        assert moved_tracks[track_id].hits == 2
        assert moved_tracks[track_id].time_since_update == 0

    def test_simple_track_persistence(self):
        """Single detection should create and maintain track."""
        tracker = ByteTracker(
            high_thresh=0.5,
            low_thresh=0.1,
            match_thresh=0.5,
            track_buffer=30,
        )

        # Frame 1: detection
        det = Detection(
            class_id=0,
            class_name="person",
            confidence=0.9,
            bbox_xyxy=(100, 100, 150, 200),
            bbox_xywh=(125, 150, 50, 100),
        )
        frame_dets = FrameDetections(0, 0, (det,), 10.0)
        tracks = tracker.update(frame_dets)

        assert len(tracks) == 1
        track_id = list(tracks.keys())[0]
        assert tracks[track_id].hits == 1
        assert tracks[track_id].time_since_update == 0

        # Frame 2: same detection (simulated)
        det2 = Detection(
            class_id=0,
            class_name="person",
            confidence=0.9,
            bbox_xyxy=(105, 105, 155, 205),
            bbox_xywh=(130, 155, 50, 100),
        )
        frame_dets2 = FrameDetections(1, 33, (det2,), 10.0)
        tracks = tracker.update(frame_dets2)

        assert track_id in tracks
        assert tracks[track_id].hits == 2
        assert tracks[track_id].time_since_update == 0

    def test_track_lost_after_buffer(self):
        """Track should be removed after track_buffer missed frames."""
        tracker = ByteTracker(
            high_thresh=0.5,
            low_thresh=0.1,
            match_thresh=0.5,
            track_buffer=5,  # Short buffer for test
        )

        det = Detection(
            class_id=0,
            class_name="person",
            confidence=0.9,
            bbox_xyxy=(100, 100, 150, 200),
            bbox_xywh=(125, 150, 50, 100),
        )
        frame_dets = FrameDetections(0, 0, (det,), 10.0)
        tracks = tracker.update(frame_dets)
        track_id = list(tracks.keys())[0]

        # Miss track_buffer frames (5 frames to reach time_since_update=5)
        for i in range(5):
            empty = FrameDetections(i + 1, (i + 1) * 33, (), 0.0)
            tracker.update(empty)

        # Track should be gone after buffer exceeded (time_since_update >= track_buffer)
        assert track_id not in tracker.tracks

    def test_two_tracks_separate(self):
        """Two well-separated detections should create two tracks."""
        tracker = ByteTracker(match_thresh=0.5)  # Lower threshold for test

        det1 = Detection(0, "person", 0.9, (100, 100, 150, 200), (125, 150, 50, 100))
        det2 = Detection(0, "person", 0.9, (400, 100, 450, 200), (425, 150, 50, 100))
        frame_dets = FrameDetections(0, 0, (det1, det2), 10.0)
        tracks = tracker.update(frame_dets)

        assert len(tracks) == 2

        # Next frame with both - same positions (perfect match)
        det1b = Detection(0, "person", 0.9, (100, 100, 150, 200), (125, 150, 50, 100))
        det2b = Detection(0, "person", 0.9, (400, 100, 450, 200), (425, 150, 50, 100))
        frame_dets2 = FrameDetections(1, 33, (det1b, det2b), 10.0)
        tracks = tracker.update(frame_dets2)

        assert len(tracks) == 2


class TestLightingClassifier:
    """Tests for lighting condition classification."""

    def test_day_classification(self):
        # Bright frame
        frame = np.full((100, 100, 3), 200, dtype=np.uint8)
        classifier = LightingClassifier(day_threshold=120, dusk_threshold=60, night_threshold=30)
        lighting, lum = classifier.classify(frame)
        assert lighting == LightingCondition.DAY
        assert lum == 200

    def test_dusk_classification(self):
        frame = np.full((100, 100, 3), 80, dtype=np.uint8)
        classifier = LightingClassifier(day_threshold=120, dusk_threshold=60, night_threshold=30)
        lighting, lum = classifier.classify(frame)
        assert lighting == LightingCondition.DUSK

    def test_night_classification(self):
        frame = np.full((100, 100, 3), 20, dtype=np.uint8)
        classifier = LightingClassifier(day_threshold=120, dusk_threshold=60, night_threshold=30)
        lighting, lum = classifier.classify(frame)
        assert lighting == LightingCondition.NIGHT

    def test_grayscale_input(self):
        frame = np.full((100, 100), 100, dtype=np.uint8)
        classifier = LightingClassifier()
        lighting, lum = classifier.classify(frame)
        assert lighting == LightingCondition.DUSK  # 100 < 120, > 60


class TestIncidentBuilder:
    """Tests for incident aggregation and deduplication."""

    def test_single_incident_creation(self):
        """Track exceeding severity threshold creates incident."""
        builder = IncidentBuilder(
            min_severity=RiskSeverity.MEDIUM,
            min_duration_frames=3,
        )

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        risk = type(
            "Risk",
            (),
            {
                "track_id": 1,
                "vru_class": "person",
                "ttc_sec": 2.0,
                "zone_overlap": 0.5,
                "severity": RiskSeverity.HIGH,
                "bbox_xyxy": (100, 100, 200, 300),
                "is_in_zone": True,
            },
        )()

        # Frames 0-4: track active with HIGH severity
        for i in range(5):
            builder.process_frame(i, i * 33, frame, [risk], LightingCondition.DAY, 150)

        # Frame 5: track lost
        final = builder.force_finalize_all()
        assert len(final) == 1
        inc = final[0]
        assert inc.track_id == 1
        assert inc.severity == RiskSeverity.HIGH
        assert inc.vru_class == "person"
        # Duration includes all frames with severity >= min_severity
        assert inc.duration_frames >= 3

    def test_low_severity_no_incident(self):
        """Severity below threshold should not create incident."""
        builder = IncidentBuilder(
            min_severity=RiskSeverity.HIGH,
            min_duration_frames=3,
        )

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        risk = type(
            "Risk",
            (),
            {
                "track_id": 1,
                "vru_class": "person",
                "ttc_sec": 10.0,
                "zone_overlap": 0.0,
                "severity": RiskSeverity.LOW,
                "bbox_xyxy": (100, 100, 200, 300),
                "is_in_zone": False,
            },
        )()

        for i in range(5):
            builder.process_frame(i, i * 33, frame, [risk], LightingCondition.DAY, 150)

        final = builder.force_finalize_all()
        assert len(final) == 0

    def test_short_duration_no_incident(self):
        """Track shorter than min_duration_frames should not create incident."""
        builder = IncidentBuilder(
            min_severity=RiskSeverity.MEDIUM,
            min_duration_frames=10,
        )

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        risk = type(
            "Risk",
            (),
            {
                "track_id": 1,
                "vru_class": "person",
                "ttc_sec": 2.0,
                "zone_overlap": 0.5,
                "severity": RiskSeverity.HIGH,
                "bbox_xyxy": (100, 100, 200, 300),
                "is_in_zone": True,
            },
        )()

        for i in range(5):  # Only 5 frames < 10 minimum
            builder.process_frame(i, i * 33, frame, [risk], LightingCondition.DAY, 150)

        final = builder.force_finalize_all()
        assert len(final) == 0

    def test_severity_drop_finalizes(self):
        """Severity dropping below threshold should finalize incident."""
        from visioncore.perception.tracker_risk import TrackRisk

        builder = IncidentBuilder(
            min_severity=RiskSeverity.HIGH,
            min_duration_frames=3,
        )

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Frames 0-3: HIGH severity (4 frames, > min_duration_frames=3)
        risk_high = TrackRisk(
            track_id=1,
            vru_class="person",
            ttc_sec=2.0,
            zone_overlap=0.5,
            severity=RiskSeverity.HIGH,
            bbox_xyxy=(100, 100, 200, 300),
            is_in_zone=True,
        )

        for i in range(4):
            completed = builder.process_frame(
                i, i * 33, frame, [risk_high], LightingCondition.DAY, 150
            )
            assert len(completed) == 0  # No completions during HIGH severity

        # Frame 4: severity drops to MEDIUM (below threshold)
        risk_med = TrackRisk(
            track_id=1,
            vru_class="person",
            ttc_sec=5.0,
            zone_overlap=0.2,
            severity=RiskSeverity.MEDIUM,
            bbox_xyxy=(100, 100, 200, 300),
            is_in_zone=False,
        )

        completed = builder.process_frame(4, 4 * 33, frame, [risk_med], LightingCondition.DAY, 150)

        # Should have finalized at frame 4 when severity dropped
        assert len(completed) == 1
        inc = completed[0]
        assert inc.track_id == 1
        assert inc.severity == RiskSeverity.HIGH
        assert inc.duration_frames >= 3

    def test_multiple_tracks_separate_incidents(self):
        """Two tracks should create two separate incidents."""
        builder = IncidentBuilder(min_severity=RiskSeverity.MEDIUM, min_duration_frames=3)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        risk1 = type(
            "Risk",
            (),
            {
                "track_id": 1,
                "vru_class": "person",
                "ttc_sec": 2.0,
                "zone_overlap": 0.5,
                "severity": RiskSeverity.HIGH,
                "bbox_xyxy": (100, 100, 200, 300),
                "is_in_zone": True,
            },
        )()

        risk2 = type(
            "Risk",
            (),
            {
                "track_id": 2,
                "vru_class": "bicycle",
                "ttc_sec": 1.5,
                "zone_overlap": 0.8,
                "severity": RiskSeverity.CRITICAL,
                "bbox_xyxy": (400, 100, 500, 300),
                "is_in_zone": True,
            },
        )()

        for i in range(5):
            builder.process_frame(i, i * 33, frame, [risk1, risk2], LightingCondition.DAY, 150)

        final = builder.force_finalize_all()
        assert len(final) == 2
        track_ids = {inc.track_id for inc in final}
        assert track_ids == {1, 2}


class TestRiskEngine:
    """Tests for risk assessment engine."""

    def test_assess_tracks_basic(self):
        engine = RiskEngine(fps=30.0)

        track = TrackState(
            track_id=1,
            bbox_xywh=(320, 240, 50, 100),
            history=tuple((320, 240, 20 + i * 5, 40 + i * 10) for i in range(5)),
        )
        tracks = {1: track}

        det = Detection(0, "person", 0.9, (300, 200, 350, 300), (325, 250, 50, 100))
        frame_dets = FrameDetections(0, 0, (det,), 10.0)

        risks = engine.assess_tracks(tracks, frame_dets, (480, 640))
        assert len(risks) == 1
        assert risks[0].track_id == 1
        assert risks[0].vru_class == "person"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
