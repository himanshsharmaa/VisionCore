"""Run VisionCore's detection, tracking, and risk pipeline on a video source."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
from visioncore.config import settings
from visioncore.perception.detector import FrameDetections, create_detector
from visioncore.perception.tracker_risk import (
    ByteTracker,
    RiskEngine,
    draw_risk_annotations,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        help="Process a prerecorded video file instead of opening a webcam",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument(
        "--backend",
        choices=("onnx", "pytorch"),
        default="onnx",
        help="Inference backend (default: onnx)",
    )
    parser.add_argument("--width", type=int, default=640, help="Requested camera width")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.video:
        if not args.video.is_file():
            raise FileNotFoundError(f"Video file not found: {args.video}")
        capture = cv2.VideoCapture(str(args.video))
    else:
        capture = cv2.VideoCapture(args.camera_index)
    if not capture.isOpened():
        capture.release()
        if args.video:
            raise RuntimeError(f"Cannot open video file: {args.video}")
        raise RuntimeError(
            f"Cannot open camera {args.camera_index}. Check camera permissions or try "
            "--camera-index 1."
        )

    if not args.video:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    detector = create_detector(backend=args.backend)
    tracker = ByteTracker(
        high_thresh=settings.bytetrack.high_thresh,
        low_thresh=settings.bytetrack.low_thresh,
        match_thresh=settings.bytetrack.match_thresh,
        track_buffer=settings.bytetrack.track_buffer,
    )
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30.0
    risk_engine = RiskEngine(
        danger_zone=settings.risk.danger_zone_polygon,
        fps=source_fps,
    )

    frame_idx = 0
    started_at = time.perf_counter()
    frame_delay_ms = max(1, round(1000 / source_fps)) if args.video else 1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                if args.video:
                    break
                raise RuntimeError("Camera stopped returning frames.")

            height, width = frame.shape[:2]
            if frame_idx == 0:
                detector.warmup((height, width))

            timestamp_ms = (
                frame_idx * 1000 / source_fps
                if args.video
                else (time.perf_counter() - started_at) * 1000
            )
            predictions = detector.predict(frame)
            detections = FrameDetections(
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                detections=predictions.vru_detections,
                inference_time_ms=predictions.inference_time_ms,
            )
            tracks = tracker.update(detections)
            risks = risk_engine.assess_tracks(tracks, detections, (height, width))
            annotated = frame.copy()
            for detection in detections.detections:
                x1, y1, x2, y2 = map(int, detection.bbox_xyxy)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(
                    annotated,
                    f"{detection.class_name} {detection.confidence:.2f}",
                    (x1, max(y1 - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )
            annotated = draw_risk_annotations(annotated, risks)

            elapsed = max(time.perf_counter() - started_at, 1e-6)
            fps = (frame_idx + 1) / elapsed
            cv2.putText(
                annotated,
                f"{'VIDEO' if args.video else 'CAMERA'} | "
                f"Processed {fps:.1f} FPS | "
                f"{predictions.inference_time_ms:.1f} ms inference",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow("VisionCore Live Video Detection (Q/Esc to quit)", annotated)
            frame_idx += 1

            if cv2.waitKey(frame_delay_ms) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    if args.video and frame_idx == 0:
        raise RuntimeError(f"No video frames could be read from: {args.video}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
