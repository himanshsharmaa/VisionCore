"""
CLI Runner for VisionCore Perception Pipeline.

Process video files through the full detection -> tracking -> risk -> incident pipeline.
Outputs structured Incident JSON records and annotated keyframes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from visioncore.config import settings
from visioncore.perception.detector import FrameDetections, create_detector
from visioncore.perception.lighting import (
    Incident,
    IncidentBuilder,
    LightingClassifier,
)
from visioncore.perception.tracker_risk import (
    ByteTracker,
    RiskEngine,
    RiskSeverity,
    draw_risk_annotations,
)


class Pipeline:
    """Full perception pipeline: detect -> track -> risk -> incident."""

    def __init__(
        self,
        detector_backend: Literal["pytorch", "onnx"] = "pytorch",
        min_incident_severity: RiskSeverity = RiskSeverity.MEDIUM,
        min_incident_frames: int = 5,
        save_annotated_video: bool = False,
        output_dir: str | Path = "artifacts",
    ):
        self.detector_backend = detector_backend
        self.min_incident_severity = min_incident_severity
        self.min_incident_frames = min_incident_frames
        self.save_annotated_video = save_annotated_video
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Components
        self.detector = None
        self.tracker = None
        self.risk_engine = None
        self.lighting_classifier = None
        self.incident_builder = None

        # Video writer
        self.video_writer = None

    def initialize(self, frame_shape: tuple[int, int]) -> None:
        """Initialize all components with first frame shape."""
        h, w = frame_shape

        print(f"Initializing pipeline with frame size: {w}x{h}")
        print(f"  Detector backend: {self.detector_backend}")

        # Detector
        self.detector = create_detector(
            backend=self.detector_backend,
            device=settings.yolo.device,
        )
        self.detector.warmup((h, w))

        # Tracker
        self.tracker = ByteTracker(
            high_thresh=settings.bytetrack.high_thresh,
            low_thresh=settings.bytetrack.low_thresh,
            match_thresh=settings.bytetrack.match_thresh,
            track_buffer=settings.bytetrack.track_buffer,
        )

        # Risk engine
        self.risk_engine = RiskEngine(
            danger_zone=settings.risk.danger_zone_polygon,
            fps=30.0,
        )

        # Lighting
        self.lighting_classifier = LightingClassifier(
            day_threshold=settings.lighting.day_threshold,
            dusk_threshold=settings.lighting.dusk_threshold,
            night_threshold=settings.lighting.night_threshold,
        )

        # Incident builder
        self.incident_builder = IncidentBuilder(
            min_severity=self.min_incident_severity,
            min_duration_frames=self.min_incident_frames,
            keyframe_dir=self.output_dir / "keyframes",
        )

    def process_video(
        self,
        video_path: str | Path,
        max_frames: int | None = None,
    ) -> list[Incident]:
        """Process entire video file."""
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Video: {video_path.name}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.1f}")
        print(f"  Total frames: {total_frames}")

        # Initialize with first frame
        ret, first_frame = cap.read()
        if not ret:
            raise RuntimeError("Cannot read first frame")

        self.initialize((height, width))

        # Setup annotated video writer
        if self.save_annotated_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_path = self.output_dir / f"{video_path.stem}_annotated.mp4"
            self.video_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
            print(f"  Annotated output: {out_path}")

        all_incidents = []
        frame_idx = 0
        process_start = time.perf_counter()

        try:
            while True:
                if max_frames and frame_idx >= max_frames:
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                timestamp_ms = frame_idx * (1000.0 / fps)

                # Run pipeline
                incidents = self.process_frame(frame_idx, timestamp_ms, frame, fps)
                all_incidents.extend(incidents)

                # Write annotated frame
                if self.video_writer is not None:
                    # Get latest risks for annotation
                    tracks = self.tracker.tracks
                    risks = self.risk_engine.assess_tracks(
                        tracks, self._last_detections, (height, width)
                    )
                    annotated = draw_risk_annotations(frame, risks)
                    self.video_writer.write(annotated)

                frame_idx += 1

                # Progress
                if frame_idx % 30 == 0:
                    elapsed = time.perf_counter() - process_start
                    progress = frame_idx / total_frames * 100 if total_frames > 0 else 0
                    print(
                        f"  Progress: {frame_idx}/{total_frames} ({progress:.1f}%) "
                        f"- {elapsed:.1f}s elapsed"
                    )

        finally:
            cap.release()
            if self.video_writer is not None:
                self.video_writer.release()

        # Finalize any remaining incidents
        final = self.incident_builder.force_finalize_all()
        all_incidents.extend(final)

        elapsed = time.perf_counter() - process_start
        print(f"\nProcessing complete in {elapsed:.1f}s")
        print(f"  Frames processed: {frame_idx}")
        print(f"  Effective FPS: {frame_idx / elapsed:.1f}")
        print(f"  Incidents generated: {len(all_incidents)}")

        return all_incidents

    def process_frame(
        self,
        frame_idx: int,
        timestamp_ms: float,
        frame: np.ndarray,
        fps: float,
    ) -> list[Incident]:
        """Process single frame through full pipeline."""
        h, w = frame.shape[:2]

        # 1. Detection
        detections = self.detector.predict(frame)
        detections = FrameDetections(
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            detections=detections.detections,
            inference_time_ms=detections.inference_time_ms,
        )
        self._last_detections = detections

        # 2. Tracking
        tracks = self.tracker.update(detections)

        # 3. Risk assessment
        risks = self.risk_engine.assess_tracks(tracks, detections, (h, w))

        # 4. Lighting classification
        lighting, mean_lum = self.lighting_classifier.classify(frame)

        # 5. Incident building
        incidents = self.incident_builder.process_frame(
            frame_idx, timestamp_ms, frame, risks, lighting, mean_lum
        )

        return incidents

    def save_incidents_json(self, incidents: list[Incident], output_path: Path) -> None:
        """Save incidents to JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = [inc.to_dict() for inc in incidents]
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved {len(incidents)} incidents to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="VisionCore Perception Pipeline CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "video",
        type=str,
        help="Path to input video file (.mp4, .avi, etc.)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["pytorch", "onnx"],
        default="pytorch",
        help="Detector backend",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Output directory for keyframes and JSON",
    )
    parser.add_argument(
        "--min-severity",
        type=str,
        choices=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        default="MEDIUM",
        help="Minimum severity to create incident",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=5,
        help="Minimum frames for incident duration",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process (for testing)",
    )
    parser.add_argument(
        "--save-annotated",
        action="store_true",
        help="Save annotated video output",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Custom output JSON path",
    )

    args = parser.parse_args()

    try:
        pipeline = Pipeline(
            detector_backend=args.backend,
            min_incident_severity=RiskSeverity[args.min_severity],
            min_incident_frames=args.min_frames,
            save_annotated_video=args.save_annotated,
            output_dir=args.output_dir,
        )

        incidents = pipeline.process_video(args.video, max_frames=args.max_frames)

        # Save incidents JSON
        if args.output_json:
            output_json = Path(args.output_json)
        else:
            output_json = Path(args.output_dir) / "incidents.json"
        pipeline.save_incidents_json(incidents, output_json)

        # Print summary
        print("\n=== Incident Summary ===")
        for inc in incidents:
            ttc = f"{inc.min_ttc_sec:.1f}s" if inc.min_ttc_sec else "N/A"
            print(
                f"  {inc.event_id} | {inc.vru_class} | "
                f"track#{inc.track_id} | {inc.severity.value} | "
                f"TTC={ttc} | {inc.keyframe_path}"
            )

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
