"""
VisionCore CV Evaluation Module.

Measures PyTorch vs ONNX latency, FPS, and sliced VRU recall across
day/dusk/night, small/occluded categories for regression gating.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from visioncore.config import settings
from visioncore.perception.detector import FrameDetections, create_detector
from visioncore.perception.lighting import IncidentBuilder, LightingClassifier, LightingCondition
from visioncore.perception.tracker_risk import ByteTracker, RiskEngine, RiskSeverity


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Latency statistics for a single run."""
    mean_ms: float
    median_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    fps: float


@dataclass(frozen=True, slots=True)
class RecallSlice:
    """Recall metric for a specific slice."""
    slice_name: str
    total_gt: int
    detected: int
    recall: float


@dataclass(frozen=True, slots=True)
class CVBenchmarkResult:
    """Complete CV benchmark result."""
    model: str
    backend: str
    device: str
    latency: LatencyStats
    overall_recall: float
    recall_by_slice: dict[str, float]
    total_frames: int
    total_gt_objects: int
    total_detected: int


class CVEvaluator:
    """
    CV benchmark evaluator supporting PyTorch and ONNX backends.

    Runs inference on labeled video clips and computes:
    - Latency percentiles (p50, p95, p99)
    - FPS
    - Overall and sliced VRU recall
    """

    def __init__(
        self,
        backend: Literal["pytorch", "onnx"] = "pytorch",
        device: Literal["cpu", "cuda", "mps", "auto"] = "auto",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        gt_iou_threshold: float = 0.5,
    ):
        self.backend = backend
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.gt_iou_threshold = gt_iou_threshold

        self.detector = None
        self.tracker = None
        self.risk_engine = None
        self.lighting_classifier = None
        self.incident_builder = None

    def initialize(self, frame_shape: tuple[int, int]) -> None:
        """Initialize all components."""

        h, w = frame_shape

        self.detector = create_detector(
            backend=self.backend,
            device=self.device,
        )
        self.detector.warmup((h, w))

        self.tracker = ByteTracker(
            high_thresh=settings.bytetrack.high_thresh,
            low_thresh=settings.bytetrack.low_thresh,
            match_thresh=settings.bytetrack.match_thresh,
            track_buffer=settings.bytetrack.track_buffer,
        )

        self.risk_engine = RiskEngine(
            danger_zone=settings.risk.danger_zone_polygon,
            fps=30.0,
        )

        self.lighting_classifier = LightingClassifier(
            day_threshold=settings.lighting.day_threshold,
            dusk_threshold=settings.lighting.dusk_threshold,
            night_threshold=settings.lighting.night_threshold,
        )

        self.incident_builder = IncidentBuilder(
            min_severity=RiskSeverity.LOW,  # Count all for recall
            min_duration_frames=1,
        )

    @staticmethod
    def _load_gt_annotations(gt_path: Path) -> dict[int, list[dict]]:
        """
        Load ground truth annotations from JSON file.

        Expected format:
        {
            "frame_0": [
                {"class_id": 0, "bbox": [x1, y1, x2, y2]},
                ...
            ],
            ...
        }
        """
        if gt_path.exists():
            with open(gt_path) as f:
                return json.load(f)
        return {}

    @staticmethod
    def _iou(box1: list[float], box2: list[float]) -> float:
        """Calculate IoU between two boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        inter = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0.0

    def _match_detections_to_gt(
        self,
        detections: FrameDetections,
        gt_boxes: list[dict],
    ) -> tuple[int, int]:
        """
        Match detections to ground truth boxes.

        Returns:
            (matched_count, total_gt_count)
        """
        if not gt_boxes:
            return 0, 0

        vru_dets = [d for d in detections.detections if d.class_id in settings.yolo.vru_class_ids]
        matched_gt = set()

        for det in vru_dets:
            det_box = list(det.bbox_xyxy)
            best_iou = 0.0
            best_gt_idx = -1

            for i, gt in enumerate(gt_boxes):
                if i in matched_gt:
                    continue
                iou = self._iou(det_box, gt["bbox"])
                if iou > best_iou and iou >= self.gt_iou_threshold:
                    best_iou = iou
                    best_gt_idx = i

            if best_gt_idx >= 0:
                matched_gt.add(best_gt_idx)

        return len(matched_gt), len(gt_boxes)

    @staticmethod
    def _classify_slice(lighting: LightingCondition, gt_boxes: list[dict]) -> str:
        """Classify frame into evaluation slice."""
        slices = [lighting.value]

        # Check for small objects (area < 1000 pixels)
        if gt_boxes:
            areas = [(b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]) for b in gt_boxes]
            if any(a < 1000 for a in areas):
                slices.append("small")

        # Check for occluded (heuristic: boxes near edges or overlapping)
        if len(gt_boxes) > 3:
            slices.append("occluded")

        return "+".join(slices)

    def evaluate_video(
        self,
        video_path: str | Path,
        gt_path: str | Path | None = None,
        max_frames: int | None = None,
    ) -> CVBenchmarkResult:
        """Run evaluation on a single video."""
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cv2.CAP_PROP_FRAME_HEIGHT)

        # Load ground truth if available
        gt_annotations = {}
        if gt_path:
            gt_path = Path(gt_path)
            gt_annotations = self._load_gt_annotations(gt_path)

        # Initialize with first frame
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Cannot read first frame")
        self.initialize((height, width))

        latencies = []
        recall_data: dict[str, list[tuple[int, int]]] = {}  # slice -> list of (matched, total)
        frame_idx = 0

        try:
            while True:
                if max_frames and frame_idx >= max_frames:
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                timestamp_ms = frame_idx * (1000.0 / fps)

                # Run detection
                start = time.perf_counter()
                detections = self.detector.predict(frame)
                latency_ms = (time.perf_counter() - start) * 1000
                latencies.append(latency_ms)

                detections = FrameDetections(
                    frame_idx=frame_idx,
                    timestamp_ms=timestamp_ms,
                    detections=detections.detections,
                    inference_time_ms=detections.inference_time_ms,
                )

                # Track
                self.tracker.update(detections)

                # Lighting
                lighting, _ = self.lighting_classifier.classify(frame)

                # Incident building (for pipeline health)
                self.incident_builder.process_frame(
                    frame_idx, timestamp_ms, frame, [], lighting, 0
                )

                # Recall evaluation if GT available
                if gt_annotations:
                    frame_key = f"frame_{frame_idx}"
                    gt_boxes = gt_annotations.get(frame_key, [])
                    matched, total = self._match_detections_to_gt(detections, gt_boxes)

                    slice_name = self._classify_slice(lighting, gt_boxes)
                    if slice_name not in recall_data:
                        recall_data[slice_name] = []
                    recall_data[slice_name].append((matched, total))

                frame_idx += 1

        finally:
            cap.release()

        # Compute latency stats
        latencies_arr = np.array(latencies)
        latency_stats = LatencyStats(
            mean_ms=float(np.mean(latencies_arr)),
            median_ms=float(np.median(latencies_arr)),
            p50_ms=float(np.percentile(latencies_arr, 50)),
            p95_ms=float(np.percentile(latencies_arr, 95)),
            p99_ms=float(np.percentile(latencies_arr, 99)),
            min_ms=float(np.min(latencies_arr)),
            max_ms=float(np.max(latencies_arr)),
            fps=1000.0 / float(np.mean(latencies_arr)) if np.mean(latencies_arr) > 0 else 0.0,
        )

        # Compute recall by slice
        recall_by_slice = {}
        total_matched = 0
        total_gt = 0

        for slice_name, data in recall_data.items():
            matched = sum(d[0] for d in data)
            total = sum(d[1] for d in data)
            recall = matched / total if total > 0 else 0.0
            recall_by_slice[slice_name] = recall
            total_matched += matched
            total_gt += total

        overall_recall = total_matched / total_gt if total_gt > 0 else 0.0

        return CVBenchmarkResult(
            model=settings.yolo.model_path,
            backend=self.backend,
            device=self.device,
            latency=latency_stats,
            overall_recall=overall_recall,
            recall_by_slice=recall_by_slice,
            total_frames=frame_idx,
            total_gt_objects=total_gt,
            total_detected=total_matched,
        )

    async def evaluate_video_async(
        self,
        video_path: str | Path,
        gt_path: str | Path | None = None,
        max_frames: int | None = None,
    ) -> CVBenchmarkResult:
        """Async wrapper for evaluation."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.evaluate_video, video_path, gt_path, max_frames
        )


async def run_cv_benchmark(
    video_gt_pairs: list[tuple[str, str | None]],
    backends: list[str] = None,
    max_frames_per_video: int = 300,
) -> list[CVBenchmarkResult]:
    """
    Run CV benchmarks across multiple videos and backends.

    Args:
        video_gt_pairs: List of (video_path, gt_json_path) tuples
        backends: List of backends to test
        max_frames_per_video: Limit frames per video for speed
    """
    if backends is None:
        backends = ["pytorch", "onnx"]
    results = []

    for backend in backends:
        print(f"\n=== Benchmarking {backend} backend ===")

        for video_path, gt_path in video_gt_pairs:
            print(f"  Evaluating: {video_path}")

            evaluator = CVEvaluator(backend=backend)
            result = await evaluator.evaluate_video_async(
                video_path, gt_path, max_frames_per_video
            )
            results.append(result)

            print(f"    FPS: {result.latency.fps:.1f}")
            print(f"    p50: {result.latency.p50_ms:.1f}ms, p95: {result.latency.p95_ms:.1f}ms, p99: {result.latency.p99_ms:.1f}ms")
            print(f"    Overall Recall: {result.overall_recall:.3f}")
            for slice_name, recall in result.recall_by_slice.items():
                print(f"    {slice_name}: {recall:.3f}")

    return results


def save_benchmark_results(
    results: list[CVBenchmarkResult],
    output_path: str | Path,
) -> None:
    """Save benchmark results to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = []
    for r in results:
        data.append({
            "model": r.model,
            "backend": r.backend,
            "device": r.device,
            "latency": {
                "mean_ms": r.latency.mean_ms,
                "median_ms": r.latency.median_ms,
                "p50_ms": r.latency.p50_ms,
                "p95_ms": r.latency.p95_ms,
                "p99_ms": r.latency.p99_ms,
                "min_ms": r.latency.min_ms,
                "max_ms": r.latency.max_ms,
                "fps": r.latency.fps,
            },
            "overall_recall": r.overall_recall,
            "recall_by_slice": r.recall_by_slice,
            "total_frames": r.total_frames,
            "total_gt_objects": r.total_gt_objects,
            "total_detected": r.total_detected,
        })

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nSaved benchmark results to {output_path}")


if __name__ == "__main__":
    """Run benchmark with sample videos."""
    import argparse

    parser = argparse.ArgumentParser(description="VisionCore CV Benchmark")
    parser.add_argument("--videos", nargs="+", required=True, help="Video files to evaluate")
    parser.add_argument("--gt", nargs="+", help="Ground truth JSON files (optional)")
    parser.add_argument("--backends", nargs="+", default=["pytorch", "onnx"], help="Backends to test")
    parser.add_argument("--max-frames", type=int, default=300, help="Max frames per video")
    parser.add_argument("--output", default="artifacts/eval_cv_results.json", help="Output JSON path")

    args = parser.parse_args()

    gt_list = args.gt or [None] * len(args.videos)
    pairs = list(zip(args.videos, gt_list, strict=False))

    results = asyncio.run(run_cv_benchmark(
        pairs,
        backends=args.backends,
        max_frames_per_video=args.max_frames,
    ))

    save_benchmark_results(results, args.output)
