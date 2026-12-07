"""
Pure ONNX YOLOv8 Detector for VisionCore Portable Viva Mode.

Uses only onnxruntime (CPUExecutionProvider), OpenCV, and NumPy.
Zero PyTorch, Ultralytics, Sentence-Transformers, MongoDB, or Qdrant dependencies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import onnxruntime as ort

try:
    import streamlit as st
except ImportError:  # Allows non-Streamlit CLI/test usage
    st = None  # type: ignore[assignment]

VRU_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    3: "motorcycle",
}

VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    5: "bus",
    7: "truck",
}

ROAD_SAFETY_CLASSES: dict[int, str] = {**VRU_CLASSES, **VEHICLE_CLASSES}
ROAD_SAFETY_CLASS_IDS = tuple(ROAD_SAFETY_CLASSES.keys())


@dataclass(frozen=True, slots=True)
class Detection:
    """Single road-safety detection mapped back to original frame pixel coordinates."""

    class_id: int
    class_name: str
    category: Literal["VRU", "VEHICLE"]
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    bbox_xywh: tuple[float, float, float, float]  # (cx, cy, w, h)

    @property
    def center(self) -> tuple[float, float]:
        return (self.bbox_xywh[0], self.bbox_xywh[1])

    @property
    def area(self) -> float:
        return max(0.0, self.bbox_xywh[2]) * max(0.0, self.bbox_xywh[3])

    @property
    def aspect_ratio(self) -> float:
        w, h = self.bbox_xywh[2], self.bbox_xywh[3]
        return w / h if h > 1e-6 else 0.0


@dataclass(frozen=True, slots=True)
class FrameDetections:
    """All filtered road-safety detections for a single frame."""

    frame_idx: int
    timestamp_sec: float
    detections: tuple[Detection, ...]
    inference_time_ms: float

    @property
    def vru_count(self) -> int:
        return sum(1 for d in self.detections if d.category == "VRU")

    @property
    def vehicle_count(self) -> int:
        return sum(1 for d in self.detections if d.category == "VEHICLE")


def _build_ort_session(model_path: str) -> ort.InferenceSession:
    """Create an optimized CPUExecutionProvider ONNX Runtime session."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        model_path,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


if st is not None:

    @st.cache_resource(show_spinner="Loading YOLOv8n ONNX model on CPU...")
    def _cached_ort_session(model_path: str) -> ort.InferenceSession:
        return _build_ort_session(model_path)

else:

    def _cached_ort_session(model_path: str) -> ort.InferenceSession:
        return _build_ort_session(model_path)


def _in_streamlit_runtime() -> bool:
    """Return True only when executing inside an active Streamlit script run."""
    if st is None:
        return False
    try:
        return bool(st.runtime.exists())
    except Exception:
        return False


def _bbox_iou_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


class ONNXYOLODetector:
    """
    Portable YOLOv8n detector powered by onnxruntime CPUExecutionProvider.

    Handles aspect-ratio-preserving 640x640 letterboxing, BGR->RGB conversion,
    (1, 84, 8400) -> (8400, 84) tensor decoding, road-safety class filtering,
    cv2.dnn.NMSBoxes suppression, and exact un-letterboxing back to frame space.
    """

    def __init__(
        self,
        model_path: str | Path = "models/yolov8n.onnx",
        conf_threshold: float = 0.32,
        nms_iou_threshold: float = 0.45,
        input_size: int = 640,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.input_size = int(input_size)
        self._session: ort.InferenceSession | None = None
        self._input_name: str = ""
        self._output_name: str = ""

    def _ensure_session(self) -> ort.InferenceSession:
        if self._session is not None:
            return self._session

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found at '{self.model_path}'. "
                "Run 'python scripts/prepare_viva_model.py' on a build PC first."
            )

        resolved = str(self.model_path.resolve())
        if _in_streamlit_runtime():
            self._session = _cached_ort_session(resolved)
        else:
            self._session = _build_ort_session(resolved)

        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        return self._session

    def preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """
        Letterbox-resize BGR frame to (1, 3, input_size, input_size) float32 RGB [0, 1].

        Returns:
            (tensor, scale, pad_x, pad_y)
        """
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image array (H, W, 3).")

        orig_h, orig_w = frame_bgr.shape[:2]
        target = self.input_size

        scale = min(target / float(orig_w), target / float(orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((target, target, 3), 114, dtype=np.uint8)
        pad_x = (target - new_w) // 2
        pad_y = (target - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        nchw = np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)
        return nchw, scale, pad_x, pad_y

    def postprocess(
        self,
        raw_output: np.ndarray,
        scale: float,
        pad_x: int,
        pad_y: int,
        orig_w: int,
        orig_h: int,
        conf_threshold: float | None = None,
    ) -> list[Detection]:
        """Decode (1, 84, 8400) YOLOv8 output, filter classes, run NMS, and un-letterbox."""
        conf_thresh = self.conf_threshold if conf_threshold is None else float(conf_threshold)

        preds = np.squeeze(raw_output, axis=0) if raw_output.ndim == 3 else raw_output
        if preds.ndim != 2:
            raise ValueError(f"Unexpected YOLOv8 ONNX output shape: {raw_output.shape}")
        # Standard YOLOv8 ONNX shape is (84, 8400); transpose to (8400, 84)
        if preds.shape[0] < preds.shape[1] and preds.shape[0] in (84, 85):
            preds = preds.T

        boxes_cxcywh = preds[:, :4]
        class_probs = preds[:, 4:]

        class_ids = np.argmax(class_probs, axis=1)
        confidences = class_probs[np.arange(class_probs.shape[0]), class_ids]

        valid_mask = (confidences >= conf_thresh) & np.isin(class_ids, ROAD_SAFETY_CLASS_IDS)
        if not np.any(valid_mask):
            return []

        boxes_cxcywh = boxes_cxcywh[valid_mask]
        confidences = confidences[valid_mask]
        class_ids = class_ids[valid_mask]

        # Un-letterbox back to original frame pixel space
        cx = (boxes_cxcywh[:, 0] - pad_x) / scale
        cy = (boxes_cxcywh[:, 1] - pad_y) / scale
        bw = boxes_cxcywh[:, 2] / scale
        bh = boxes_cxcywh[:, 3] / scale

        x1 = np.clip(cx - bw / 2.0, 0.0, float(orig_w))
        y1 = np.clip(cy - bh / 2.0, 0.0, float(orig_h))
        x2 = np.clip(cx + bw / 2.0, 0.0, float(orig_w))
        y2 = np.clip(cy + bh / 2.0, 0.0, float(orig_h))

        bw = x2 - x1
        bh = y2 - y1
        cx = x1 + bw / 2.0
        cy = y1 + bh / 2.0

        size_mask = (bw >= 2.0) & (bh >= 2.0)
        if not np.any(size_mask):
            return []

        x1, y1, x2, y2 = x1[size_mask], y1[size_mask], x2[size_mask], y2[size_mask]
        cx, cy, bw, bh = cx[size_mask], cy[size_mask], bw[size_mask], bh[size_mask]
        confidences = confidences[size_mask]
        class_ids = class_ids[size_mask]

        # Per-class cv2.dnn.NMSBoxes so riders (person) overlapping motorcycles/bicycles survive
        candidates: list[Detection] = []
        for cls_id in np.unique(class_ids):
            cls_int = int(cls_id)
            cls_idx = np.where(class_ids == cls_id)[0]
            nms_boxes = [[float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])] for i in cls_idx]
            nms_scores = [float(confidences[i]) for i in cls_idx]

            kept = cv2.dnn.NMSBoxes(
                nms_boxes,
                nms_scores,
                conf_thresh,
                self.nms_iou_threshold,
            )
            if kept is None or len(kept) == 0:
                continue

            kept_indices = np.asarray(kept).reshape(-1)
            cls_name = ROAD_SAFETY_CLASSES[cls_int]
            category: Literal["VRU", "VEHICLE"] = "VRU" if cls_int in VRU_CLASSES else "VEHICLE"

            for local_idx in kept_indices:
                i = int(cls_idx[int(local_idx)])
                candidates.append(
                    Detection(
                        class_id=cls_int,
                        class_name=cls_name,
                        category=category,
                        confidence=float(confidences[i]),
                        bbox_xyxy=(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
                        bbox_xywh=(float(cx[i]), float(cy[i]), float(bw[i]), float(bh[i])),
                    )
                )

        # Deduplicate overlapping vehicle-type misclassifications (e.g. SUV tagged car + truck)
        candidates.sort(key=lambda d: d.confidence, reverse=True)
        final: list[Detection] = []
        for det in candidates:
            if det.category == "VEHICLE" and any(
                existing.category == "VEHICLE"
                and _bbox_iou_xyxy(det.bbox_xyxy, existing.bbox_xyxy) > 0.72
                for existing in final
            ):
                continue
            final.append(det)

        return final

    def predict(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int = 0,
        timestamp_sec: float = 0.0,
        conf_threshold: float | None = None,
    ) -> FrameDetections:
        """Run ONNX CPU inference on a single BGR frame."""
        session = self._ensure_session()
        orig_h, orig_w = frame_bgr.shape[:2]

        start = time.perf_counter()
        tensor, scale, pad_x, pad_y = self.preprocess(frame_bgr)
        outputs = session.run([self._output_name], {self._input_name: tensor})
        detections = self.postprocess(
            outputs[0],
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            orig_w=orig_w,
            orig_h=orig_h,
            conf_threshold=conf_threshold,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return FrameDetections(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            detections=tuple(detections),
            inference_time_ms=elapsed_ms,
        )

    def warmup(self, frame_shape: tuple[int, int] = (480, 640)) -> float:
        """Warm up ONNX Runtime CPUExecutionProvider and return warmup latency in ms."""
        h, w = frame_shape[:2]
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        result = self.predict(dummy, frame_idx=0, timestamp_sec=0.0)
        return result.inference_time_ms
