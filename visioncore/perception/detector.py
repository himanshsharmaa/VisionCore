"""
YOLOv8 Detector for VRU Classes (person, bicycle, motorcycle).
Supports both PyTorch and ONNX Runtime backends for production deployment.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
from ultralytics import YOLO

from visioncore.config import settings


@dataclass(frozen=True, slots=True)
class Detection:
    """Single detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # x1, y1, x2, y2
    bbox_xywh: tuple[float, float, float, float]  # x, y, w, h (center format)

    @property
    def area(self) -> float:
        """Bounding box area in pixels."""
        _, _, w, h = self.bbox_xywh
        return w * h

    @property
    def center(self) -> tuple[float, float]:
        """Bounding box center (x, y)."""
        x, y, _, _ = self.bbox_xywh
        return (x, y)


@dataclass(frozen=True, slots=True)
class FrameDetections:
    """All detections for a single frame."""
    frame_idx: int
    timestamp_ms: float
    detections: tuple[Detection, ...]
    inference_time_ms: float

    @property
    def vru_detections(self) -> tuple[Detection, ...]:
        """Filter to VRU classes only."""
        return tuple(d for d in self.detections if d.class_id in settings.yolo.vru_class_ids)


class DetectorBackend(Protocol):
    """Protocol for detector backends."""

    def predict(self, frame: np.ndarray) -> FrameDetections:
        """Run inference on a single frame."""
        ...

    def warmup(self, frame_shape: tuple[int, int]) -> None:
        """Warm up the model with a dummy frame."""
        ...


class PyTorchDetector:
    """YOLOv8 detector using PyTorch backend (ultralytics)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: Literal["cpu", "cuda", "mps", "auto"] = "auto",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ):
        self.model_path = Path(model_path or settings.yolo.model_path)
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self._model: YOLO | None = None
        self._class_names: dict[int, str] = {}

    def _load_model(self) -> None:
        """Lazy load the YOLO model."""
        if self._model is None:
            self._model = YOLO(str(self.model_path))
            self._model.to(self.device if self.device != "auto" else None)
            self._class_names = self._model.names

    def warmup(self, frame_shape: tuple[int, int]) -> None:
        """Warm up with a dummy frame."""
        self._load_model()
        h, w = frame_shape[:2]
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        _ = self.predict(dummy)

    def predict(self, frame: np.ndarray) -> FrameDetections:
        """Run inference on a single frame."""
        self._load_model()
        assert self._model is not None

        start = time.perf_counter()
        results = self._model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
            device=self.device if self.device != "auto" else None,
        )[0]
        inference_time_ms = (time.perf_counter() - start) * 1000

        detections = []
        if results.boxes is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            class_ids = results.boxes.cls.cpu().numpy().astype(int)

            for bbox_xyxy, conf, class_id in zip(boxes, confs, class_ids, strict=False):
                x1, y1, x2, y2 = bbox_xyxy
                w = x2 - x1
                h = y2 - y1
                cx = x1 + w / 2
                cy = y1 + h / 2

                class_name = self._class_names.get(class_id, f"class_{class_id}")

                detections.append(Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(conf),
                    bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    bbox_xywh=(float(cx), float(cy), float(w), float(h)),
                ))

        return FrameDetections(
            frame_idx=0,  # Set by caller
            timestamp_ms=0.0,  # Set by caller
            detections=tuple(detections),
            inference_time_ms=inference_time_ms,
        )


class ONNXDetector:
    """YOLOv8 detector using ONNX Runtime for faster CPU inference."""

    def __init__(
        self,
        onnx_path: str | Path | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: tuple[int, int] = (640, 640),
    ):
        self.onnx_path = Path(onnx_path or settings.yolo.onnx_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size  # (width, height)
        self._session = None
        self._input_name: str = ""
        self._class_names = {0: "person", 1: "bicycle", 3: "motorcycle"}

    def _load_session(self) -> None:
        """Lazy load ONNX Runtime session."""
        if self._session is None:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")

            self._session = ort.InferenceSession(
                str(self.onnx_path),
                providers=providers,
            )
            self._input_name = self._session.get_inputs()[0].name

    def warmup(self, frame_shape: tuple[int, int]) -> None:
        """Warm up with a dummy frame."""
        self._load_session()
        h, w = frame_shape[:2]
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        _ = self.predict(dummy)

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Preprocess frame for ONNX inference (letterbox resize)."""
        h, w = frame.shape[:2]
        target_w, target_h = self.input_size

        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        padded = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        pad_w = (target_w - new_w) // 2
        pad_h = (target_h - new_h) // 2
        padded[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized

        padded = padded.transpose(2, 0, 1).astype(np.float32) / 255.0
        padded = np.expand_dims(padded, 0)

        return padded, scale, pad_w, pad_h

    def _postprocess(
        self,
        outputs: np.ndarray,
        scale: float,
        pad_w: int,
        pad_h: int,
        orig_w: int,
        orig_h: int,
    ) -> list[Detection]:
        """Post-process ONNX outputs to detections."""
        # outputs shape: (1, num_classes + 4, num_boxes) for YOLOv8
        # Transpose to (num_boxes, num_classes + 4)
        predictions = outputs[0].T

        # Filter by confidence
        confidences = predictions[:, 4:]
        max_conf = np.max(confidences, axis=1)
        class_ids = np.argmax(confidences, axis=1)

        mask = max_conf >= self.conf_threshold
        predictions = predictions[mask]
        max_conf = max_conf[mask]
        class_ids = class_ids[mask]

        if len(predictions) == 0:
            return []

        # Extract boxes (cx, cy, w, h) -> (x1, y1, x2, y2)
        boxes = predictions[:, :4]
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]

        # Undo letterbox padding and scaling
        cx = (cx - pad_w) / scale
        cy = (cy - pad_h) / scale
        w = w / scale
        h = h / scale

        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        # Clip to image bounds
        x1 = np.clip(x1, 0, orig_w)
        y1 = np.clip(y1, 0, orig_h)
        x2 = np.clip(x2, 0, orig_w)
        y2 = np.clip(y2, 0, orig_h)

        # NMS would go here - simplified for now
        detections = []
        for i in range(len(predictions)):
            class_id = int(class_ids[i])
            if class_id not in settings.yolo.vru_class_ids:
                continue

            class_name = self._class_names.get(class_id, f"class_{class_id}")

            detections.append(Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=float(max_conf[i]),
                bbox_xyxy=(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
                bbox_xywh=(float(cx[i]), float(cy[i]), float(w[i]), float(h[i])),
            ))

        return detections

    def predict(self, frame: np.ndarray) -> FrameDetections:
        """Run inference on a single frame."""
        self._load_session()
        assert self._session is not None

        orig_h, orig_w = frame.shape[:2]

        start = time.perf_counter()
        input_tensor, scale, pad_w, pad_h = self._preprocess(frame)
        outputs = self._session.run(None, {self._input_name: input_tensor})
        inference_time_ms = (time.perf_counter() - start) * 1000

        detections = self._postprocess(
            outputs[0], scale, pad_w, pad_h, orig_w, orig_h
        )

        return FrameDetections(
            frame_idx=0,
            timestamp_ms=0.0,
            detections=tuple(detections),
            inference_time_ms=inference_time_ms,
        )


def create_detector(
    backend: Literal["pytorch", "onnx"] = "pytorch",
    **kwargs,
) -> DetectorBackend:
    """Factory function to create detector backend."""
    if backend == "pytorch":
        # Filter kwargs for PyTorchDetector
        pytorch_kwargs = {k: v for k, v in kwargs.items()
                          if k in ('model_path', 'device', 'conf_threshold', 'iou_threshold')}
        return PyTorchDetector(**pytorch_kwargs)
    elif backend == "onnx":
        # Filter kwargs for ONNXDetector
        onnx_kwargs = {k: v for k, v in kwargs.items()
                       if k in ('onnx_path', 'conf_threshold', 'iou_threshold', 'input_size')}
        return ONNXDetector(**onnx_kwargs)
    else:
        raise ValueError(f"Unknown backend: {backend}. Use 'pytorch' or 'onnx'.")


if __name__ == "__main__":
    """Quick test with webcam or sample."""
    import sys

    backend = "pytorch"
    if len(sys.argv) > 1:
        backend = sys.argv[1]

    print(f"Testing {backend} detector...")
    detector = create_detector(backend=backend)
    detector.warmup((480, 640))

    # Test with dummy frame
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = detector.predict(frame)
    print(f"Inference time: {result.inference_time_ms:.2f}ms")
    print(f"Detections: {len(result.detections)}")
    for det in result.detections:
        print(f"  {det.class_name}: {det.confidence:.3f} @ {det.bbox_xyxy}")
