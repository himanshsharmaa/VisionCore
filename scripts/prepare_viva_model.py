"""
Prepare the portable ONNX detection model for VisionCore standalone CPU runtime.

Run once on a machine with PyTorch/Ultralytics installed:
    python scripts/prepare_viva_model.py

Exports yolov8n.pt -> models/yolov8n.onnx with:
    imgsz=640, opset=12, simplify=True, dynamic=False
and verifies the exported ONNX graph and CPUExecutionProvider inference output shape.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def resolve_pt_model(requested_path: Path) -> Path:
    """Locate yolov8n.pt either at the requested path, models/yolov8n.pt, or repo root."""
    candidates = [
        requested_path,
        Path("models/yolov8n.pt"),
        Path("yolov8n.pt"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find YOLOv8 weights at {requested_path}. "
        "Place yolov8n.pt in models/yolov8n.pt or pass --model <path>."
    )


def verify_onnx_model(onnx_path: Path, imgsz: int = 640) -> None:
    """Verify ONNX graph validity and CPU inference output shape (1, 84, 8400)."""
    import numpy as np
    import onnxruntime as ort

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    try:
        import onnx

        model = onnx.load(str(onnx_path))
        onnx.checker.check_model(model)
        opsets = [imp.version for imp in model.opset_import]
        print(f"ONNX check passed. Opset imports: {opsets}")
    except ImportError:
        print("Note: 'onnx' package not installed; skipping static graph check.")

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    print(f"Input : {input_meta.name} {input_meta.shape} ({input_meta.type})")
    print(f"Output: {output_meta.name} {output_meta.shape} ({output_meta.type})")

    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    outputs = session.run(None, {input_meta.name: dummy})
    out_shape = tuple(outputs[0].shape)
    print(f"Forward test output shape: {out_shape}")
    if len(out_shape) != 3 or out_shape[0] != 1 or out_shape[1] != 84:
        raise RuntimeError(f"Unexpected YOLOv8 ONNX output shape: {out_shape}")


def export_viva_model(
    model_path: Path,
    output_path: Path,
    imgsz: int = 640,
    opset: int = 12,
    simplify: bool = True,
) -> Path:
    """Export YOLOv8 PyTorch weights to static opset-12 ONNX for portable CPU inference."""
    from ultralytics import YOLO

    resolved_pt = resolve_pt_model(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading PyTorch weights: {resolved_pt}")
    model = YOLO(str(resolved_pt))

    print(
        f"Exporting ONNX -> {output_path} "
        f"(imgsz={imgsz}, opset={opset}, simplify={simplify}, dynamic=False)"
    )
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=simplify,
            dynamic=False,
            device="cpu",
        )
    )

    if exported.resolve() != output_path.resolve():
        if output_path.exists():
            output_path.unlink()
        shutil.move(str(exported), str(output_path))

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved portable ONNX model: {output_path} ({size_mb:.2f} MB)")
    verify_onnx_model(output_path, imgsz=imgsz)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/yolov8n.pt"),
        help="Input YOLOv8 .pt weights path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/yolov8n.onnx"),
        help="Destination ONNX model path",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Square input size")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version")
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Disable ONNX graph simplification",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip export and only validate the existing ONNX model",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.verify_only:
            verify_onnx_model(args.output, imgsz=args.imgsz)
        else:
            export_viva_model(
                model_path=args.model,
                output_path=args.output,
                imgsz=args.imgsz,
                opset=args.opset,
                simplify=not args.no_simplify,
            )
        return 0
    except Exception as exc:
        print(f"Error preparing Viva ONNX model: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
