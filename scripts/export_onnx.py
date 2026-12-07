"""
Export YOLOv8 model to ONNX format for faster CPU inference.

Usage:
    python scripts/export_onnx.py --model yolov8n.pt --output models/yolov8n.onnx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO


def export_to_onnx(
    model_path: str | Path,
    output_path: str | Path,
    input_size: tuple[int, int] = (640, 640),
    opset: int = 17,
    simplify: bool = True,
    dynamic_batch: bool = False,
    half_precision: bool = False,
) -> Path:
    """
    Export YOLOv8 PyTorch model to ONNX format.

    Args:
        model_path: Path to .pt model file
        output_path: Path for output .onnx file
        input_size: Input resolution (width, height)
        opset: ONNX opset version
        simplify: Whether to run onnxsim simplification
        dynamic_batch: Enable dynamic batch dimension
        half_precision: Export in FP16 (requires GPU)

    Returns:
        Path to exported ONNX model
    """
    model_path = Path(model_path)
    output_path = Path(output_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))

    print(f"Exporting to ONNX: {output_path}")
    print(f"  Input size: {input_size}")
    print(f"  Opset: {opset}")
    print(f"  Simplify: {simplify}")
    print(f"  Dynamic batch: {dynamic_batch}")
    print(f"  Half precision: {half_precision}")

    # Export using ultralytics built-in export
    exported_path = model.export(
        format="onnx",
        imgsz=input_size,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic_batch,
        half=half_precision,
        device="cpu" if not half_precision else 0,
    )

    exported_path = Path(exported_path)

    # Move to desired output location if different
    if exported_path != output_path:
        import shutil
        if output_path.exists():
            output_path.unlink()
        shutil.move(str(exported_path), str(output_path))
        exported_path = output_path

    # Verify export
    print("\nVerifying ONNX model...")
    import onnx
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    print("  Model_valid: True")
    print(f"  Input shape: {onnx_model.graph.input[0].type.tensor_type.shape.dim}")
    print(f"  Output shape: {onnx_model.graph.output[0].type.tensor_type.shape.dim}")

    # Print model info
    print(f"\nExport complete: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")

    return output_path


def benchmark_onnx(
    onnx_path: str | Path,
    input_size: tuple[int, int] = (640, 640),
    num_runs: int = 100,
    warmup_runs: int = 10,
) -> dict:
    """Benchmark ONNX model inference speed."""
    import time

    import numpy as np
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    # Warmup
    dummy = np.random.randn(1, 3, input_size[1], input_size[0]).astype(np.float32)
    for _ in range(warmup_runs):
        _ = session.run(None, {input_name: dummy})

    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = session.run(None, {input_name: dummy})
        times.append((time.perf_counter() - start) * 1000)

    times = np.array(times)
    return {
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "fps": 1000 / float(np.mean(times)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Export YOLOv8 to ONNX for VisionCore",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/yolov8n.pt",
        help="Path to YOLOv8 .pt model",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/yolov8n.onnx",
        help="Output ONNX path",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs=2,
        default=[640, 640],
        help="Input image size (width height)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Disable onnxsim simplification",
    )
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Enable dynamic batch dimension",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export in FP16 (requires GPU)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark after export",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=100,
        help="Number of benchmark runs",
    )

    args = parser.parse_args()

    try:
        exported = export_to_onnx(
            model_path=args.model,
            output_path=args.output,
            input_size=tuple(args.imgsz),
            opset=args.opset,
            simplify=not args.no_simplify,
            dynamic_batch=args.dynamic_batch,
            half_precision=args.half,
        )

        if args.benchmark:
            print("\nRunning benchmark...")
            results = benchmark_onnx(
                exported,
                input_size=tuple(args.imgsz),
                num_runs=args.benchmark_runs,
            )
            print(f"  Mean: {results['mean_ms']:.2f}ms")
            print(f"  Median: {results['median_ms']:.2f}ms")
            print(f"  P95: {results['p95_ms']:.2f}ms")
            print(f"  P99: {results['p99_ms']:.2f}ms")
            print(f"  FPS: {results['fps']:.1f}")

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
