"""Check Python packages, ONNX Runtime providers, model files and pose latency."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from cloud_review.pose import PoseEstimator
else:
    from .pose import PoseEstimator


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check cloud review inference environment")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--providers", default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--decode-threads", type=int, default=1)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args(argv)
    result = {"ok": False}
    try:
        import cv2
        import importlib.metadata
        import onnxruntime as ort
        import numpy
        try:
            flask_version = importlib.metadata.version("flask")
        except importlib.metadata.PackageNotFoundError:
            flask_version = "unknown"
        result["versions"] = {
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "opencv": cv2.__version__,
            "flask": flask_version,
            "onnxruntime": ort.__version__,
        }
        result["providers_available"] = ort.get_available_providers()
        estimator = PoseEstimator(
            model=args.model, split_dir=args.split_dir, providers=args.providers,
            threads=args.threads, decode_threads=args.decode_threads,
            require_cuda=args.require_cuda)
        result["model"] = estimator.info
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        estimator.detect(frame)
        timings = []
        for _ in range(max(1, args.runs)):
            started = time.perf_counter()
            estimator.detect(frame)
            timings.append((time.perf_counter() - started) * 1000.0)
        median_ms = sorted(timings)[len(timings) // 2]
        result["latency_ms"] = round(median_ms, 2)
        result["fps_1080p_input"] = round(1000.0 / median_ms, 2) if median_ms > 0 else None
        result["ok"] = True
    except Exception as exc:
        result["error"] = str(exc)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
