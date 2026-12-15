"""Run a single cloud post-match analysis job from the command line."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from cloud_review.pipeline import analyze_video
    from cloud_review.pose import PoseEstimator
else:
    from .pipeline import analyze_video
    from .pose import PoseEstimator


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze one video with RTMO-S pose")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("cloud_review_output"))
    parser.add_argument("--analysis", type=Path, default=None)
    parser.add_argument("--online", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--swing-threshold", type=float, default=5.0)
    parser.add_argument("--render-overlay", action="store_true")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--providers", default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--decode-threads", type=int, default=1)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args(argv)
    estimator = PoseEstimator(
        model=args.model, split_dir=args.split_dir, providers=args.providers,
        threads=args.threads, decode_threads=args.decode_threads,
        require_cuda=args.require_cuda)
    print(json.dumps({"model": estimator.info}, ensure_ascii=False), flush=True)
    started = time.monotonic()
    last = [0.0]

    def progress(stage, processed, total):
        now = time.monotonic()
        if stage != "analyzing" or now - last[0] >= 2.0 or processed == total:
            last[0] = now
            percent = round(100.0 * processed / total, 1) if total else None
            print(json.dumps({"stage": stage, "processed": processed,
                              "total": total, "percent": percent}), flush=True)

    report = analyze_video(
        args.video, args.output, estimator, analysis_path=args.analysis,
        online_path=args.online, stride=args.stride, max_frames=args.max_frames,
        swing_threshold=args.swing_threshold, render_overlay=args.render_overlay,
        progress=progress)
    elapsed = time.monotonic() - started
    summary = {
        "ok": report["ok"],
        "output": str(args.output.resolve()),
        "elapsed_s": round(elapsed, 2),
        "frames_read": report["video"]["frames_read"],
        "pose_frames": report["video"]["pose_frames"],
        "swings": len(report["swings"]),
        "players": {side: report["players"][side].get("present") for side in ("left", "right")},
        "warnings": report["warnings"],
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
