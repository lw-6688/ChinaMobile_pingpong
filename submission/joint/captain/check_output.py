import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
for task, videos, frames in [("pingpang", 15, 2109), ("basketball", 2, 1500)]:
    base = out / task
    data = json.loads((base / "run_status.json").read_text(encoding="utf-8"))
    counts = data["totals"]
    valid = data["validation"]
    lines = len((base / "predictions.jsonl").read_bytes().splitlines())
    if (data["status"] != "ok" or counts["ok"] != videos or counts["frames"] != frames
            or counts["failed"] or counts["skipped"] or counts["cpu_fallback"]
            or valid["n_errors"] or valid["n_lines"] != lines or not lines
            or data["timing"]["total_sec"] >= 7200):
        raise SystemExit(f"{task}: check {base / 'run_status.json'}")
    print(task, "OK", frames, "frames", lines, "rows", data["performance"]["infer_fps"], "FPS")
if sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) >= 10**9:
    raise SystemExit("Combined output reaches 1 GB.")
