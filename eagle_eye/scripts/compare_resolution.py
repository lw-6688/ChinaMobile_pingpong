"""Summarize paired camera and file-replay measurements from the Jetson."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from pp_eval import _match, load_jsonl


def timing(path):
    result = json.loads((path / "timing.json").read_text(encoding="utf-8"))
    result["frame_loop_fps"] = result["frames"] / sum(row["frame_loop_seconds"] for row in result["videos"])
    return result


def full_resolution_points(rows, size):
    width, height = size
    return [(row["frame_id"], row["x"] * 1920 / width, row["y"] * 1080 / height) for row in rows]


def grouped_predictions(path):
    groups = defaultdict(list)
    for row in load_jsonl(path / "predictions.jsonl"):
        groups[row["video_id"]].append(row)
    return groups


def compare_points(old, new):
    pairs = _match(new, old)
    matched_new = {i for i, _ in pairs}
    matched_old = {j for _, j in pairs}
    return {"reference_events": len(old), "candidate_events": len(new), "matched": len(pairs),
            "max_frame_delta": max((abs(new[i][0] - old[j][0]) for i, j in pairs), default=None),
            "max_position_delta_px": max(
                (math.dist(new[i][1:], old[j][1:]) for i, j in pairs), default=None),
            "reference_only_frames": sorted(point[0] for index, point in enumerate(old) if index not in matched_old),
            "candidate_only_frames": sorted(point[0] for index, point in enumerate(new) if index not in matched_new)}


def compare_tracks(old, new):
    old = {frame: (x, y) for frame, x, y in old}
    new = {frame: (x, y) for frame, x, y in new}
    shared = old.keys() & new.keys()
    distances = [math.dist(old[frame], new[frame]) for frame in shared]
    return {"reference_points": len(old), "candidate_points": len(new), "shared_frames": len(shared),
            "reference_only_frames": len(old.keys() - new.keys()),
            "candidate_only_frames": len(new.keys() - old.keys()),
            "shared_position_p95_px": float(np.quantile(distances, .95)) if distances else None}


def replay_agreement(root, original, reduced):
    paths = root / "replay-1080p", root / "replay-720p"
    baseline, candidate = [grouped_predictions(path) for path in paths]
    results = {}
    for old, new in zip(original["videos"], reduced["videos"]):
        video = old["video_id"]
        if (video, old["first_frame"], old["frames"]) != (new["video_id"], new["first_frame"], new["frames"]):
            raise ValueError(f"Mismatched frame ranges for {video}")
        sizes = old["size"], new["size"]
        results[video] = {
            "landings": compare_points(full_resolution_points(baseline[video], sizes[0]),
                                       full_resolution_points(candidate[video], sizes[1])),
            "track": compare_tracks(*[full_resolution_points(load_jsonl(path / f"{video}-track.jsonl"), size)
                                      for path, size in zip(paths, sizes)]),
        }
    return results


def queue_agreement(reference, candidate):
    files = ["predictions.jsonl", *sorted(path.name for path in reference.glob("*-track.jsonl"))]
    results = {}
    for name in files:
        before = (reference / name).read_bytes()
        after = (candidate / name).read_bytes()
        results[name] = {"identical": before == after, "rows": len(after.splitlines()),
                         "candidate_sha256": sha256(after).hexdigest()}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--queue-suite", type=Path)
    parser.add_argument("--camera-minute-suite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = args.suite
    original = timing(suite / "replay-1080p")
    reduced = timing(suite / "replay-720p")
    summary = {
        "scope": "MAXN, same 384x216 FP16 engine and original plus reflected inference per frame. "
                 "720p replay is an in-memory downscale of the original 1080p recording. "
                 "Native camera trials measure the current scene without labels or saved camera frames. "
                 "V4L2 timestamp intervals estimate unread frames. Stage times overlap.",
        "file_replay": {"1080p": original, "720p_simulated": reduced,
                        "agreement": replay_agreement(suite, original, reduced)},
        "camera": {f"{size}_{conversion}": timing(suite / f"camera-{size}-{conversion}")
                   for size in ("1080p", "720p") for conversion in ("bgr", "yuyv")},
    }
    if args.queue_suite is not None:
        summary["queue"] = {
            "camera": {name: timing(args.queue_suite / name) for name in
                       ("camera-720p-depth-2", "camera-720p-depth-4", "camera-1080p-depth-4")},
            "file_replay": {size: {"timing": timing(args.queue_suite / f"replay-{size}"),
                                   "comparison": queue_agreement(suite / f"replay-{size}",
                                                                 args.queue_suite / f"replay-{size}")}
                            for size in ("1080p", "720p")},
        }
    if args.camera_minute_suite is not None:
        summary["camera_minute"] = {size: timing(args.camera_minute_suite / f"camera-{size}-depth-4")
                                    for size in ("1080p", "720p")}
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
