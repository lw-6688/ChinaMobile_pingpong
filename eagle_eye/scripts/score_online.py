"""Score immediate and clip-final outputs on identical source-frame ranges."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from pp_eval import agg, eval_video, load_jsonl


def score(directory, labels):
    timing = json.loads((directory / "timing.json").read_text(encoding="utf8"))
    videos = {v["video_id"]: v for v in timing["videos"]}
    if any(v.get("fixture_repeats", 1) != 1 for v in videos.values()):
        raise ValueError("Repeated stress timelines cannot be scored against original labels")
    online = load_jsonl(directory / "online.jsonl")
    predictions = load_jsonl(directory / "predictions.jsonl")
    seen = {}
    for p in online:
        vid, f = p["video_id"], p["frame_id"]
        meta = videos[vid]
        if not (meta["first_frame"] <= f <= p["emit_frame"] <= meta["last_frame"] and
                f > seen.get(vid, -1) and p["read_to_decision_ms"] >= 0):
            raise ValueError(f"Invalid or duplicate event {p}")
        seen[vid] = f
    if len(online) != sum(v["online_events"] for v in videos.values()):
        raise ValueError("Event log does not match timing report")

    def points(rows, vid, valid=True):
        meta = videos[vid]
        return [(p["frame_id"], p["x"], p["y"]) for p in rows
                if p["video_id"] == vid and p.get("valid", True) == valid
                and meta["first_frame"] <= p["frame_id"] <= meta["last_frame"]]

    def evaluate(rows):
        partial = {vid: eval_video(points(rows, vid), points(labels, vid), points(labels, vid, False))
                   for vid in videos}
        return {"overall": agg(partial.values()), "per_video": partial}

    non_tail = [p for p in online if not p.get("tail")]
    delays = [p["read_to_decision_ms"] for p in non_tail]
    result = dict(fps=timing["fps"], frames=timing["frames"], emitted=len(non_tail),
                  wait_frames=Counter(p["emit_frame"] - p["frame_id"] for p in non_tail),
                  tail=len(online) - len(non_tail), rebounds=sum(p["kind"] == "rebound" for p in online),
                  read_to_decision_ms={key: round(float(np.quantile(delays, q)), 2)
                                       for key, q in (("median", .5), ("p95", .95))} if delays else None,
                  online=evaluate(online), before_end=evaluate(non_tail),
                  without_rebound_rows=evaluate([p for p in online if p["kind"] != "rebound"]))
    if timing["pipeline"]["online"] == "audit":
        result["offline"] = evaluate(predictions)
    elif any(points(online, vid) != points(predictions, vid) for vid in videos):
        raise ValueError("Standalone predictions must match online log")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gt", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.run, load_jsonl(args.gt)), indent=2))
