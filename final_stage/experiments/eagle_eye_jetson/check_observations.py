"""Check whether the detector supplied a ball near each annotated bounce."""
import argparse
from collections import Counter
import json
from math import hypot
from pathlib import Path

from score_online import load_jsonl
from pp_eval import _match, DIST_TOL, FRAME_TOL


def check(run, labels):
    info = json.loads((run / "timing.json").read_text(encoding="utf8"))
    predictions = load_jsonl(run / "online.jsonl")
    counts, details = Counter(), []

    for meta in info["videos"]:
        vid = meta["video_id"]
        lo, hi = meta["first_frame"], meta["last_frame"]

        def points(rows):
            return [(p["frame_id"], p["x"], p["y"]) for p in rows
                    if p["video_id"] == vid and lo <= p["frame_id"] <= hi and p.get("valid", True)]

        track = load_jsonl(run / f"{vid}-track.jsonl")
        ids = [p["frame_id"] for p in track]
        if ids != sorted(set(ids)) or any(i < lo or i > hi for i in ids):
            raise ValueError(f"Invalid observation order or range for {vid}")
        observations = [(p["frame_id"], p["x"], p["y"]) for p in track]
        truth = points(labels)
        hits = {j for _, j in _match(points(predictions), truth)}
        nearby = {j for _, j in _match(observations, truth)}
        for j, (frame, x, y) in enumerate(truth):
            hit = j in hits
            found = j in nearby
            distance = min((hypot(a-x, b-y) for f, a, b in observations if abs(f-frame) <= FRAME_TOL),
                           default=None)
            counts["hit" if hit else "miss"] += 1
            counts["nearby"] += found
            counts["miss_with_observation"] += found and not hit
            details.append(dict(video_id=vid, frame_id=frame, hit=hit, nearby=found,
                                nearest_px=round(distance, 2) if distance is not None else None))
    return dict(frame_tolerance=FRAME_TOL, distance_px=DIST_TOL, counts=dict(counts), events=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gt", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.run, load_jsonl(args.gt)), indent=2))
