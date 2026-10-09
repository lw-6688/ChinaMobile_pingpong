"""Validate the candidate against saved trajectories, with held-out selection."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

from analyze_pp import read_rows, score
from candidate.landing_events import detect_events

ROOT = Path(__file__).resolve().parent
snapshot = ROOT / "snapshot_20261009"
videos = json.loads((snapshot / "pp_manifest.json").read_text(encoding="utf-8"))["videos"]
traj = json.loads((snapshot / "traj_cache_ref.json").read_text(encoding="utf-8"))
gt = defaultdict(list)
for row in read_rows(snapshot / "pp_gt.jsonl"):
    gt[row["video_id"]].append(row)
preds = {vid: detect_events(t) for vid, t in traj.items()}
full = score(preds, videos, gt)
rows = []
for vid, lands in preds.items():
    meta = next(v for v in videos if v["video_id"] == vid)
    for f, x, y in lands:
        assert 0 <= f < meta["n_frames"] and 0 <= x < meta["width"] and 0 <= y < meta["height"]
        rows.append({"video_id": vid, "frame_id": f, "x": x, "y": y})
(ROOT / "candidate_predictions.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

# Select parameters without the held-out video's GT, then score that video.
search = json.loads((ROOT / "search_results.json").read_text(encoding="utf-8"))
held_out = []
selected = []
for v in videos:
    vid = v["video_id"]
    def training_score(candidate):
        s = 0.
        for angle in ("0", "45", "90"):
            rr = [p for p in candidate["videos"] if p["video_id"] != vid and p["angle"] == angle]
            tp = sum(p["tp"] for p in rr); fp = sum(p["fp"] for p in rr); fn = sum(p["fn"] for p in rr)
            s += 25 * 2 * tp / max(2 * tp + fp + fn, 1)
        return s
    best = max(search, key=training_score)
    held_out.append(next(p for p in best["videos"] if p["video_id"] == vid))
    selected.append({"held_out_video": vid, "family": best["family"], "params": best["params"]})
loo_angles = {}
for a in ("0", "45", "90"):
    rr = [p for p in held_out if p["angle"] == a]
    tp = sum(p["tp"] for p in rr); fp = sum(p["fp"] for p in rr); fn = sum(p["fn"] for p in rr)
    loo_angles[a] = {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / max(2 * tp + fp + fn, 1)}
loo = {"score": sum(p["f1"]*25 for p in loo_angles.values()), "angles": loo_angles, "selection": selected}

# Cases distinguishing velocity-change detection from simple y maxima.
non_reversing_bounce = [(i, i*20., y, .99) for i,y in enumerate([0.,30.,60.,66.,72.,90.])]
assert detect_events(non_reversing_bounce)[0][0] == 2
assert not detect_events([(i, i*20., i*30., .99) for i in range(7)])
assert not detect_events([(0,0.,0.,.99),(1,20.,30.,.99),(10,40.,60.,.99),(11,60.,66.,.99),(12,80.,72.,.99)])
racket_hit = [(i, x, y, .99) for i,x,y in [(0,0,0),(1,20,30),(2,40,60),(3,20,66),(4,0,72)]]
assert not detect_events(racket_hit)
assert detect_events(list(reversed(non_reversing_bounce))) == detect_events(non_reversing_bounce)

report = {"offline_candidate": full, "leave_one_video_out": loo,
          "notes": ["Uses cached official-model trajectories, not a new GPU run.",
                    "Parameters were searched on 15 public videos; hidden-test results remain unknown.",
                    "Leave-one-video-out is weaker than holding out entire source matches."]}
(ROOT / "candidate_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"offline_score": full["score"], "angles": full["angles"],
                  "leave_one_video_out_score": loo["score"], "loo_angles": loo_angles,
                  "meaningful_case_checks": "passed"}, ensure_ascii=False, indent=2))
