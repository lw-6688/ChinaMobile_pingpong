"""Detect contact candidates from changes in projected velocity.

Input frame numbers must already refer to the detected ball frame. No GT,
video IDs, camera labels or validation frame ranges are used at inference.
"""
from __future__ import annotations

import numpy as np

PARAMS = {
    "window": 2,
    "min_velocity_drop": 12.0,
    "min_gap_frames": 6,
    "min_confidence": 0.75,
    "max_missing_gap": 2,
    "racket_reversal_speed": 3.0,
    "reject_horizontal_reversal": False,
}


def detect_events(trajectory, params=None):
    p = {**PARAMS, **(params or {})}
    by_frame = {}
    for row in trajectory:
        f, x, y, conf = row
        if conf < p["min_confidence"] or not np.isfinite(row).all():
            continue
        if f not in by_frame or conf > by_frame[f][3]:
            by_frame[f] = row
    pts = np.asarray([by_frame[f] for f in sorted(by_frame)], dtype=np.float64)
    window = int(p["window"])
    if len(pts) < 2 * window + 1:
        return []

    def velocity(side, axis):
        t = side[:, 0] - side[:, 0].mean()
        return float(t @ side[:, axis] / max(float(t @ t), 1e-9))

    candidates = []
    for j in range(window, len(pts) - window):
        segment = pts[j-window:j+window+1]
        if np.max(np.diff(segment[:, 0])) > p["max_missing_gap"]:
            continue
        left, right = pts[j-window:j+1], pts[j:j+window+1]
        before_y, after_y = velocity(left, 2), velocity(right, 2)
        change = before_y - after_y
        if change < p["min_velocity_drop"]:
            continue
        before_x, after_x = velocity(left, 1), velocity(right, 1)
        # A strong horizontal reversal is more consistent with a racket hit.
        if p["reject_horizontal_reversal"] and before_x * after_x < 0 and min(abs(before_x), abs(after_x)) > p["racket_reversal_speed"]:
            continue
        f, x, y, _ = pts[j]
        candidates.append((change, int(f), float(x), float(y)))

    chosen = []
    # Within one event's neighborhood, retain the strongest velocity change.
    for strength, f, x, y in sorted(candidates, key=lambda c: (-c[0], c[1])):
        if all(abs(f - prev[0]) >= p["min_gap_frames"] for prev in chosen):
            chosen.append((f, x, y))
    return sorted(chosen)
