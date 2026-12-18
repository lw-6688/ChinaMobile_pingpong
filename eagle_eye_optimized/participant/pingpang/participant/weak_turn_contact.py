"""Recover a weak contact turn at a one-frame tracking hole."""
from __future__ import annotations

import cv2

from core.types import Landing
from .landing_events import PARAMS


def _hull_support(surfaces, frame, x, y):
    nearby = sorted(((abs(f - frame), hull) for f, hull in surfaces if abs(f - frame) <= 22),
                    key=lambda item: item[0])
    if len(nearby) < 2:
        return False
    hits = 0
    for _, hull in nearby[:2]:
        if cv2.pointPolygonTest(hull, (x, y), True) >= 0:
            hits += 1
    return hits >= 2


def _box_support(boxes, frame, x, y, width, height, margin):
    nearby = sorted(((abs(f - frame), box) for f, box, _, _ in boxes
                     if box is not None and abs(f - frame) <= 21),
                    key=lambda item: item[0])
    if not nearby:
        return False
    _, (x0, y0, x1, y1) = nearby[0]
    mx, my = 50. + margin * width, 50. + margin * height
    return x0 - mx <= x <= x1 + mx and y0 - my <= y <= y1 + my


def recover_gap_turns(events, trajectory, surfaces, boxes, width, height, margin):
    """Add a sub-threshold turn observed across a one-frame hole."""
    points = {int(f): (float(x), float(y)) for f, x, y, conf in trajectory
              if conf >= PARAMS['min_confidence']}
    frames = sorted(points)
    scale = width / 1920
    impulse_min = 9.0 * scale
    impulse_max = PARAMS['min_velocity_drop'] * scale
    rise_min = 14.0 * scale
    candidates = []
    for i, frame in enumerate(frames):
        if i == 0 or i + 1 >= len(frames):
            continue
        prev_gap = frame - frames[i - 1]
        next_gap = frames[i + 1] - frame
        if not ((prev_gap == 1 and next_gap == 2) or (prev_gap == 2 and next_gap == 1)):
            continue
        before = [f for f in frames[max(0, i - 2):i] if frame - f <= 5]
        after = [f for f in frames[i + 1:i + 3] if f - frame <= 5]
        if not before or not after:
            continue
        incoming = (points[frame][1] - points[before[-1]][1]) / (frame - before[-1])
        outgoing = (points[after[0]][1] - points[frame][1]) / (after[0] - frame)
        impulse = incoming - outgoing
        if incoming <= 0 or not impulse_min <= impulse < impulse_max:
            continue
        if points[frame][1] - points[after[0]][1] < rise_min:
            continue
        x, y = points[frame]
        if not (_hull_support(surfaces, frame, x, y)
                or _box_support(boxes, frame, x, y, width, height, margin)):
            continue
        candidates.append(Landing(frame, x, y))
    kept = list(events)
    for event in candidates:
        if all(abs(event.frame_id - other.frame_id) >= PARAMS['min_gap_frames'] for other in kept):
            kept.append(event)
    return sorted(kept, key=lambda event: event.frame_id)
