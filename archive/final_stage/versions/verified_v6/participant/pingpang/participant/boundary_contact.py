"""Recover a contact whose landing coincides with the first point of a track segment."""
from __future__ import annotations

import math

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


def recover_boundary_contacts(events, trajectory, surfaces, boxes, width, height, margin):
    """Add a contact at a segment start when the first motion is a near-apex reversal."""
    points = {int(f): (float(x), float(y)) for f, x, y, conf in trajectory
              if conf >= PARAMS['min_confidence']}
    frames = sorted(points)
    scale = width / 1920
    apex = 6.0 * scale
    rise_start = 3.0 * scale
    rise_gap = 8.0 * scale
    candidates = []
    for i in range(len(frames) - 2):
        f0 = frames[i]
        if frames[i + 1] - f0 > 2 or frames[i + 2] - frames[i + 1] > 2:
            continue
        post = (points[frames[i + 1]][1] - points[f0][1]) / (frames[i + 1] - f0)
        rise = points[f0][1] - points[frames[i + 2]][1]
        if i == 0:
            if abs(post) > apex or rise < rise_start:
                continue
            x, y = points[f0]
            if not (_hull_support(surfaces, f0, x, y)
                    or _box_support(boxes, f0, x, y, width, height, margin)):
                continue
            candidates.append(Landing(f0, x, y))
            continue
        gap = f0 - frames[i - 1]
        if not 3 <= gap <= 5:
            continue
        pre = (points[f0][1] - points[frames[i - 1]][1]) / gap
        if abs(pre) > apex or post > -0.5 * scale or rise < rise_gap:
            continue
        x, y = points[f0]
        if not _hull_support(surfaces, f0, x, y):
            continue
        candidates.append(Landing(f0, x, y))
    kept = list(events)
    for event in candidates:
        if all(abs(event.frame_id - other.frame_id) >= PARAMS['min_gap_frames'] for other in kept):
            kept.append(event)
    return sorted(kept, key=lambda event: event.frame_id)


def suppress_track_jumps(events, trajectory, width, limit=300.):
    """Drop events supported across an implausible one-frame track jump."""
    points = {int(f): (float(x), float(y)) for f, x, y, conf in trajectory
              if conf >= PARAMS['min_confidence']}
    cap = limit * width / 1920
    kept = []
    for event in events:
        bad = False
        for neighbor in (event.frame_id - 1, event.frame_id + 1):
            hit = points.get(neighbor)
            if hit is not None and math.hypot(hit[0] - event.x, hit[1] - event.y) > cap:
                bad = True
        if not bad:
            kept.append(event)
    return kept
