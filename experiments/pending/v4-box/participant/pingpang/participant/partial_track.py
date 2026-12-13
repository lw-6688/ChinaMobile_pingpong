"""Recover contacts observed near a short tracking gap using valid local motion."""
import cv2
import numpy as np

from core.types import Landing
from .landing_events import PARAMS


def supported_inside(frame, center, surfaces, margin):
    checks = (hull for at, hull in surfaces if abs(at-frame) <= 22)
    return sum(cv2.pointPolygonTest(hull, center, True) >= -margin for hull in checks) >= 2


def recover_partial_tracks(existing, trajectory, surfaces, width, params, occluded, *, require_surface=True):
    data = {int(f): np.array([x,y]) for f,x,y,c in trajectory if c >= .75}
    frames = sorted(data)
    scale = width / 1920
    noise = params['motion_noise'] * scale
    impulse_min = PARAMS['min_velocity_drop'] * scale
    candidates = []
    for i, frame in enumerate(frames[1:-1], start=1):
        before = [f for f in frames[max(0,i-3):i] if frame-f <= 5]
        after = [f for f in frames[i+1:i+4] if f-frame <= 5]
        if not before or not after:
            continue
        # The standard event detector already evaluates uninterrupted ±3-frame evidence.
        if all(f in data for f in range(frame-3,frame+4)):
            continue
        if any(abs(e.frame_id-frame) < PARAMS['min_gap_frames'] for e in existing):
            continue
        center = data[frame]
        incoming = (center-data[before[-1]])/(frame-before[-1])
        outgoing = (data[after[0]]-center)/(after[0]-frame)
        impulse = incoming - outgoing
        if incoming[1] < noise or outgoing[1] > -noise or impulse[1] < impulse_min:
            continue
        if abs(impulse[0]) > .5*impulse[1] + noise:
            continue
        if len(before)==len(after)==1:
            continue
        if len(before)>1:
            left = (data[before[-1]]-data[before[-2]])/(before[-1]-before[-2])
            if left[1] <= 0 or np.linalg.norm(left-incoming) > np.linalg.norm(left)+noise:
                continue
        if len(after)>1:
            right = (data[after[1]]-data[after[0]])/(after[1]-after[0])
            if right[1] >= 0 or np.linalg.norm(right-outgoing) > np.linalg.norm(right)+noise:
                continue
        x,y = map(float,center)
        if occluded(frame, x, y) and (not require_surface or supported_inside(frame, (x, y), surfaces, noise)):
            candidates.append((impulse[1],Landing(frame,x,y)))
    kept = list(existing)
    for _, candidate in sorted(candidates,key=lambda row: -row[0]):
        if all(abs(e.frame_id-candidate.frame_id) >= PARAMS['min_gap_frames'] for e in kept):
            kept.append(candidate)
    return sorted(kept,key=lambda event: event.frame_id)

