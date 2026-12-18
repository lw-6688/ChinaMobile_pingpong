"""Refine the frame of an accepted event along its observed ball trajectory."""
from bisect import bisect_left, bisect_right

from .landing_events import PARAMS


def refine_observed_turns(events, trajectory, width):
    track = {int(f): (float(x), float(y)) for f, x, y, conf in trajectory if conf >= PARAMS['min_confidence']}
    order = sorted(track)
    max_gap = PARAMS['max_missing_gap']
    impulse_floor = PARAMS['min_velocity_drop'] * width / 1920
    horizontal_limit = 50 * width / 1920
    for event in events:
        anchor = event.frame_id
        i0 = max(1, bisect_left(order, anchor - max_gap))
        i1 = min(len(order)-1, bisect_right(order, anchor + max_gap))
        candidates = []
        for i in range(i0, i1):
            prev, frame, after = order[i-1:i+2]
            if frame - prev > max_gap or after - frame > max_gap:
                continue
            x, y = track[frame]
            if abs(x - event.x) > horizontal_limit:
                continue
            incoming = (y - track[prev][1]) / (frame - prev)
            outgoing = (track[after][1] - y) / (after - frame)
            if incoming <= 0 or outgoing >= 0 or incoming - outgoing < impulse_floor:
                continue
            step = 1 if frame >= anchor else -1
            path = [track[f][1] for f in range(anchor, frame + step, step) if f in track]
            if any(a > b for a, b in zip(path, path[1:])):
                continue
            candidates.append((abs(frame-anchor), -(incoming-outgoing), frame, x, y))
        if candidates:
            _, _, event.frame_id, event.x, event.y = min(candidates)
    return events
