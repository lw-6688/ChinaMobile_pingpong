"""Recover a well-supported table contact hidden by the sequence-level motion gate."""
import cv2

from core.types import Landing
from .landing_events import PARAMS


def on_table(event, surfaces):
    candidates = [(abs(f-event.frame_id), hull) for f,hull in surfaces if abs(f-event.frame_id) <= 18]
    if not candidates:
        return False
    _, hull = min(candidates, key=lambda entry: entry[0])
    return cv2.pointPolygonTest(hull, (event.x,event.y), False) >= 0


def restore_supported_peaks(events, trajectory, surfaces, width, motion_noise):
    points = {int(f):(float(x),float(y)) for f,x,y,conf in trajectory if conf >= PARAMS['min_confidence']}
    frames = sorted(points)
    change_limit = PARAMS['min_velocity_drop'] * width / 1920
    noise = motion_noise * width / 1920
    index = {f:i for i,f in enumerate(frames)}
    alternate = []
    for i in range(2, len(frames) - 2):
        frame = frames[i]
        if frames[i+2] - frames[i-2] != 4:
            continue
        x,y = points[frame]
        before_x,before_y = points[frame-1]
        after_x,after_y = points[frame+1]
        incoming, outgoing = y-before_y, y-after_y
        if min(incoming,outgoing) < noise or incoming+outgoing < change_limit:
            continue
        if before_y < points[frame-2][1] or after_y < points[frame+2][1]:
            continue
        if abs(after_x + before_x - 2*x) > noise + .25*(incoming+outgoing):
            continue
        event = Landing(frame,x,y)
        if on_table(event,surfaces):
            alternate.append((incoming+outgoing,event))
    kept=list(events)
    for _, event in sorted(alternate,key=lambda item: -item[0]):
        close=[p for p in kept if abs(p.frame_id-event.frame_id)<PARAMS['min_gap_frames']]
        if not close:
            kept.append(event)
            continue
        if len(close)!=1 or not 2 <= close[0].frame_id-event.frame_id <= PARAMS['min_gap_frames']-1:
            continue
        later=close[0]
        pos=index.get(later.frame_id)
        if pos is None or pos == 0 or pos+1 >= len(frames):
            continue
        a,b,c=frames[pos-1:pos+2]
        speed_in=(points[b][0]-points[a][0])/(b-a)
        speed_out=(points[c][0]-points[b][0])/(c-b)
        if abs(speed_out) > 2*abs(speed_in)+noise and abs(speed_out-speed_in) >= change_limit:
            kept.remove(later)
            kept.append(event)
    return sorted(kept,key=lambda event:event.frame_id)
