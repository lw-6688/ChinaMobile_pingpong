"""Recover a contact at the end of a short, nearly level projected approach."""
import cv2
import numpy as np

from core.types import Landing
from .landing_events import PARAMS
from .solution import Solution as Current


def supported_by_table(event, surfaces, boxes, noise):
    xy = (event.x, event.y)
    nearby = sorted(((abs(f-event.frame_id), h) for f,h in surfaces if abs(f-event.frame_id) <= 23), key=lambda item:item[0])
    if len(nearby) >= 2:
        return all(cv2.pointPolygonTest(hull, xy, True) >= 0 for _,hull in nearby[:2])
    nearby_boxes = sorted(((abs(f-event.frame_id), rectangle) for f,rectangle,_,_ in boxes
                           if rectangle is not None and abs(f-event.frame_id) <= 21), key=lambda item:item[0])
    if len(nearby_boxes) < 2:
        return False
    return all(x0+noise <= event.x <= x1-noise and y0+noise <= event.y <= y1-noise
               for _,(x0,y0,x1,y1) in nearby_boxes[:2])


def recover_plateaus(events, trajectory, surfaces, boxes, width, params):
    points = {int(f): np.array((x,y),dtype=np.float64) for f,x,y,c in trajectory if c >= .75}
    scale = width / 1920
    radius = params['motion_noise'] * scale
    impulse_floor = PARAMS['min_velocity_drop'] * scale
    candidates = []
    for frame in sorted(points):
        if not all(f in points for f in range(frame-3, frame+3)):
            continue
        if any(abs(frame-other.frame_id) < PARAMS['min_gap_frames'] for other in events):
            continue
        approach = np.asarray([points[f] for f in range(frame-3, frame+1)])
        takeoff = np.asarray([points[f] for f in range(frame,frame+3)])
        before = (approach[-1] - approach[0]) / 3
        after = (takeoff[-1] - takeoff[0]) / 2
        if np.ptp(approach[:,1]) > 2 * radius or abs(before[1]) > radius:
            continue
        change_y = before[1] - after[1]
        if max(np.diff(takeoff[:,1])) >= -radius or change_y < impulse_floor:
            continue
        if abs(after[0]-before[0]) > radius + .25*change_y:
            continue
        if np.linalg.norm(takeoff[-1] - 2*takeoff[1] + takeoff[0]) > 2*radius:
            continue
        mark = Landing(frame, *map(float,points[frame]))
        if supported_by_table(mark,surfaces,boxes,radius):
            candidates.append((change_y,mark))
    result=list(events)
    for _,point in sorted(candidates,key=lambda row:-row[0]):
        if all(abs(point.frame_id-existing.frame_id) >= PARAMS['min_gap_frames'] for existing in result):
            result.append(point)
    return sorted(result,key=lambda event:event.frame_id)


class Solution(Current):
    def finish_video(self, video_meta):
        existing = super().finish_video(video_meta)
        return recover_plateaus(existing,self.trajectory,self.surfaces,self.table_boxes,video_meta.width,self.motion_params)
