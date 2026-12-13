"""Maintain conservative occlusion support when the playing surface has no color silhouette."""
from .partial_track import recover_partial_tracks
from .paddle_rejection import consistency, suppress_paddle_hits
from .plateau_contact import Solution as Plateau


def interior_support(frame, x, y, table_boxes, surfaces, width):
    polygons = [hull for f,hull in surfaces if abs(f-frame) <= 22]
    if len(polygons) >= 2:
        return False
    nearby = sorted((entry for entry in table_boxes if entry[1] is not None and abs(entry[0]-frame)<=22),
                    key=lambda entry:abs(entry[0]-frame))
    if len(nearby) < 2 or abs(nearby[0][0]-frame) > 10:
        return False
    a,b = nearby[0][1],nearby[1][1]
    if consistency(a,b) < .88:
        return False
    margin = 22 * width / 1920
    return all(x0+margin <= x <= x1-margin and y0+margin <= y <= y1-margin for x0,y0,x1,y1 in (a,b))


class Solution(Plateau):
    def finish_video(self, video_meta):
        events=super().finish_video(video_meta)
        width,height=video_meta.width,video_meta.height
        boxes=self.table_boxes

        def locally_blocked(frame, x, y):
            return (interior_support(frame,x,y,boxes,self.surfaces,width)
                    and self.motion_evidence.local_change(frame,x,y,width,height))

        # Reuse the same motion test. A stable rectangle validates the location only
        # when insufficient color contours reached the normal detector.
        fallback=_recover_with_validator(events,self.trajectory,width,self.motion_params,locally_blocked)
        return suppress_paddle_hits(fallback,self.trajectory,boxes,width,self.motion_params['motion_noise'])


def _recover_with_validator(events, trajectory, width, params, check):
    from . import partial_track
    old=partial_track.supported_inside
    partial_track.supported_inside=lambda *_: True
    try:
        return recover_partial_tracks(events,trajectory,[],width,params,check)
    finally:
        partial_track.supported_inside=old
