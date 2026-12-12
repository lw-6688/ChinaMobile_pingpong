"""Experimental landing recovery when a ball reappears moving up from the table."""

from collections.abc import Iterable

from core.types import Landing

from .landing_events import PARAMS
from .partial_track import supported_inside
from .pose_streaming_trial import Solution as WristReviewSolution


def recover_reappearances(
    events: Iterable[Landing], trajectory, surfaces, width, motion_noise,
) -> list[Landing]:
    points = [point for point in trajectory if point[3] >= 0.75]
    rise_min = motion_noise * width / 1920
    result = list(events)

    for previous, contact, first, second in zip(points, points[1:], points[2:], points[3:]):
        frame, x, y, _ = contact
        missing = frame - previous[0] - 1
        if not 4 <= missing <= 8 or first[0] != frame + 1 or second[0] != frame + 2:
            continue
        if min(y - first[2], first[2] - second[2]) < rise_min:
            continue
        if any(abs(event.frame_id - frame) < PARAMS['min_gap_frames'] for event in result):
            continue
        if supported_inside(frame, (float(x), float(y)), surfaces, margin=0):
            result.append(Landing(frame_id=frame, x=float(x), y=float(y)))

    return sorted(result, key=lambda event: event.frame_id)


class Solution(WristReviewSolution):
    def finish_video(self, video_meta):
        events = super().finish_video(video_meta)
        return recover_reappearances(
            events, self.trajectory, self.surfaces, video_meta.width,
            self.motion_params['motion_noise'],
        )
