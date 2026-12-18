"""Confirm that a reappearing ball track passes behind and exits a player torso."""

from collections import OrderedDict, deque

import cv2
import numpy as np

from .gap_reappearance_trial import recover_reappearances
from .pose_streaming_trial import Solution as WristReviewSolution, resize_pose_view


TORSO = [5, 6, 12, 11]
CHECK_OFFSETS = (-4, -3, -1, 0)


def torso_regions(poses, point):
    for person in poses:
        if min(person[5, 2], person[6, 2]) < 0.50 or np.min(person[TORSO, 2]) < 0.40:
            continue
        left, right = person[[5, 6], :2]
        width = np.linalg.norm(right - left)
        if width < 4:
            continue
        hull = cv2.convexHull(np.ascontiguousarray(person[TORSO, :2], dtype=np.float32))
        if cv2.contourArea(hull) < 0.25 * width * width:
            continue
        distance = cv2.pointPolygonTest(hull, tuple(map(float, point)), True) / width
        yield (left + right) / 2, width, distance


def exits_torso(observations):
    for center, width, distance in observations[0]:
        if distance < 0:
            continue
        trace = [distance]
        for frame in observations[1:]:
            nearest = min(frame, key=lambda item: np.linalg.norm(item[0] - center), default=None)
            if nearest is None or np.linalg.norm(nearest[0] - center) > width:
                break
            trace.append(nearest[2])
        if len(trace) == 4 and trace[1] >= 0 and trace[2] >= -0.25 and trace[3] <= -0.10:
            return True
    return False


class Solution(WristReviewSolution):
    def prepare(self, context):
        super().prepare(context)
        self.occlusion_counts = {'proposals': 0, 'verified': 0, 'pose_frames': 0}
        context.info['occlusion_review'] = self.occlusion_counts

    def reset(self, video_meta):
        super().reset(video_meta)
        self.occlusion_recent = OrderedDict()
        self.occlusion_frames = {}
        self.confident_track = deque(maxlen=4)

    def process_frame(self, frame_rgb, frame_meta):
        self.occlusion_recent[frame_meta['frame_id']] = frame_rgb
        # The last of the three track observations arrives two frames behind the decoder.
        if len(self.occlusion_recent) > 10:
            self.occlusion_recent.popitem(last=False)
        length = len(self.trajectory)
        result = super().process_frame(frame_rgb, frame_meta)
        if len(self.trajectory) > length and self.trajectory[-1][3] >= 0.75:
            self.confident_track.append(self.trajectory[-1])
            if len(self.confident_track) == 4:
                previous, contact, first, second = self.confident_track
                frame = contact[0]
                rise_min = self.motion_params['motion_noise'] * frame_meta['width'] / 1920
                if (4 <= frame - previous[0] - 1 <= 8 and first[0] == frame + 1
                        and second[0] == frame + 2
                        and min(contact[2] - first[2], first[2] - second[2]) >= rise_min):
                    for offset in CHECK_OFFSETS:
                        index = frame + offset
                        if index in self.occlusion_recent and index not in self.occlusion_frames:
                            self.occlusion_frames[index] = resize_pose_view(self.occlusion_recent[index])
        return result

    def finish_video(self, video_meta):
        events = super().finish_video(video_meta)
        existing = {event.frame_id for event in events}
        proposed = recover_reappearances(
            events, self.trajectory, self.surfaces, video_meta.width, self.motion_params['motion_noise'],
        )
        track = {int(f): np.array([x, y]) for f, x, y, confidence in self.trajectory if confidence >= 0.75}
        result = []
        pose_cache = {}
        for event in proposed:
            frame = event.frame_id
            if frame in existing:
                result.append(event)
                continue
            self.occlusion_counts['proposals'] += 1
            start = track[frame]
            speed = track[frame + 1] - start
            observations = []
            for offset in CHECK_OFFSETS:
                poses = self._pose_at(frame + offset, pose_cache, video_meta)
                point = start + offset * speed
                observations.append(list(torso_regions(poses, point)))
                if not observations[-1]:
                    break
            if len(observations) == 4 and exits_torso(observations):
                result.append(event)
                self.occlusion_counts['verified'] += 1
        self.occlusion_recent.clear()
        self.occlusion_frames.clear()
        return result

    def _pose_at(self, frame, cache, video_meta):
        if frame in cache:
            return cache[frame]
        image = self.occlusion_frames.get(frame)
        if image is None:
            original = self.occlusion_recent.get(frame)
            if original is None:
                return ()
            image = resize_pose_view(original)
        height, width = image.shape[:2]
        self.review.input.fill(114)
        self.review.input[0, :, :height, :width] = image[..., ::-1].transpose(2, 0, 1)
        boxes, poses = self.review.session.run(None, {self.review.input_name: self.review.input})
        people = poses[0, boxes[0, :, 4] >= 0.45].copy()
        people[..., :2] *= (video_meta.width / width, video_meta.height / height)
        self.occlusion_counts['pose_frames'] += 1
        cache[frame] = people
        return people
