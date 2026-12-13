"""Confirm missed ball centers with a trajectory-centered native-resolution crop."""

from __future__ import annotations

from collections import deque
import math

import numpy as np

from .ball_detector import IN_W
from .ball_vote_detector import centroid, fuse
from .landing_events import PARAMS
from .solution import Solution as V6Solution


class CropRecovery:
    def __init__(self, detector):
        self.detector = detector
        self.frames = deque(maxlen=4)
        self.previous = None
        self.crop_input = np.empty_like(detector.retry_input)

    def reset(self):
        self.detector.reset()
        self.frames.clear()
        self.previous = None

    def flush(self):
        return self.detector.flush()

    def detect(self, frame_rgb, width, height):
        self.frames.append(frame_rgb)
        point = self.detector.detect(frame_rgb, width, height)
        minimum_confidence = PARAMS['min_confidence']
        if point is not None and point['conf'] >= minimum_confidence:
            self.previous = point
            return point

        # The accumulator emits frame n-2 after seeing frame n. Its middle
        # input window is n-3 through n-1, the first three buffered RGB frames.
        target = self.detector.frame - 2
        before = self.previous
        if len(self.frames) < 4 or before is None or before['frame_id'] != target - 1:
            return point
        votes = self.detector.pending.get(target + 1)
        after = fuse(votes, width, height, 'gap_fill') if votes else None
        if after is None or after['conf'] < minimum_confidence:
            return point

        anchor = ((before['x'] + after['x']) / 2, (before['y'] + after['y']) / 2)
        crop_width, crop_height = width // 2, height // 2
        left = min(max(round(anchor[0] - crop_width / 2), 0), width - crop_width)
        top = min(max(round(anchor[1] - crop_height / 2), 0), height - crop_height)
        right, bottom = left + crop_width, top + crop_height
        if not all(left <= p['x'] < right and top <= p['y'] < bottom for p in (before, after)):
            return point

        for channel, frame in enumerate(list(self.frames)[:3]):
            normalized = self.detector._normalize(frame[top:bottom, left:right])
            self.crop_input[0, 3 * channel:3 * (channel + 1)] = normalized

        # Use the same two view checks and normalization as the existing
        # low-light fallback. Crop-space distances are in the source pixels.
        mirrored = np.ascontiguousarray(self.crop_input[..., ::-1])
        future = self.detector.pool.submit(self.detector._reflected, mirrored)
        original = centroid(self.detector._infer(self.crop_input)[0, 1], crop_width, crop_height)
        reflected = centroid(future.result()[1], crop_width, crop_height)
        if original is None or reflected is None:
            return point
        if min(original['conf'], reflected['conf']) < minimum_confidence:
            return point
        a = (original['x'], original['y'])
        b = (reflected['x'], reflected['y'])
        if math.dist(a, b) > 4 * crop_width / IN_W:
            return point
        center = (left + (a[0] + b[0]) / 2, top + (a[1] + b[1]) / 2)
        if math.dist(center, anchor) > 12 * width / IN_W:
            return point
        return {
            'frame_id': target, 'x': center[0], 'y': center[1],
            'conf': max(original['conf'], reflected['conf']),
        }


class Solution(V6Solution):
    def prepare(self, context):
        super().prepare(context)
        self.detector = CropRecovery(self.detector)
