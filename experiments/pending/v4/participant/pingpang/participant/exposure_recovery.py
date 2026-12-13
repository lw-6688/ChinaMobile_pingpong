"""Rerun two enhanced views only for detector gaps, retaining ordinary detections."""
import math

import numpy as np

from .ball_detector import IN_W, _MEAN, _STD
from .ball_vote_detector import centroid, fuse
from .dual_ball_vote_detector import DualBallDetector


class ExposureRetry(DualBallDetector):
    """Confirm an unresolved ball point from two exposure-corrected views."""

    def __init__(self, *args, **kwargs):
        self.mean = np.tile(_MEAN, 3).reshape(1, 9, 1, 1)
        self.std = np.tile(_STD, 3).reshape(1, 9, 1, 1)
        self.luma_weights = np.array([.2126, .7152, .0722], np.float32)
        self.retry_input = np.empty_like(kwargs['input_buffer'])
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.last_retry = -99
        self.previous = None

    def detect(self, frame, width, height):
        history = self._buf[-3:]
        point = super().detect(frame, width, height)
        target = self.frame - 2
        if (point is None and target >= 1 and len(history) == 3
                and target - self.last_retry >= 5):
            point = self.recover(history, target, width, height)
        if point is not None and point['conf'] >= .75:
            self.previous = point
        return point

    def enhance(self, history):
        sampled = history[1][:, 5::12, 7::16] * _STD[:, None, None] + _MEAN[:, None, None]
        luma = self.luma_weights @ sampled.reshape(3, -1)
        bright = float(np.quantile(luma, .90))
        if bright >= .65:
            return False
        gain = np.float32(min(1.45, .74 / max(bright, .35)))
        np.concatenate(history, axis=0, out=self.retry_input[0])
        self.retry_input *= gain
        self.retry_input += (gain - 1) * (self.mean / self.std)
        np.minimum(self.retry_input, (1 - self.mean) / self.std, out=self.retry_input)
        return True

    def recover(self, history, frame, width, height):
        last = self.previous if self.previous is not None and self.previous['frame_id'] == frame - 1 else None
        pending = self.pending.get(frame + 1)
        next_point = fuse(pending, width, height, 'gap_fill') if pending else None
        if next_point is not None and next_point['conf'] < .75:
            next_point = None
        if (last is None and next_point is None) or not self.enhance(history):
            return None
        self.last_retry = frame
        reflected = self.pool.submit(self._reflected, self.retry_input[..., ::-1].copy())
        original_point = centroid(self._infer(self.retry_input)[0, 1], width, height)
        reflected_point = centroid(reflected.result()[1], width, height)
        if original_point is None or reflected_point is None:
            return None
        if min(original_point['conf'], reflected_point['conf']) < .75:
            return None
        a, b = ((p['x'], p['y']) for p in (original_point, reflected_point))
        scale = width / IN_W
        if math.dist(a, b) > 4 * scale:
            return None
        center = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if last is not None and next_point is not None:
            anchor = ((last['x'] + next_point['x']) / 2, (last['y'] + next_point['y']) / 2)
            limit = 12 * scale
        else:
            neighbor = last if last is not None else next_point
            anchor = (neighbor['x'], neighbor['y'])
            limit = 29 * scale
        if math.dist(center, anchor) > limit:
            return None
        return {'frame_id': frame, 'x': center[0], 'y': center[1], 'conf': max(original_point['conf'], reflected_point['conf'])}
