"""Denoise a ball observation only in persistently dim input."""
import math
import statistics

import numpy as np

from .ball_detector import IN_W
from .ball_vote_detector import centroid
from .exposure_recovery import ExposureRetry


class DimRecovery(ExposureRetry):
    def reset(self):
        super().reset()
        self.lighting = {}

    def observe_lighting(self, frame, gray):
        near_highlight, highlight = np.quantile(gray, [.98,.995])
        self.lighting[frame] = bool(near_highlight <= 143 and highlight <= 164)

    def _combine(self, frame, votes, width, height):
        baseline = super()._combine(frame, votes, width, height)
        if baseline is None or not all(self.lighting.get(f,False) for f in range(frame-1,frame+2)):
            return baseline
        center = (baseline['x'],baseline['y'])
        near = []
        for channel, heat in votes.items():
            point = centroid(heat,width,height)
            if point and math.dist(center,(point['x'],point['y'])) <= 4*width/IN_W:
                near.append((channel,point))
        if len(near)<4 or not 2 <= sum(channel>=3 for channel,_ in near) <= 3:
            return baseline
        return {**baseline,'x':statistics.median(p['x'] for _,p in near),
                'y':statistics.median(p['y'] for _,p in near)}
