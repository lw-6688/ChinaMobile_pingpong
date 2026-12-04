"""Apply multi-view centroid denoising only when bright image content is scarce."""
import math
import statistics

import numpy as np

from . import ball_vote_detector, dual_ball_vote_detector
from .ball_detector import IN_W
from .plateau_contact import Solution as Plateau


class Solution(Plateau):
    def prepare(self, context):
        original = ball_vote_detector.fuse
        super().prepare(context)
        self.lighting = {}
        self.flush_offset = 0

        def consensus(votes, width, height, mode):
            result = original(votes,width,height,mode)
            frame = self.detector.frame - 2 + self.flush_offset
            if self.flush_offset:
                self.flush_offset += 1
            if result is None or not all(self.lighting.get(f,False) for f in range(frame-1,frame+2)):
                return result
            center = (result['x'],result['y'])
            close = []
            for channel, heat in votes.items():
                p = ball_vote_detector.centroid(heat,width,height)
                if p and math.dist(center,(p['x'],p['y'])) <= 4*width/IN_W:
                    close.append((channel,p))
            if len(close)<4 or sum(ch>=3 for ch,_ in close) not in (2,3):
                return result
            return {**result,'x':statistics.median(p['x'] for _,p in close),
                    'y':statistics.median(p['y'] for _,p in close)}

        ball_vote_detector.fuse = dual_ball_vote_detector.fuse = consensus

    def reset(self, video_meta):
        super().reset(video_meta)
        self.lighting = {}
        original_observe = self.motion_evidence.observe

        def observe(frame, frame_id):
            original_observe(frame, frame_id)
            gray = self.motion_evidence.previous
            cutoffs = [[.98, .995], [143, 164]]
            highlights = np.quantile(gray,cutoffs[0])
            self.lighting[frame_id] = bool(np.all(highlights <= cutoffs[1]))

        self.motion_evidence.observe = observe

    def finish_video(self, video_meta):
        self.flush_offset=1
        try:
            return super().finish_video(video_meta)
        finally:
            self.flush_offset=0
