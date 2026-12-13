"""Denoise a ball centroid when both views support a single compact cluster."""
import math
import statistics

from . import ball_vote_detector, dual_ball_vote_detector
from .ball_detector import IN_W
from .solution import Solution as Current


class Solution(Current):
    def prepare(self, context):
        ordinary_fuse = ball_vote_detector.fuse
        super().prepare(context)

        def supported_centroid(votes, width, height, mode):
            primary = ordinary_fuse(votes,width,height,mode)
            if primary is None:
                return None
            baseline=(primary['x'],primary['y'])
            observations=[]
            for channel, heat in votes.items():
                mark=ball_vote_detector.centroid(heat,width,height)
                if mark and math.dist(baseline,(mark['x'],mark['y'])) <= 4 * width / IN_W:
                    observations.append((channel,mark))
            if len(observations)<4 or sum(channel>=3 for channel,_ in observations) not in (2,3):
                return primary
            return {**primary,'x':statistics.median(m['x'] for _,m in observations),
                    'y':statistics.median(m['y'] for _,m in observations)}

        ball_vote_detector.fuse = dual_ball_vote_detector.fuse = supported_centroid
