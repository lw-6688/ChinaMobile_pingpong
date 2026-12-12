"""Use robust weights as a second detector while retaining all V6 landing events."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from core.trt import load_or_build
from .ball_detector import IN_H, IN_W
from .ball_vote_detector import centroid, fuse
from .landing_events import PARAMS
from .partial_track import supported_inside
from .runtime import BufferedTrtInfer
from .solution import Solution as V6Solution


class AuxiliaryDetector:
    def __init__(self, base, original, reflected, reflected_device):
        self.base = base
        self.original = original
        self.reflected = reflected
        self.reflected_device = reflected_device
        self.input = np.empty_like(base.retry_input)
        self.previous = None
        self.recoveries = []

    def reset(self):
        self.base.reset()
        self.previous = None
        self.recoveries.clear()

    def flush(self):
        return self.base.flush()

    def reflect(self, array):
        with torch.cuda.device(self.reflected_device):
            heat = self.reflected(array)[0, 1]
            return heat[:, ::-1].copy()

    def detect(self, frame, width, height):
        history = self.base._buf[-3:]
        point = self.base.detect(frame, width, height)
        minimum = PARAMS['min_confidence']
        if point is not None and point['conf'] >= minimum:
            self.previous = point
            return point

        target = self.base.frame - 2
        before = self.previous
        if len(history) != 3 or before is None or not 1 <= target - before['frame_id'] <= 2:
            return point
        after = None
        for offset in (1, 2):
            votes = self.base.pending.get(target + offset)
            if votes:
                evidence = fuse(votes, width, height, 'gap_fill')
                if evidence is not None and evidence['conf'] >= minimum:
                    after = (evidence, offset)
                    break
        if after is None:
            return point

        np.concatenate(history, axis=0, out=self.input[0])
        future = self.base.pool.submit(self.reflect, np.ascontiguousarray(self.input[..., ::-1]))
        a = centroid(self.original(self.input)[0, 1], width, height)
        b = centroid(future.result(), width, height)
        if a is None or b is None or min(a['conf'], b['conf']) < minimum:
            return point
        scale = width / IN_W
        if math.hypot(a['x'] - b['x'], a['y'] - b['y']) > 4 * scale:
            return point
        x, y = (a['x'] + b['x']) / 2, (a['y'] + b['y']) / 2
        evidence, offset = after
        left_span = target - before['frame_id']
        fraction = left_span / (left_span + offset)
        expected_x = before['x'] + fraction * (evidence['x'] - before['x'])
        expected_y = before['y'] + fraction * (evidence['y'] - before['y'])
        if math.hypot(x - expected_x, y - expected_y) <= 12 * scale:
            self.recoveries.append((target, x, y, max(a['conf'], b['conf'])))
        return point


class Solution(V6Solution):
    def prepare(self, context):
        super().prepare(context)
        weights = Path(__file__).with_name('weights') / 'robust' / 'ball.onnx'
        cache = Path(context.output_dir) / 'trt_cache'
        device = 1 if torch.cuda.device_count() > 1 else 0
        shape = (1, 9, IN_H, IN_W)
        model, _ = load_or_build(weights, cache, input_name='input', shape=shape, log=print)
        original = BufferedTrtInfer(model)
        with torch.cuda.device(device):
            model, _ = load_or_build(weights, cache, input_name='input', shape=shape, log=print)
            reflected = BufferedTrtInfer(model)
        self.detector = AuxiliaryDetector(self.detector, original, reflected, device)
        context.info['auxiliary_model'] = 'robust_detector_for_short_gaps'

    def finish_video(self, video_meta):
        confirmed = super().finish_video(video_meta)
        if not self.detector.recoveries:
            return confirmed
        original = self.trajectory
        alternative = {p[0]: p for p in original}
        alternative.update({p[0]: p for p in self.detector.recoveries})
        self.trajectory = sorted(alternative.values())
        try:
            candidates = super().finish_video(video_meta)
        finally:
            self.trajectory = original
        kept = list(confirmed)
        for event in candidates:
            if not any(abs(event.frame_id - p[0]) <= 1 for p in self.detector.recoveries):
                continue
            if any(abs(event.frame_id - e.frame_id) < PARAMS['min_gap_frames'] for e in kept):
                continue
            if supported_inside(event.frame_id, (event.x, event.y), self.surfaces, margin=0):
                kept.append(event)
        return sorted(kept, key=lambda event: event.frame_id)
