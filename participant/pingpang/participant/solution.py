"""Candidate solution for isolated testing with the official ball model."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from core.types import Landing
from .base_solution import BaseSolution
from .ball_detector import IN_H, IN_W, BallDetector
from .landing_events import detect_events
from .runtime import BufferedTrtInfer


class Solution(BaseSolution):
    def prepare(self, context):
        from core.trt import load_or_build
        onnx = Path(__file__).resolve().parent / "weights" / "ball.onnx"
        model, how = load_or_build(
            onnx, Path(context.output_dir) / "trt_cache", input_name="input",
            shape=(1, 9, IN_H, IN_W), log=print)
        self._infer = BufferedTrtInfer(model)
        self.detector = BallDetector(self._infer, onnx, input_buffer=self._infer.input_array)
        self.detector.detect(np.zeros((IN_H, IN_W, 3), np.uint8), IN_W, IN_H)
        self.trajectory = []
        context.info["backend"] = "tensorrt_" + how
        context.info["landing_method"] = "projected_velocity_change"
        context.info["runtime"] = "persistent_buffers"

    def reset(self, video_meta):
        self.detector.reset()
        self.trajectory = []

    def process_frame(self, frame_rgb, frame_meta):
        d = self.detector.detect(frame_rgb, frame_meta["width"], frame_meta["height"])
        if d is not None:
            # Official ch1 predicts the middle of the three-frame buffer.
            self.trajectory.append((max(0, frame_meta["frame_id"]-1), d["x"], d["y"], d["conf"]))
        return []

    def finish_video(self, video_meta):
        return [Landing(frame_id=f, x=x, y=y) for f, x, y in detect_events(self.trajectory)]
