"""Candidate solution for isolated testing with the official ball model."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from core.types import Landing
from .base_solution import BaseSolution
from .ball_detector import IN_H, IN_W
from .heat_ensemble_ball_detector import HeatEnsembleBallDetector as VotingBallDetector
from .landing_events import detect_events
from .runtime import BufferedTrtInfer
from .table_locator import TableLocator
import json


class Solution(BaseSolution):
    def prepare(self, context):
        from core.trt import load_or_build
        onnx = Path(__file__).resolve().parent / "weights" / "ball.onnx"
        model, how = load_or_build(
            onnx, Path(context.output_dir) / "trt_cache", input_name="input",
            shape=(1, 9, IN_H, IN_W), log=print)
        self._infer = BufferedTrtInfer(model)
        self.detector = VotingBallDetector(self._infer, onnx, input_buffer=self._infer.input_array, mode="gap_fill")
        self.detector.score_threshold=float(json.loads((Path(__file__).resolve().parent/'configs/heat.json').read_text(encoding='utf-8'))['score_threshold'])
        self.detector.detect(np.zeros((IN_H, IN_W, 3), np.uint8), IN_W, IN_H)
        self.detector.combine_mode="mean"
        self.trajectory = []
        self.table_boxes = []
        context.info["backend"] = "tensorrt_" + how
        context.info["landing_method"] = "projected_velocity_change"
        context.info["runtime"] = "persistent_buffers"
        self.table = TableLocator(Path(__file__).resolve().parent / "weights" / "table.onnx")
        self.table_margin = float(json.loads((Path(__file__).resolve().parent / "configs" / "table.json").read_text())["normalized_edge_margin"])
        context.info["table_filter"] = True
        context.info["ball_fusion"] = "mean_heat_with_source_calibrated_threshold"

    def reset(self, video_meta):
        self.detector.reset()
        self.detector.combine_mode="mean"
        self.trajectory = []
        self.table_boxes = []

    def process_frame(self, frame_rgb, frame_meta):
        if frame_meta["frame_id"] % 15 == 0:
            box = self.table.locate(frame_rgb)
            self.table_boxes.append((frame_meta["frame_id"], box, frame_meta["width"], frame_meta["height"]))
        d = self.detector.detect(frame_rgb, frame_meta["width"], frame_meta["height"])
        if d is not None:
            # Official ch1 predicts the middle of the three-frame buffer.
            self.trajectory.append((d["frame_id"], d["x"], d["y"], d["conf"]))
        return []

    def finish_video(self, video_meta):
        for d in self.detector.flush():
            self.trajectory.append((d["frame_id"], d["x"], d["y"], d["conf"]))
        events = detect_events(self.trajectory)
        result = []
        for f, x, y in events:
            valid = [item for item in self.table_boxes if item[1] is not None]
            if valid:
                _, box, w, h = min(valid, key=lambda item: abs(item[0]-f))
                margin_x, margin_y = 50. + self.table_margin*w, 50. + self.table_margin*h
                if not (box[0]-margin_x <= x <= box[2]+margin_x and box[1]-margin_y <= y <= box[3]+margin_y):
                    continue
            result.append(Landing(frame_id=f, x=x, y=y))
        return result
