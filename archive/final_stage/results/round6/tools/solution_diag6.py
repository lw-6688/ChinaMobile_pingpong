"""Candidate solution for isolated testing with the official ball model."""
from __future__ import annotations

from pathlib import Path
import os
import numpy as np

from core.types import Landing
from .base_solution import BaseSolution
from .ball_detector import IN_H, IN_W
from .boundary_contact import recover_boundary_contacts, suppress_track_jumps
from .weak_turn_contact import recover_gap_turns
from .exposure_recovery import ExposureRetry as VotingBallDetector
from .ballistic_contact_events import detect_events
from .confirmed_peak import restore_supported_peaks
from .motion_evidence import MotionEvidence
from .partial_track import recover_partial_tracks
from .paddle_rejection import suppress_paddle_hits
from .plateau_contact import recover_plateaus
from .observed_turn import refine_observed_turns
from .runtime import BufferedTrtInfer
from .surface_filter import find_surface, on_visible_surface
from .stable_surface import on_stable_surface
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
        import torch
        assert torch.cuda.device_count() == 1
        with torch.cuda.device(0):
            reflected_model, _ = load_or_build(onnx, Path(context.output_dir) / "trt_cache", input_name="input", shape=(1, 9, IN_H, IN_W), log=print)
            self._reflected_infer = BufferedTrtInfer(reflected_model)
        context.info["gpu_execution"] = "original_gpu0_reflection_gpu0"
        self.detector = VotingBallDetector(self._infer, onnx, input_buffer=self._infer.input_array, mode="gap_fill", reflected_infer=self._reflected_infer)
        self.detector.detect(np.zeros((IN_H, IN_W, 3), np.uint8), IN_W, IN_H)
        self.trajectory = []
        self.table_boxes = []
        self.motion_params = json.loads((Path(__file__).resolve().parent / "configs" / "contact.json").read_text(encoding="utf-8"))
        context.info["backend"] = "tensorrt_" + how
        context.info["landing_method"] = "source_calibrated_quadratic_flight_rescue"
        context.info["runtime"] = "persistent_buffers"
        self.table = TableLocator(Path(__file__).resolve().parent / "weights" / "table.onnx")
        self.table_margin = float(json.loads((Path(__file__).resolve().parent / "configs" / "table.json").read_text())["normalized_edge_margin"])
        context.info["table_filter"] = True
        context.info["ball_fusion"] = "reliable_middle_with_original_and_reflected_gap_votes"

    def reset(self, video_meta):
        self.detector.reset()
        self.trajectory = []
        self.table_boxes = []
        self.surfaces = []
        self.motion_evidence = MotionEvidence()

    def process_frame(self, frame_rgb, frame_meta):
        self.motion_evidence.observe(frame_rgb, frame_meta["frame_id"])
        if frame_meta["frame_id"] % 15 == 0:
            box = self.table.locate(frame_rgb)
            self.table_boxes.append((frame_meta["frame_id"], box, frame_meta["width"], frame_meta["height"]))
            if box is not None:
                hull = find_surface(frame_rgb, box)
                if hull is not None:
                    self.surfaces.append((frame_meta["frame_id"], hull))
        d = self.detector.detect(frame_rgb, frame_meta["width"], frame_meta["height"])
        if d is not None:
            # Official ch1 predicts the middle of the three-frame buffer.
            self.trajectory.append((d["frame_id"], d["x"], d["y"], d["conf"]))
        return []

    def finish_video(self, video_meta):
        for d in self.detector.flush():
            self.trajectory.append((d["frame_id"], d["x"], d["y"], d["conf"]))
        params = dict(self.motion_params)
        scale = video_meta.width / 1920
        params["minimum_side_speed"] *= scale
        params["motion_noise"] *= scale
        params["flight_residual"] *= scale
        events = detect_events(self.trajectory, params)
        result = []
        for f, x, y in events:
            valid = [item for item in self.table_boxes if item[1] is not None]
            if valid:
                _, box, w, h = min(valid, key=lambda item: abs(item[0]-f))
                margin_x, margin_y = 50. + self.table_margin*w, 50. + self.table_margin*h
                if not (box[0]-margin_x <= x <= box[2]+margin_x and box[1]-margin_y <= y <= box[3]+margin_y):
                    continue
            result.append(Landing(frame_id=f, x=x, y=y))
        result = refine_observed_turns(result, self.trajectory, video_meta.width)
        result = [event for event in result if on_visible_surface(event, self.surfaces, video_meta.width)]
        result = restore_supported_peaks(
            result, self.trajectory, self.surfaces, video_meta.width, self.motion_params['motion_noise'],
        )
        result = [event for event in result if on_stable_surface(event, self.surfaces, video_meta.width)]

        def occlusion_evidence(frame, x, y):
            return self.motion_evidence.local_change(frame, x, y, video_meta.width, video_meta.height)

        result = recover_partial_tracks(
            result, self.trajectory, self.surfaces, video_meta.width, self.motion_params, occlusion_evidence,
        )
        result = suppress_paddle_hits(
            result, self.trajectory, self.table_boxes, video_meta.width, self.motion_params['motion_noise'],
        )
        result = recover_plateaus(
            result, self.trajectory, self.surfaces, self.table_boxes, video_meta.width, self.motion_params,
        )
        result = recover_boundary_contacts(
            result, self.trajectory, self.surfaces, self.table_boxes,
            video_meta.width, video_meta.height, self.table_margin,
        )
        result = recover_gap_turns(
            result, self.trajectory, self.surfaces, self.table_boxes,
            video_meta.width, video_meta.height, self.table_margin,
        )
        result = suppress_track_jumps(result, self.trajectory, video_meta.width)
        dump_dir = os.environ.get("PP_DIAG_DIR")
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
            payload = {
                "video_id": video_meta.video_id,
                "angle": video_meta.angle,
                "width": video_meta.width,
                "height": video_meta.height,
                "trajectory": [[int(f), float(x), float(y), float(c)] for f, x, y, c in self.trajectory],
                "surfaces": [[int(f), [[int(pt[0][0]), int(pt[0][1])] for pt in hull]] for f, hull in self.surfaces],
                "table_boxes": [[int(f), None if b is None else [float(v) for v in b], int(w), int(h)] for f, b, w, h in self.table_boxes],
                "events": [[int(e.frame_id), float(e.x), float(e.y)] for e in result],
            }
            with open(os.path.join(dump_dir, video_meta.video_id + ".json"), "w") as fh:
                json.dump(payload, fh)
        return result
