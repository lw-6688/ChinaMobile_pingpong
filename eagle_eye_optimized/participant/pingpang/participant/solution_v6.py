"""Candidate solution for isolated testing with the official ball model."""
from __future__ import annotations

from pathlib import Path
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
        import os
        backend = os.environ.get('PP_BACKEND','trt')
        if backend == 'trt':
            from core.trt import load_or_build
            onnx = Path(__file__).resolve().parent / "weights" / "ball.onnx"
            model, how = load_or_build(
                onnx, Path(context.output_dir) / "trt_cache", input_name="input",
                shape=(1, 9, IN_H, IN_W), log=print)
            self._infer = BufferedTrtInfer(model)
            import torch
            device_count = torch.cuda.device_count()
            if device_count == 0:
                raise RuntimeError("A CUDA GPU is required for ball inference")
            reflected_device = int(device_count >= 2)
            with torch.cuda.device(reflected_device):
                reflected_model, _ = load_or_build(onnx, Path(context.output_dir) / "trt_cache", input_name="input", shape=(1, 9, IN_H, IN_W), log=print)
                self._reflected_infer = BufferedTrtInfer(reflected_model)
            context.info["gpu_execution"] = f"original_gpu0_reflection_gpu{reflected_device}"
        else:
            from .ort_backend import Forward
            onnx = Path(__file__).resolve().parent / "weights" / "ball.onnx"
            self._infer = self._reflected_infer = Forward(onnx, backend)
            reflected_device = None
            context.info['gpu_execution'] = 'ORT-' + backend
        self.detector = VotingBallDetector(
            self._infer, onnx, input_buffer=self._infer.input_array, mode="gap_fill",
            reflected_infer=self._reflected_infer, reflected_device=reflected_device,
        )
        self.detector.detect(np.zeros((IN_H, IN_W, 3), np.uint8), IN_W, IN_H)
        self.trajectory = []
        self.table_boxes = []
        self.motion_params = json.loads((Path(__file__).resolve().parent / "configs" / "contact.json").read_text(encoding="utf-8"))
        context.info["backend"] = ("tensorrt_" + how) if backend == "trt" else "ort_" + backend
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
        # Motion in pixels per frame changes with image geometry.
        from .landing_events import PARAMS
        params["min_velocity_drop"] = PARAMS["min_velocity_drop"] * video_meta.height / 1080
        params["racket_reversal_speed"] = PARAMS["racket_reversal_speed"] * scale
        events = detect_events(self.trajectory, params)
        result = []
        for f, x, y in events:
            valid = [item for item in self.table_boxes if item[1] is not None]
            valid = [item for item in valid if abs(item[0]-f) <= 30]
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
        return suppress_track_jumps(result, self.trajectory, video_meta.width)
