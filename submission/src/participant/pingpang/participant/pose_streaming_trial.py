"""Experimental wrist confirmation for fast-turn landing candidates."""
from collections import OrderedDict
from math import hypot
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .solution_v6 import Solution as V6Solution


POSE_SIZE = 640
MIN_IMPULSE = 40.0
MAX_WRIST_DISTANCE = 1.6
MIN_APPROACH = 0.15


def turn_impulse(past, center, future, width):
    horizontal = future[0] - 2 * center[0] + past[0]
    vertical = future[1] - 2 * center[1] + past[1]
    return hypot(horizontal, vertical) * 1920 / width


def resize_pose_view(rgb):
    height, width = rgb.shape[:2]
    ratio = min(1.0, POSE_SIZE / max(height, width))
    return cv2.resize(rgb, (max(1, int(width * ratio)), max(1, int(height * ratio))))


class WristReview:
    def __init__(self, model_path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("Wrist review requires the ONNX Runtime CUDA provider")
        self.input_name = self.session.get_inputs()[0].name
        self.input = np.full((1, 3, POSE_SIZE, POSE_SIZE), 114, dtype=np.float32)
        self.session.run(None, {self.input_name: self.input})

    def nearby_wrists(self, rgb, point):
        height, width = rgb.shape[:2]
        self.input.fill(114)
        self.input[0, :, :height, :width] = rgb[..., ::-1].transpose(2, 0, 1)
        boxes, poses = self.session.run(None, {self.input_name: self.input})
        poses = poses[0, boxes[0, :, 4] >= 0.45]
        shoulders = poses[:, (5, 6), :]
        elbows = poses[:, (7, 8), :]
        wrists = poses[:, (9, 10), :]
        forearm = np.linalg.norm(wrists[..., :2] - elbows[..., :2], axis=-1)
        distance = np.linalg.norm(wrists[..., :2] - point, axis=-1)
        confirmed = (
            (shoulders[..., 2] >= 0.6)
            & (elbows[..., 2] >= 0.45)
            & (wrists[..., 2] >= 0.8)
            & (forearm >= 8)
            & (distance <= MAX_WRIST_DISTANCE * forearm)
        )
        return [
            (side, shoulders[person, side, :2], forearm[person, side], distance[person, side])
            for person, side in zip(*np.nonzero(confirmed))
        ]


class Solution(V6Solution):
    def prepare(self, context):
        super().prepare(context)
        path = Path(__file__).resolve().parent / "weights" / "rtmo-s.onnx"
        self.review = WristReview(path)
        self.review_counts = {"eligible_events": 0, "pose_frames": 0, "rejected_events": 0}
        context.info["wrist_review"] = self.review_counts

    def reset(self, video_meta):
        super().reset(video_meta)
        self.review_frames = {}
        self.recent_frames = OrderedDict()

    def process_frame(self, frame_rgb, frame_meta):
        self.recent_frames[frame_meta["frame_id"]] = frame_rgb
        # The ball detector finalizes observations two frames behind the decoder.
        # Keep the event frame and its successor until all three track points arrive.
        if len(self.recent_frames) > 6:
            self.recent_frames.popitem(last=False)

        start = len(self.trajectory)
        result = super().process_frame(frame_rgb, frame_meta)
        if len(self.trajectory) > start and len(self.trajectory) >= 3:
            past, center, future = self.trajectory[-3:]
            if (
                center[0] == past[0] + 1
                and future[0] == center[0] + 1
                and turn_impulse(past[1:3], center[1:3], future[1:3], frame_meta["width"]) >= MIN_IMPULSE
            ):
                for index in (center[0], future[0]):
                    if index in self.recent_frames and index not in self.review_frames:
                        self.review_frames[index] = resize_pose_view(self.recent_frames[index])
        return result

    def finish_video(self, video_meta):
        events = super().finish_video(video_meta)
        track = {int(frame): np.array([x, y]) for frame, x, y, _ in self.trajectory}
        result = []
        for event in events:
            frame = event.frame_id
            window = (frame - 1, frame, frame + 1)
            if not all(index in track for index in window):
                result.append(event)
                continue
            past, center, future = (track[index] for index in window)
            if turn_impulse(past, center, future, video_meta.width) < MIN_IMPULSE:
                result.append(event)
                continue

            self.review_counts["eligible_events"] += 1
            contact = self._nearby_wrists(frame, center, video_meta)
            after = self._nearby_wrists(frame + 1, future, video_meta) if contact else ()
            if any(
                side == next_side
                and np.linalg.norm(shoulder - next_shoulder) <= 0.6 * length
                and current_distance - next_distance >= MIN_APPROACH * length
                for side, shoulder, length, current_distance in contact
                for next_side, next_shoulder, _, next_distance in after
            ):
                self.review_counts["rejected_events"] += 1
            else:
                result.append(event)
        self.review_frames.clear()
        self.recent_frames.clear()
        return result

    def _nearby_wrists(self, frame, ball, video_meta):
        image = self.review_frames.get(frame)
        if image is None:
            original = self.recent_frames.get(frame)
            if original is None:
                return ()
            image = resize_pose_view(original)
        height, width = image.shape[:2]
        ratio = np.array([width / video_meta.width, height / video_meta.height])
        self.review_counts["pose_frames"] += 1
        return self.review.nearby_wrists(image, ball * ratio)
