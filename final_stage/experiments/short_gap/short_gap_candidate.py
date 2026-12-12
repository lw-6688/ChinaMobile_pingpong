"""Experimental V6 extension for contacts inside a short unobserved interval."""

from __future__ import annotations

import math

import numpy as np

from core.types import Landing
from .landing_events import PARAMS
from .partial_track import supported_inside
from .solution import Solution as V6Solution


def recover_hidden_contacts(events, trajectory, surfaces, width, fps, params):
    points = {}
    for frame, x, y, confidence in trajectory:
        if confidence >= PARAMS['min_confidence'] and all(map(math.isfinite, (x, y))):
            points[int(frame)] = (x, y)

    scale = width / 1920
    speed_scale = scale * 25 / fps
    noise = params['motion_noise'] * speed_scale
    residual_limit = params['flight_residual'] * scale
    impulse_min = PARAMS['min_velocity_drop'] * speed_scale
    reversal_speed = PARAMS['racket_reversal_speed'] * speed_scale
    side_count = int(params['flight_points'])
    # Restrict extrapolation to 120 ms of missing frames.
    max_missing = int(0.12 * fps)
    event_spacing = PARAMS['min_gap_frames']
    frames = sorted(points)
    candidates = []

    for index in range(side_count, len(frames) - side_count + 1):
        left_end, right_start = frames[index - 1:index + 1]
        if not 2 <= right_start - left_end - 1 <= max_missing:
            continue
        left = frames[index - side_count:index]
        right = frames[index:index + side_count]
        if left[-1] - left[0] != side_count - 1 or right[-1] - right[0] != side_count - 1:
            continue
        if any(left_end < event.frame_id + event_spacing and
               right_start > event.frame_id - event_spacing for event in events):
            continue

        times = np.asarray(left + right, dtype=float) - left_end
        positions = np.asarray([points[frame] for frame in left + right], dtype=float)
        linear = np.column_stack((np.ones_like(times), times))
        left_model = np.linalg.lstsq(linear[:side_count], positions[:side_count], rcond=None)[0]
        right_model = np.linalg.lstsq(linear[side_count:], positions[side_count:], rcond=None)[0]
        # Image y grows downwards. A hidden bounce requires a clear downward
        # approach and upward departure, with no strong horizontal reversal.
        before_x, before_y = left_model[1]
        after_x, after_y = right_model[1]
        impulse = before_y - after_y
        if before_y < noise or after_y > -noise or impulse < impulse_min:
            continue
        if before_x * after_x < 0 and min(abs(before_x), abs(after_x)) >= reversal_speed:
            continue

        fit = np.concatenate((linear[:side_count] @ left_model, linear[side_count:] @ right_model))
        fit_error = positions - fit
        if np.linalg.norm(fit_error, axis=1).max() > residual_limit:
            continue
        contact_time = float((right_model[0, 1] - left_model[0, 1]) / impulse)
        offset = math.floor(contact_time + 0.5)
        if not 1 <= offset < right_start - left_end:
            continue
        left_contact = left_model[0] + contact_time * left_model[1]
        right_contact = right_model[0] + contact_time * right_model[1]
        if abs(left_contact[0] - right_contact[0]) > 2 * residual_limit:
            continue

        # A continuous flight is a competing explanation for an apparent turn.
        quadratic = np.column_stack((linear, times * times))
        flight_model = np.linalg.lstsq(quadratic, positions[:, 1], rcond=None)[0]
        flight_error = np.linalg.norm(positions[:, 1] - quadratic @ flight_model)
        if flight_error - np.linalg.norm(fit_error[:, 1]) < residual_limit:
            continue
        frame = left_end + offset
        center = tuple(float(v) for v in (left_contact + right_contact) / 2)
        if supported_inside(frame, center, surfaces, margin=0):
            candidates.append((impulse, Landing(frame, *center)))

    kept = list(events)
    for _, candidate in sorted(candidates, key=lambda item: -item[0]):
        if all(abs(candidate.frame_id - event.frame_id) >= event_spacing for event in kept):
            kept.append(candidate)
    return sorted(kept, key=lambda event: event.frame_id)


class Solution(V6Solution):
    def finish_video(self, video_meta):
        events = super().finish_video(video_meta)
        return recover_hidden_contacts(
            events, self.trajectory, self.surfaces, video_meta.width, video_meta.fps,
            self.motion_params,
        )
