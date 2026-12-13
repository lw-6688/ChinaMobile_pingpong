"""Recover a brief tabletop-corner contact supported by a change in flight speed."""

import cv2
import numpy as np

from core.types import Landing

from .body_occlusion_trial import Solution as BodyOcclusionSolution
from .landing_events import PARAMS


TIME = np.arange(-3, 4)
SMOOTH = np.column_stack((np.ones(7), TIME, TIME * TIME))
CONTACT = np.column_stack((SMOOTH, np.maximum(0, TIME)))
SMOOTH_SOLVE = np.linalg.pinv(SMOOTH)
CONTACT_SOLVE = np.linalg.pinv(CONTACT)


def boundaries(surfaces):
    for frame, hull in surfaces:
        vertices = np.asarray(hull, dtype=np.float32).reshape(-1, 2)
        if len(vertices) < 3:
            continue
        sides = np.roll(vertices, -1, axis=0) - vertices
        lengths = np.linalg.norm(sides, axis=1)
        midpoint = vertices.mean(axis=0) - vertices
        orientation = np.sign(sides[:, 0] * midpoint[:, 1] - sides[:, 1] * midpoint[:, 0])
        normals = np.column_stack((-sides[:, 1], sides[:, 0]))
        normals *= (orientation / np.maximum(lengths, 1))[:, None]
        yield frame, vertices, lengths, normals


def crosses_corner(boundary, before, center, after, scale):
    _, vertices, lengths, normals = boundary
    before_distances = np.einsum('ij,ij->i', normals, before - vertices)
    after_distances = np.einsum('ij,ij->i', normals, after - vertices)
    entry = np.argmin(before_distances)
    exit_ = np.argmin(after_distances)
    separation = abs(entry - exit_)
    if separation not in (1, len(vertices) - 1) or np.dot(normals[entry], normals[exit_]) > 0.7:
        return False
    if min(lengths[entry], lengths[exit_]) < 30 * scale:
        return False
    if max(before_distances[entry], after_distances[exit_]) >= -3 * scale:
        return False
    if cv2.pointPolygonTest(vertices, tuple(map(float, center)), False) < 0:
        return False
    corner = vertices[max(entry, exit_)] if separation == 1 else vertices[0]
    return np.linalg.norm(center - corner) <= 25 * scale


def braking_supported(series, noise):
    smooth_fit = SMOOTH_SOLVE @ series
    contact_fit = CONTACT_SOLVE @ series
    smooth_error = np.linalg.norm(series - SMOOTH @ smooth_fit)
    contact_error = np.linalg.norm(series - CONTACT @ contact_fit)
    velocity = series[4] - series[2]
    braking = -np.dot(contact_fit[-1], velocity) / np.linalg.norm(velocity)
    return contact_error <= 0.90 * smooth_error and braking >= noise


def recover_corner_contacts(events, trajectory, surfaces, width, motion_noise):
    scale = width / 1920
    track = {int(frame): (x, y) for frame, x, y, confidence in trajectory if confidence >= 0.75}
    tabletop = list(boundaries(surfaces))
    result = list(events)
    min_gap = PARAMS['min_gap_frames']
    occupied = {frame for event in result
                for frame in range(event.frame_id - min_gap + 1, event.frame_id + min_gap)}
    for frame in sorted(track):
        if frame in occupied:
            continue
        window = range(frame - 3, frame + 4)
        if not all(index in track for index in window):
            continue
        series = np.array([track[index] for index in window])
        before, center, after = series[2:5]
        if not before[1] < center[1] < after[1]:
            continue
        nearby = sorted((row for row in tabletop if abs(row[0] - frame) <= 23),
                        key=lambda row: abs(row[0] - frame))[:3]
        if sum(crosses_corner(row, before, center, after, scale) for row in nearby) < 2:
            continue
        if braking_supported(series, motion_noise * scale):
            result.append(Landing(frame_id=frame, x=float(center[0]), y=float(center[1])))
            occupied.update(range(frame - min_gap + 1, frame + min_gap))
    return sorted(result, key=lambda event: event.frame_id)


class Solution(BodyOcclusionSolution):
    def finish_video(self, video_meta):
        events = super().finish_video(video_meta)
        return recover_corner_contacts(
            events, self.trajectory, self.surfaces, video_meta.width, self.motion_params['motion_noise'],
        )
