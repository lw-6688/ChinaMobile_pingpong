"""Reject frontal-view landing candidates with visible net-tape motion."""

from collections import OrderedDict

import cv2
import numpy as np

from .corner_contact_trial import Solution as CornerContactSolution


def tape_region(box, width, height):
    left, top, right, bottom = box
    margin = 0.16 * (right - left)
    return (
        max(0, int(left - margin)), max(0, int(top)),
        min(width, int(right + margin)), min(height, int(top + 0.70 * (bottom - top))),
    )


def locate_tape(image, box, offset):
    left, top, right, bottom = box
    x0, y0 = offset
    span = right - left
    depth = bottom - top
    height, width = image.shape
    edges = cv2.Canny(image, 26, 70)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360, threshold=max(18, int(0.19 * span)),
        minLineLength=max(35, int(0.46 * span)), maxLineGap=max(5, int(0.11 * span)),
    )
    if lines is None:
        return None

    xs = np.arange(width)
    global_x = xs + x0
    outside = (global_x < left - 2) | (global_x > right + 2)
    inside = (global_x >= left) & (global_x <= right)
    midpoint = int(np.clip((left + right) / 2 - x0, 0, width - 1))
    best = None
    for ax, ay, bx, by in lines[:, 0, :]:
        if bx == ax:
            continue
        slope = (by - ay) / (bx - ax)
        if abs(slope) > 0.04:
            continue
        y = ay + slope * (xs - ax)
        if not top + 0.08 * depth <= y[midpoint] + y0 <= top + 0.57 * depth:
            continue
        for adjustment in range(-3, 4):
            rows = np.rint(y + adjustment).astype(int)
            if rows.min() < 5 or rows.max() >= height - 5:
                continue
            ridge = image[rows, xs].astype(float) - 0.5 * (
                image[rows - 4, xs].astype(float) + image[rows + 4, xs]
            )
            if (ridge[inside] > 12).mean() < 0.40 or np.count_nonzero(ridge[outside] > 12) < 9:
                continue
            strength = np.clip(ridge, 0, 45).sum() + 0.6 * np.clip(ridge[outside], 0, 45).sum()
            if best is None or strength > best[0]:
                best = strength, rows
    return None if best is None else best[1]


def ridge_positions(image, tape, radius):
    gray = cv2.blur(image, (9, 1))
    xs = np.arange(len(tape))
    offsets = np.arange(-radius, radius + 1)[:, None]
    sample = np.clip(tape[None] + offsets, 0, image.shape[0] - 1)
    profile = gray[sample, xs].astype(float)
    best = np.argmax(profile, axis=0)
    contrast = profile[best, xs] - 0.5 * (profile[0] + profile[-1])
    return tape + best - radius, contrast


def tape_rebounded(images, tape, event, offset, box, scale):
    x0, y0 = offset
    x = int(round(event.x - x0))
    if not 0 <= x < len(tape) or not 2 * scale <= tape[x] + y0 - event.y <= 15 * scale:
        return False

    ranks, contrast = map(np.asarray, zip(*(
        ridge_positions(image, tape, max(3, round(5 * scale))) for image in images
    )))
    pre = np.median(ranks[:3], axis=0)
    stable = ((np.ptp(ranks[:3], axis=0) <= max(1, round(scale)))
              & (np.min(contrast[:3], axis=0) >= 7)
              & (np.abs(pre - tape) <= 3 * scale))
    xs = np.arange(len(tape))
    local = stable & (abs(xs - x) <= 22 * scale)
    left, _, right, _ = box
    span = right - left
    # Anchor against the tape near its posts, where a local impact should move it less.
    end = (xs + x0 <= left + 0.12 * span) | (xs + x0 >= right - 0.12 * span)
    reference = stable & end & (abs(xs - x) >= 45 * scale)
    if np.count_nonzero(local) < 16 * scale or np.count_nonzero(reference) < 25 * scale:
        return False

    previous_down = False
    for frame in range(3, len(images)):
        visible = contrast[frame] >= 7
        sample = local & visible
        anchor = reference & visible
        if np.count_nonzero(sample) < 0.6 * np.count_nonzero(local) or np.count_nonzero(anchor) < 25 * scale:
            previous_down = False
            continue
        shift = ranks[frame] - pre
        camera_shift = np.median(shift[anchor])
        local_shift = np.median(shift[sample]) - camera_shift
        if previous_down and abs(camera_shift) <= 1.5 * scale and local_shift <= -0.55 * scale:
            return True
        previous_down = abs(camera_shift) <= 1.5 * scale and local_shift >= 1.0 * scale
    return False


class Solution(CornerContactSolution):
    def prepare(self, context):
        super().prepare(context)
        self.net_counts = {'turn_windows': 0, 'tapes_located': 0, 'rejected': 0}
        context.info['net_review'] = self.net_counts

    def reset(self, video_meta):
        super().reset(video_meta)
        self.frontal = str(video_meta.angle).strip().rstrip('度') == '0'
        self.net_frames = OrderedDict()
        self.net_pending = set()
        self.net_windows = {}
        self._gain_set = False

    def process_frame(self, frame_rgb, frame_meta):
        if not self._gain_set:
            self._gain_set = True
            small = cv2.resize(frame_rgb, (512, 288), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            luma = (small @ np.array([0.2126, 0.7152, 0.0722], np.float32)).reshape(-1)
            mean_luma = float(luma.mean())
            bright_fraction = float((luma > 0.9).mean())
            gain = 1.25 if (mean_luma < 0.36 and bright_fraction < 0.001) else 1.0
            self.detector.set_gain(gain)
        observed = len(self.trajectory)
        result = super().process_frame(frame_rgb, frame_meta)
        if not self.frontal:
            return result

        index = frame_meta['frame_id']
        self.net_frames[index] = frame_rgb
        if len(self.net_frames) > 10:
            self.net_frames.popitem(last=False)

        if len(self.trajectory) > observed and len(self.trajectory) >= 3:
            previous, turn, following = self.trajectory[-3:]
            frame = turn[0]
            noise = 0.5 * self.motion_params['motion_noise'] * frame_meta['width'] / 1920
            if (previous[0] == frame - 1 and following[0] == frame + 1
                    and min(turn[2] - previous[2], turn[2] - following[2]) >= noise):
                self.net_pending.add(frame)
        frame = index - 4
        if frame in self.net_pending:
            self.net_pending.remove(frame)
            self._save_tape_window(frame, frame_meta['width'], frame_meta['height'])
        return result

    def _save_tape_window(self, frame, width, height):
        frames = range(frame - 3, frame + 5)
        if not all(index in self.net_frames for index in frames):
            return
        nearest = min(((abs(at - frame), box) for at, box, _, _ in self.table_boxes if box is not None),
                      default=(0, None), key=lambda item: item[0])
        distance, box = nearest
        if box is None or distance > 18:
            return
        x0, y0, x1, y1 = tape_region(box, width, height)
        if x1 - x0 < 60 or y1 - y0 < 25:
            return
        images = [cv2.cvtColor(self.net_frames[index][y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
                  for index in frames]
        self.net_windows[frame] = images, box, (x0, y0)

    def finish_video(self, video_meta):
        events = super().finish_video(video_meta)
        result = []
        scale = video_meta.width / 1920
        for event in events:
            window = self.net_windows.get(event.frame_id)
            if window is None:
                result.append(event)
                continue
            images, box, offset = window
            self.net_counts['turn_windows'] += 1
            reference = np.median(images[:3], axis=0).astype(np.uint8)
            tape = locate_tape(reference, box, offset)
            if tape is not None:
                self.net_counts['tapes_located'] += 1
                if tape_rebounded(images, tape, event, offset, box, scale):
                    self.net_counts['rejected'] += 1
                    continue
            result.append(event)
        self.net_frames.clear()
        self.net_windows.clear()
        return result
