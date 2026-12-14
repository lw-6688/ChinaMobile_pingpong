"""Side-channel match analysis capture for the live venue worker.

Writes raw trajectory, table geometry and low-rate pose samples to a JSONL
sidecar and keeps one rectified top-down table image. This tap never blocks
or modifies the inference pipeline; pose and top-down work drop frames when
busy so the frozen ball/landing path is unaffected.
"""

from itertools import combinations
import json
import os
from pathlib import Path
from threading import Condition, Event, Lock, Thread

import cv2
import numpy as np

TOPDOWN_SIZE = (640, 356)
TRACK_MIN_CONF = 0.6
MAX_POSE_PEOPLE = 6
TORSO = (5, 6, 11, 12)


def order_quad(points):
    """Return four clockwise corners starting at the top-left-most point."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 4:
        return None
    hull = cv2.convexHull(pts)
    perimeter = cv2.arcLength(hull, True)
    quad = None
    if perimeter > 1:
        for epsilon in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
            approx = cv2.approxPolyDP(hull, epsilon * perimeter, True).reshape(-1, 2)
            if len(approx) == 4:
                quad = approx
                break
            if len(approx) < 4:
                break
    if quad is None:
        corners = hull.reshape(-1, 2)
        if len(corners) > 16:
            reduced = cv2.approxPolyDP(hull, 0.02 * perimeter, True).reshape(-1, 2)
            corners = reduced if len(reduced) >= 4 else corners[:16]
        best, best_area = None, 0.0
        for selection in combinations(range(len(corners)), 4):
            candidate = corners[list(selection)]
            area = abs(cv2.contourArea(candidate.reshape(-1, 1, 2)))
            if area > best_area:
                best, best_area = candidate, area
        quad = best
    if quad is None:
        return None
    center = quad.mean(axis=0)
    angles = np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0])
    quad = quad[np.argsort(angles)]
    start = int(np.argmin(quad.sum(axis=1)))
    return np.roll(quad, -start, axis=0)


def long_axis_vertical(angle):
    """Infer whether the table length recedes vertically in the image."""
    text = str(angle if angle is not None else "").strip().rstrip("°度").strip()
    try:
        value = float(text)
    except ValueError:
        return False
    return min(abs(value), abs(value - 360.0)) < 22.5


def canonical_quad(image_quad, vertical_long=False):
    """Rotate corners so canonical x runs along the physical table length."""
    quad = [[float(x), float(y)] for x, y in image_quad]
    if vertical_long:
        quad = [quad[1], quad[2], quad[3], quad[0]]
    return quad


def quad_from_hull(hull, box):
    if hull is not None:
        quad = order_quad(hull)
        if quad is not None:
            return quad
    if box is not None:
        x0, y0, x1, y1 = map(float, box)
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return None


def _pose_people(people):
    rows = []
    for person in people:
        try:
            joints = np.asarray(person, dtype=np.float32).reshape(17, 3)
        except (ValueError, TypeError):
            continue
        torso = float(np.mean(joints[list(TORSO), 2]))
        shoulders = joints[[5, 6]]
        width = float(np.linalg.norm(shoulders[0, :2] - shoulders[1, :2]))
        if torso < 0.35 or width < 1:
            continue
        rows.append((torso * width, joints))
    rows.sort(key=lambda item: item[0], reverse=True)
    output = []
    for _, joints in rows[:MAX_POSE_PEOPLE]:
        output.append([[round(float(x), 1), round(float(y), 1), round(float(score), 2)]
                       for x, y, score in joints])
    return output


class AnalysisTap:
    """Bounded sidecar writer for trajectory, table quad, poses and top-down."""

    def __init__(self, output_dir, video, angle=None, pose_every=15, topdown_every=4,
                 pose_sampler=None, topdown_size=TOPDOWN_SIZE):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.topdown_path = self.output_dir / "topdown.jpg"
        self.pose_every = max(1, int(pose_every))
        self.topdown_every = max(1, int(topdown_every))
        self.pose_sampler = pose_sampler
        self.topdown_size = topdown_size
        self.angle = "" if angle is None else str(angle)
        self.lock = Lock()
        self.file = (self.output_dir / "analysis.jsonl").open("a", encoding="utf-8")
        self.counts = {"track": 0, "table": 0, "pose": 0, "topdown": 0,
                       "pose_errors": 0, "topdown_errors": 0, "topdown_dropped": 0}
        self.last_track_frame = -1
        self.seen_table_frame = -1
        self.image_quad = None
        self.quad = None
        self.pose_pending = False
        self.next_pose = 0
        self.next_topdown = 0
        self.stopping = Event()
        self.condition = Condition()
        self.job = None
        self.worker = Thread(target=self._topdown_loop, name="analysis-topdown", daemon=True)
        self._write({"t": "meta", "video_id": video.video_id, "w": int(video.width),
                     "h": int(video.height), "fps": float(video.fps),
                     "angle": self.angle, "min_conf": TRACK_MIN_CONF})
        self.worker.start()

    def _write(self, record):
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=False)
        with self.lock:
            if self.file is None:
                return
            self.file.write(line + "\n")
            self.file.flush()

    def track(self, frame, x, y, confidence):
        if confidence < TRACK_MIN_CONF or frame <= self.last_track_frame:
            return
        self.last_track_frame = frame
        self.counts["track"] += 1
        self._write({"t": "track", "f": int(frame), "x": round(float(x), 1),
                     "y": round(float(y), 1), "c": round(float(confidence), 2)})

    def _update_table(self, index, solution):
        boxes = getattr(solution, "table_boxes", ())
        new_box = None
        seen = self.seen_table_frame
        for entry in boxes:
            try:
                frame = int(entry[0])
            except (TypeError, ValueError, IndexError):
                continue
            if frame > seen:
                seen = frame
                new_box = entry
        self.seen_table_frame = seen
        if new_box is None or new_box[1] is None:
            return
        box_frame, box, width, height = new_box
        hull = None
        for entry in reversed(getattr(solution, "surfaces", ())):
            try:
                frame, candidate = int(entry[0]), entry[1]
            except (TypeError, ValueError, IndexError):
                continue
            if abs(frame - box_frame) <= 15 and candidate is not None:
                hull = candidate
                break
        image_quad = quad_from_hull(hull, box)
        if image_quad is None:
            return
        self.image_quad = image_quad.astype(float)
        self.quad = canonical_quad(self.image_quad, long_axis_vertical(self.angle))
        self.counts["table"] += 1
        self._write({"t": "table", "f": int(index), "w": int(width), "h": int(height),
                     "q": [[round(x, 1), round(y, 1)] for x, y in self.quad]})

    def _to_pose_record(self, index, people):
        if people is None:
            return None
        rows = _pose_people(people)
        if not rows:
            return None
        return {"t": "pose", "f": int(index), "p": rows}

    def _on_pose(self, index, people, error=None):
        try:
            if error is not None:
                self.counts["pose_errors"] += 1
                return
            record = self._to_pose_record(index, people)
            if record is not None:
                self.counts["pose"] += 1
                self._write(record)
        finally:
            with self.lock:
                self.pose_pending = False

    def _submit_topdown(self, index, rgb, quad):
        with self.condition:
            if self.job is not None:
                self.counts["topdown_dropped"] += 1
            self.job = (int(index), rgb, [list(point) for point in quad])
            self.condition.notify()

    def _topdown_loop(self):
        width, height = self.topdown_size
        target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                           [0, height - 1]], dtype=np.float32)
        while True:
            with self.condition:
                while self.job is None and not self.stopping.is_set():
                    self.condition.wait(0.2)
                if self.stopping.is_set() and self.job is None:
                    return
                _, rgb, quad = self.job
                self.job = None
            try:
                matrix = cv2.getPerspectiveTransform(np.float32(quad), target)
                warped = cv2.warpPerspective(rgb, matrix, (width, height))
                encoded, buffer = cv2.imencode(".jpg", cv2.cvtColor(warped, cv2.COLOR_RGB2BGR),
                                               [cv2.IMWRITE_JPEG_QUALITY, 72])
                if not encoded:
                    raise RuntimeError("JPEG encode failed")
                temporary = self.topdown_path.with_suffix(".tmp")
                temporary.write_bytes(buffer.tobytes())
                os.replace(temporary, self.topdown_path)
                self.counts["topdown"] += 1
            except Exception:
                self.counts["topdown_errors"] += 1

    def frame(self, index, rgb, solution):
        self._update_table(index, solution)
        if self.pose_sampler is not None and not self.pose_pending and index >= self.next_pose:
            self.pose_pending = True
            submitted = self.pose_sampler(index, rgb, lambda people, error=None: self._on_pose(index, people, error))
            if submitted:
                self.next_pose = index + self.pose_every
            else:
                self.pose_pending = False
        if self.quad is not None and index >= self.next_topdown:
            self.next_topdown = index + self.topdown_every
            self._submit_topdown(index, rgb, self.quad)

    def stats(self):
        return dict(self.counts, last_track_frame=self.last_track_frame,
                    table_ready=self.quad is not None)

    def close(self):
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()
        self.worker.join(timeout=2)
        with self.lock:
            if self.file is not None:
                try:
                    self.file.close()
                finally:
                    self.file = None
