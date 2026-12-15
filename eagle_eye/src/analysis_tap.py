"""Side-channel match analysis capture for the live venue worker.

Writes raw trajectory, table geometry and low-rate pose samples to a JSONL
sidecar. The viewer draws a schematic table from the projected coordinates;
no warped camera image is generated. This tap never blocks or modifies the
inference pipeline; pose and table work drop jobs when busy so the frozen
ball/landing path is unaffected.

Table geometry comes from straight table boundary lines detected inside the
detector box, not from an axis-aligned box fallback. Candidate quads are
validated against the box and their supporting edge segments, oriented with
camera-angle prior or a reconstructed rectangle aspect ratio, and only
published after temporal consensus between repeated observations.
"""

from collections import deque
from itertools import combinations
import json
import math
from pathlib import Path
from threading import Condition, Event, Lock, Thread

import cv2
import numpy as np

TRACK_MIN_CONF = 0.6
MAX_POSE_PEOPLE = 6
TORSO = (5, 6, 11, 12)
TABLE_ASPECT = 2.74 / 1.525
TABLE_AREA_WEIGHT = 2.0
CONSENSUS_VOTES = 5
LOCKED_CHECK_FRAMES = 300


def _parse_angle(angle):
    text = str(angle if angle is not None else "").strip().rstrip("°度").strip()
    try:
        value = float(text)
    except ValueError:
        return None
    value = abs(value) % 360.0
    if value > 180.0:
        value = 360.0 - value
    return value


def long_axis_vertical(angle):
    """Infer whether the table length recedes vertically in the image."""
    value = _parse_angle(angle)
    if value is None:
        return False
    return min(value, 360.0 - value) < 22.5


def order_quad(points):
    """Return four clockwise corners starting at the top-left-most point."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def _merge_segments(segments, max_angle=4.0, max_dist=6.0):
    items = []
    for xa, ya, xb, yb in segments:
        length = float(np.hypot(xb - xa, yb - ya))
        if length < 1:
            continue
        angle = float(np.arctan2(yb - ya, xb - xa)) % np.pi
        dx, dy = (xb - xa) / length, (yb - ya) / length
        nx, ny = -dy, dx
        items.append({"x1": xa, "y1": ya, "x2": xb, "y2": yb, "len": length,
                      "angle": angle, "px": dx, "py": dy, "nx": nx, "ny": ny,
                      "off": nx * xa + ny * ya})
    items.sort(key=lambda s: -s["len"])
    lines = []
    for seg in items:
        best = None
        for line in lines:
            diff = abs(seg["angle"] - line["angle"])
            diff = min(diff, np.pi - diff)
            if diff > math.radians(max_angle):
                continue
            d1 = abs(line["nx"] * seg["x1"] + line["ny"] * seg["y1"] - line["off"])
            d2 = abs(line["nx"] * seg["x2"] + line["ny"] * seg["y2"] - line["off"])
            if max(d1, d2) > max_dist:
                continue
            ta = line["px"] * seg["x1"] + line["py"] * seg["y1"]
            tb = line["px"] * seg["x2"] + line["py"] * seg["y2"]
            lo, hi = min(ta, tb), max(ta, tb)
            gap = max(0.0, line["lo"] - hi, lo - line["hi"])
            if gap > max(30.0, 0.35 * seg["len"]):
                continue
            error = max(d1, d2)
            if best is None or error < best[0]:
                best = (error, line)
        if best is not None:
            line = best[1]
            line["segs"].append(seg)
            pts, weights = [], []
            for item in line["segs"]:
                pts.append((item["x1"], item["y1"])); weights.append(item["len"])
                pts.append((item["x2"], item["y2"])); weights.append(item["len"])
            pts = np.array(pts, np.float64)
            weights = np.array(weights, np.float64)
            mean = (pts * weights[:, None]).sum(0) / weights.sum()
            centered = pts - mean
            cov = (centered * weights[:, None]).T @ centered
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            direction = eigenvectors[:, np.argmax(eigenvalues)]
            if direction @ np.array([line["px"], line["py"]]) < 0:
                direction = -direction
            nx, ny = -direction[1], direction[0]
            line.update({"px": float(direction[0]), "py": float(direction[1]),
                         "nx": float(nx), "ny": float(ny),
                         "off": float(nx * mean[0] + ny * mean[1])})
            proj = pts @ direction
            line["lo"], line["hi"] = float(proj.min()), float(proj.max())
            line["len"] = sum(item["len"] for item in line["segs"])
            line["angle"] = float(np.arctan2(direction[1], direction[0])) % np.pi
        else:
            lo = min(seg["px"] * seg["x1"] + seg["py"] * seg["y1"],
                     seg["px"] * seg["x2"] + seg["py"] * seg["y2"])
            hi = max(seg["px"] * seg["x1"] + seg["py"] * seg["y1"],
                     seg["px"] * seg["x2"] + seg["py"] * seg["y2"])
            seg = dict(seg)
            seg["segs"] = [seg]
            seg["lo"], seg["hi"] = float(lo), float(hi)
            lines.append(seg)
    return lines


def _line_intersect(first, second):
    n1 = np.array([first["nx"], first["ny"]])
    n2 = np.array([second["nx"], second["ny"]])
    if abs(n1[0] * n2[1] - n1[1] * n2[0]) < 0.12:
        return None
    return np.linalg.solve(np.stack([n1, n2]), np.array([first["off"], second["off"]]))


def _side_support(line, p, q, dist_tol):
    length = float(np.hypot(*(q - p)))
    if length < 1:
        return 0.0
    direction = (q - p) / length
    normal = np.array([-direction[1], direction[0]])
    offset = normal @ p
    spans = []
    for seg in line["segs"]:
        pa = np.array([seg["x1"], seg["y1"]])
        pb = np.array([seg["x2"], seg["y2"]])
        if abs(normal @ pa - offset) > dist_tol and abs(normal @ pb - offset) > dist_tol:
            continue
        ta, tb = sorted((direction @ (pa - p), direction @ (pb - p)))
        lo, hi = max(0.0, ta), min(length, tb)
        if hi > lo:
            spans.append((lo, hi))
    if not spans:
        return 0.0
    spans.sort()
    covered = 0.0
    cur_lo, cur_hi = spans[0]
    for lo, hi in spans[1:]:
        if lo <= cur_hi + 2.0:
            cur_hi = max(cur_hi, hi)
        else:
            covered += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    covered += cur_hi - cur_lo
    return min(1.0, covered / length)


def find_table_quad(rgb, box):
    """Detect a table quadrilateral supported by straight lines inside box.

    Returns {"quad", "score", "ar", ...} in original frame coordinates or None.
    The detector box alone is never returned as a quad.
    """
    x0, y0, x1, y1 = [int(v) for v in np.asarray(box, np.float64).reshape(-1)[:4]]
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    pad = min(48, max(8, int(0.04 * max(x1 - x0, y1 - y0))))
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(rgb.shape[1], x1 + pad), min(rgb.shape[0], y1 + pad)
    crop = cv2.cvtColor(rgb[ry0:ry1, rx0:rx1], cv2.COLOR_RGB2BGR)
    h, w = crop.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    brightness = float(np.median(gray))
    low = int(max(12.0, 0.55 * brightness))
    high = int(min(255.0, max(low * 2.2, 90.0)))
    edges = cv2.Canny(gray, low, high)
    min_len = max(12.0, 0.10 * max(w, h))
    detected = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30,
                               minLineLength=min_len,
                               maxLineGap=max(8, int(0.03 * max(w, h))))
    if detected is None:
        return None
    segments = [seg for seg in detected.reshape(-1, 4)
                if np.hypot(seg[2] - seg[0], seg[3] - seg[1]) >= min_len]
    if len(segments) < 4:
        return None
    lines = _merge_segments(segments, max_angle=4.0,
                            max_dist=max(4.0, 0.020 * max(w, h)))
    lines = [line for line in lines if line["len"] >= max(18.0, 0.14 * max(w, h))]
    lines.sort(key=lambda line: -line["len"])
    lines = lines[:10]
    if len(lines) < 4:
        return None
    border_w = float(x1 - x0)
    border_h = float(y1 - y0)
    support_tol = max(2.5, 0.009 * max(w, h))
    best = None
    for combo in combinations(lines, 4):
        first, second, third, fourth = combo
        for ordered in ((first, second, third, fourth),
                        (first, second, fourth, third),
                        (first, third, second, fourth)):
            corners = []
            ok = True
            for index in range(4):
                point = _line_intersect(ordered[index], ordered[(index + 1) % 4])
                if point is None:
                    ok = False
                    break
                corners.append(point)
            if not ok:
                continue
            pts = order_quad(corners)
            if not cv2.isContourConvex(np.int32(pts)):
                continue
            if (pts[:, 0].min() < -2 or pts[:, 1].min() < -2
                    or pts[:, 0].max() > w + 2 or pts[:, 1].max() > h + 2):
                continue
            area = abs(cv2.contourArea(pts.astype(np.float32)))
            ratio = area / max(border_w * border_h, 1.0)
            if ratio < 0.24 or ratio > 1.02:
                continue
            lengths = np.array([float(np.hypot(*(pts[(i + 1) % 4] - pts[i])))
                                for i in range(4)])
            if lengths.min() < 0.10 * max(border_w, border_h):
                continue
            supports = []
            for index in range(4):
                p, q = pts[index], pts[(index + 1) % 4]
                angle = math.atan2(q[1] - p[1], q[0] - p[0]) % math.pi
                best_support = 0.0
                for line in ordered:
                    diff = abs(angle - line["angle"])
                    diff = min(diff, math.pi - diff)
                    if diff > math.radians(4.0):
                        continue
                    best_support = max(best_support, _side_support(line, p, q, support_tol))
                supports.append(float(best_support))
            if min(supports) < 0.20:
                continue
            mean_support = float(np.sum(np.array(supports) * lengths) / lengths.sum())
            score = mean_support + TABLE_AREA_WEIGHT * ratio
            if best is None or score > best["score"]:
                quad = pts.astype(np.float64).copy()
                quad[:, 0] += rx0
                quad[:, 1] += ry0
                best = {"quad": quad, "score": float(score), "ar": float(ratio),
                        "supports": supports, "box": [x0, y0, x1, y1]}
    return best


def _aspect_ratio_vote(quad, width, height):
    """Return ratio of reconstructed edge lengths for cyclic edge 0->1 vs 1->2."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    centered = q - np.array([width / 2.0, height / 2.0])
    source = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    try:
        matrix = cv2.getPerspectiveTransform(source, centered.astype(np.float32))
    except cv2.error:
        return None
    matrix = matrix.astype(np.float64)
    h1, h2 = matrix[:, 0], matrix[:, 1]
    denom = h1[2] * h2[2]
    if abs(denom) < 1e-12:
        return None
    f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / denom
    if f2 <= 0:
        return None
    focal = math.sqrt(f2)
    max_dim = max(width, height)
    if not (0.13 * max_dim <= focal <= 3.2 * max_dim):
        return None
    r1 = np.array([h1[0] / focal, h1[1] / focal, h1[2]])
    r2 = np.array([h2[0] / focal, h2[1] / focal, h2[2]])
    return float(np.linalg.norm(r1) / max(np.linalg.norm(r2), 1e-9))


def canonical_quad(quad, angle, width=1920.0, height=1080.0):
    """Rotate corners so canonical x runs along physical table length."""
    q = np.asarray(quad, np.float64).reshape(4, 2).copy()
    degree = _parse_angle(angle)
    edges = [q[(i + 1) % 4] - q[i] for i in range(4)]
    pair_a = [edges[0], edges[2]]
    pair_b = [edges[1], edges[3]]

    def verticalness(pair):
        return float(np.mean([abs(math.sin(math.atan2(e[1], e[0]))) for e in pair]))

    choose_b = None
    if degree is not None and (degree < 22.5 or degree > 157.5):
        choose_b = verticalness(pair_b) > verticalness(pair_a)
    elif degree is not None and 67.5 <= degree <= 112.5:
        choose_b = verticalness(pair_b) < verticalness(pair_a)
    else:
        ratio = _aspect_ratio_vote(q, width, height)
        if ratio is not None:
            d_len = abs(math.log(ratio / TABLE_ASPECT))
            d_wid = abs(math.log(ratio / (1.0 / TABLE_ASPECT)))
            if abs(d_len - d_wid) > 0.08:
                choose_b = d_wid < d_len
        if choose_b is None:
            lengths = [float(np.hypot(*e)) for e in edges]
            choose_b = (lengths[1] + lengths[3]) > (lengths[0] + lengths[2])
    if choose_b:
        q = np.roll(q, -1, axis=0)
    if q[2].sum() < q[0].sum():
        q = np.roll(q, -2, axis=0)
    return q


def _max_corner_distance(first, second):
    return float(np.linalg.norm(np.asarray(first) - np.asarray(second), axis=1).max())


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
                 pose_sampler=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pose_every = max(1, int(pose_every))
        self.topdown_every = max(1, int(topdown_every))
        self.pose_sampler = pose_sampler
        self.width = int(video.width)
        self.height = int(video.height)
        self.angle = "" if angle is None else str(angle)
        self.lock = Lock()
        self.file = (self.output_dir / "analysis.jsonl").open("a", encoding="utf-8")
        self.counts = {"track": 0, "table": 0, "pose": 0,
                       "pose_errors": 0, "jobbusy_dropped": 0}
        self.last_track_frame = -1
        self.seen_table_frame = -1
        self.latest_box = None
        self.processed_box_frame = -1
        self.last_detection_frame = -10**9
        self.candidates = deque(maxlen=32)
        self.quad = None
        self.quad_votes = 0
        self.locked = False
        self.pose_pending = False
        self.next_pose = 0
        self.next_topdown = 0
        self.stopping = Event()
        self.condition = Condition()
        self.job = None
        self.worker = Thread(target=self._topdown_loop, name="analysis-topdown", daemon=True)
        self._write({"t": "meta", "video_id": video.video_id, "w": self.width,
                     "h": self.height, "fps": float(video.fps),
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

    def _update_latest_box(self, index, solution):
        newest = None
        newest_frame = self.seen_table_frame
        for entry in getattr(solution, "table_boxes", ()):
            try:
                frame = int(entry[0])
            except (TypeError, ValueError, IndexError):
                continue
            if frame > newest_frame:
                newest_frame = frame
                newest = entry
        self.seen_table_frame = newest_frame
        if newest is None or len(newest) < 2 or newest[1] is None:
            return
        width = int(newest[2]) if len(newest) > 2 and newest[2] else self.width
        height = int(newest[3]) if len(newest) > 3 and newest[3] else self.height
        box = np.asarray(newest[1], np.float64).reshape(-1)[:4]
        if not np.all(np.isfinite(box)):
            return
        self.latest_box = (int(newest[0]), int(index), box, width, height)

    def _consensus(self):
        if len(self.candidates) < 2:
            return None
        tol = 0.035 * math.hypot(self.width, self.height)
        best = None
        for quad, _ in self.candidates:
            members = [(candidate, score) for candidate, score in self.candidates
                       if _max_corner_distance(quad, candidate) <= tol]
            if len(members) < 2:
                continue
            total_score = sum(score for _, score in members)
            if best is None or (len(members), total_score) > (best[0], best[1]):
                center = np.median(np.stack([candidate for candidate, _ in members]), axis=0)
                best = (len(members), total_score, center)
        if best is None:
            return None
        return best[2], best[0]

    def _consider_box(self, rgb, box_info):
        box_frame, index, box, width, height = box_info
        if self.locked and box_frame - self.last_detection_frame < LOCKED_CHECK_FRAMES:
            return
        self.last_detection_frame = box_frame
        result = find_table_quad(rgb, box)
        if result is None:
            return
        quad = canonical_quad(result["quad"], self.angle, width, height)
        degree = _parse_angle(self.angle)
        if degree is not None and (22.5 <= degree < 67.5 or 112.5 < degree <= 157.5):
            if result["ar"] < 0.46:
                return
            ratio = _aspect_ratio_vote(quad, width, height)
            if ratio is None or abs(math.log(ratio / TABLE_ASPECT)) > 0.19:
                return
        elif result["ar"] < 0.35:
            return
        tol = 0.035 * math.hypot(self.width, self.height)
        if self.locked and self.quad is not None:
            if _max_corner_distance(quad, self.quad) <= tol:
                return
            self.locked = False
            self.candidates.clear()
        self.candidates.append((quad, result["score"]))
        consensus = self._consensus()
        if consensus is None:
            return
        stable, votes = consensus
        self.quad_votes = votes
        changed = self.quad is None or _max_corner_distance(stable, self.quad) > max(
            4.0, 0.004 * math.hypot(self.width, self.height))
        if changed:
            self.quad = stable
            self.counts["table"] += 1
            points = [[round(float(x), 1), round(float(y), 1)] for x, y in stable]
            self._write({"t": "table", "f": int(index), "w": int(width),
                         "h": int(height), "q": points})
        if votes >= CONSENSUS_VOTES:
            self.locked = True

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

    def _submit_topdown(self, index, rgb):
        with self.condition:
            if self.job is not None:
                self.counts["jobbusy_dropped"] += 1
            self.job = (int(index), rgb)
            self.condition.notify()

    def _topdown_loop(self):
        while True:
            with self.condition:
                while self.job is None and not self.stopping.is_set():
                    self.condition.wait(0.2)
                if self.stopping.is_set() and self.job is None:
                    return
                index, rgb = self.job
                self.job = None
                box_info = None
                if self.latest_box is not None and self.latest_box[0] > self.processed_box_frame:
                    box_info = self.latest_box
                    self.processed_box_frame = box_info[0]
            if box_info is not None:
                try:
                    self._consider_box(rgb, box_info)
                except Exception:
                    pass

    def frame(self, index, rgb, solution):
        self._update_latest_box(index, solution)
        if self.pose_sampler is not None and not self.pose_pending and index >= self.next_pose:
            self.pose_pending = True
            submitted = self.pose_sampler(index, rgb, lambda people, error=None: self._on_pose(index, people, error))
            if submitted:
                self.next_pose = index + self.pose_every
            else:
                self.pose_pending = False
        if index >= self.next_topdown:
            if self.latest_box is not None and self.latest_box[0] > self.processed_box_frame:
                self.next_topdown = index + self.topdown_every
                self._submit_topdown(index, rgb)

    def stats(self):
        return dict(self.counts, last_track_frame=self.last_track_frame,
                    table_ready=self.quad is not None, table_votes=self.quad_votes,
                    table_locked=self.locked)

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
