"""Server-side match analysis built from raw worker sidecar records.

The worker writes trajectory, table quad and low-rate pose samples. This
module projects them into a rectified table plane, segments rallies and
landing zones, and derives player footwork/posture/stroke metrics.
"""

from collections import deque
import json
import math
from pathlib import Path
from threading import Condition, Event, RLock, Thread

TABLE_LENGTH = 2.74
TABLE_WIDTH = 1.525
TABLE_ASPECT = TABLE_LENGTH / TABLE_WIDTH
NET_NEUTRAL_HALF = 0.06
SIDES = ("left", "right")
DEPTHS = ("short", "mid", "deep")
LATERALS = ("left", "center", "right")
TOPDOWN_SIZE = (640, 356)


def solve_linear(matrix, vector):
    size = len(vector)
    rows = [list(map(float, row)) + [float(rhs)] for row, rhs in zip(matrix, vector)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) < 1e-12:
            raise ValueError("degenerate homography")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        for index in range(column, size + 1):
            rows[column][index] /= divisor
        for row in range(size):
            if row == column:
                continue
            factor = rows[row][column]
            if factor:
                for index in range(column, size + 1):
                    rows[row][index] -= factor * rows[column][index]
    return [rows[index][size] for index in range(size)]


def homography(source, target):
    matrix, vector = [], []
    for (x, y), (u, v) in zip(source, target):
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        vector.append(u)
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        vector.append(v)
    values = solve_linear(matrix, vector)
    return ((values[0], values[1], values[2]),
            (values[3], values[4], values[5]),
            (values[6], values[7], 1.0))


def project(matrix, x, y):
    if matrix is None:
        return None
    denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if abs(denominator) < 1e-9:
        return None
    u = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator
    v = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return u, v


def table_homography(quad):
    corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    return homography([(float(x), float(y)) for x, y in quad], corners)


def valid_quad(quad, width=1920.0, height=1080.0):
    if not isinstance(quad, list) or len(quad) != 4:
        return False
    try:
        points = [(float(point[0]), float(point[1])) for point in quad]
    except (TypeError, ValueError, IndexError):
        return False
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
        return False
    margin_x, margin_y = 0.15 * width, 0.15 * height
    if any(x < -margin_x or x > width + margin_x or y < -margin_y or y > height + margin_y
           for x, y in points):
        return False
    area = 0.0
    signs = []
    for index in range(4):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % 4]
        x2, y2 = points[(index + 2) % 4]
        area += x0 * y1 - x1 * y0
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        signs.append(cross)
    if abs(area) < 0.002 * width * height:
        return False
    return all(value > 0 for value in signs) or all(value < 0 for value in signs)


class AnalysisFeed:
    """Incrementally parse a sidecar JSONL file and forward records."""

    def __init__(self, on_record=None, poll=0.12):
        self.condition = Condition()
        self.on_record = on_record
        self.poll = poll
        self.path = None
        self.position = 0
        self.buffer = b""
        self.records = 0
        self.errors = 0
        self.stopping = Event()
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def set_path(self, path):
        with self.condition:
            self.path = Path(path) if path else None
            self.position = 0
            self.buffer = b""
            self.records = 0
            self.errors = 0
            self.condition.notify_all()

    def _parse(self):
        if not self.path or not self.path.exists():
            return
        with self.path.open("rb") as handle:
            if self.path.stat().st_size < self.position:
                self.position, self.buffer = 0, b""
            handle.seek(self.position)
            chunk = handle.read(1024 * 1024)
            self.position = handle.tell()
        if not chunk:
            return
        lines = (self.buffer + chunk).split(b"\n")
        self.buffer = lines.pop()
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line.decode("utf-8"))
                if not isinstance(record, dict):
                    raise ValueError
                if self.on_record is not None:
                    self.on_record(record)
                self.records += 1
            except (ValueError, TypeError, UnicodeDecodeError, KeyError, IndexError, AttributeError):
                self.errors += 1
        self.condition.notify_all()

    def _run(self):
        while not self.stopping.wait(self.poll):
            with self.condition:
                try:
                    self._parse()
                except OSError:
                    self.errors += 1

    def sync(self):
        with self.condition:
            for _ in range(64):
                before = self.position
                self._parse()
                try:
                    size = self.path.stat().st_size if self.path else 0
                except OSError:
                    break
                if self.position == before or self.position >= size:
                    break

    def close(self):
        self.stopping.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=1)


def _new_player():
    return {
        "frame": None, "image": None, "pos": None, "confidence": None,
        "last_pos": None, "last_pos_frame": None,
        "distance": 0.0, "move_time": 0.0,
        "min_u": None, "max_u": None, "min_v": None, "max_v": None,
        "stance_sum": 0.0, "stance_n": 0,
        "crouch_sum": 0.0, "crouch_n": 0,
        "lean_sum": 0.0, "lean_n": 0,
        "posture": {"stance": None, "crouch": None, "lean": None},
        "reaction_sum": 0.0, "reaction_n": 0,
        "reaction_pending": None,
    }


class MatchAnalysis:
    """Thread-safe live match state derived from worker sidecar records."""

    def __init__(self, rally_gap_s=4.0, pose_window=12):
        self.rally_gap_s = float(rally_gap_s)
        self.pose_window = int(pose_window)
        self.lock = RLock()
        self.reset()

    def reset(self):
        with self.lock:
            self.video_id = ""
            self.width, self.height, self.fps = 1920.0, 1080.0, 30.0
            self.angle = ""
            self.table = None
            self.matrix = None
            self.track_count = 0
            self.last_track_frame = -1
            self.recent_track = deque(maxlen=360)
            self.points = {}
            self.turn_candidates = []
            self.resolved_turns = set()
            self.pose_count = 0
            self.pose_samples = deque(maxlen=90)
            self.last_pose_frame = -1
            self.last_pose_people = None
            self.players = {side: _new_player() for side in SIDES}
            self.hits = []
            self.speed_history = deque(maxlen=6)
            self.current_speed = None
            self.max_speed = None

    def ingest(self, record):
        if not isinstance(record, dict):
            return
        kind = record.get("t")
        with self.lock:
            if kind == "meta":
                self._ingest_meta(record)
            elif kind == "table":
                self._ingest_table(record)
            elif kind == "track":
                self._ingest_track(record)
            elif kind == "pose":
                self._ingest_pose(record)

    def _ingest_meta(self, record):
        try:
            width, height, fps = float(record.get("w")), float(record.get("h")), float(record.get("fps"))
            if width > 1 and height > 1 and fps > 0:
                self.width, self.height, self.fps = width, height, fps
        except (TypeError, ValueError):
            pass
        self.video_id = str(record.get("video_id", self.video_id))
        self.angle = str(record.get("angle", self.angle))

    def _ingest_table(self, record):
        quad = record.get("q")
        try:
            width, height = float(record.get("w", self.width)), float(record.get("h", self.height))
        except (TypeError, ValueError):
            width, height = self.width, self.height
        if width <= 1 or height <= 1:
            width, height = self.width, self.height
        if not valid_quad(quad, width, height):
            return
        try:
            points = [(float(point[0]), float(point[1])) for point in quad]
            matrix = table_homography(points)
        except (TypeError, ValueError, IndexError):
            return
        self.width, self.height = width, height
        self.matrix = matrix
        self.table = {"quad": [[round(x, 1), round(y, 1)] for x, y in points],
                      "frame": record.get("f")}
        self._orient_table_from_people(self.last_pose_people)

    def _orient_table_from_people(self, people):
        """Choose the quad edge pair aligned with the two players as the long axis."""
        if self.matrix is None or not self.table or not isinstance(people, list):
            return
        candidates = []
        for raw in people:
            try:
                joints = [(float(point[0]), float(point[1]), float(point[2])) for point in raw]
            except (TypeError, ValueError, IndexError):
                continue
            if len(joints) != 17:
                continue
            left_shoulder, right_shoulder = joints[5], joints[6]
            torso_conf = sum(joints[index][2] for index in (5, 6, 11, 12)) / 4.0
            if left_shoulder[2] < 0.4 or right_shoulder[2] < 0.4 or torso_conf < 0.45:
                continue
            shoulder_width = math.hypot(right_shoulder[0] - left_shoulder[0],
                                        right_shoulder[1] - left_shoulder[1])
            if shoulder_width < max(6.0, 0.004 * (self.width or 1920.0)):
                continue
            hips = joints[11], joints[12]
            if hips[0][2] >= 0.35 and hips[1][2] >= 0.35:
                anchor = ((hips[0][0] + hips[1][0]) / 2.0,
                          (hips[0][1] + hips[1][1]) / 2.0)
            else:
                anchor = ((left_shoulder[0] + right_shoulder[0]) / 2.0,
                          (left_shoulder[1] + right_shoulder[1]) / 2.0)
            candidates.append((torso_conf * shoulder_width, shoulder_width, anchor))
        if len(candidates) < 2:
            return
        candidates.sort(key=lambda item: -item[0])
        first, second = candidates[0][2], candidates[1][2]
        vx, vy = second[0] - first[0], second[1] - first[1]
        norm = math.hypot(vx, vy)
        if norm < 0.08 * max(self.width or 1920.0, self.height or 1080.0):
            return
        quad = [(float(x), float(y)) for x, y in self.table["quad"]]

        def score(pair):
            values = []
            for index in pair:
                x1, y1 = quad[index]
                x2, y2 = quad[(index + 1) % 4]
                ex, ey = x2 - x1, y2 - y1
                length = math.hypot(ex, ey)
                if length < 1e-6:
                    continue
                values.append(abs((ex * vx + ey * vy) / (length * norm)))
            return sum(values) / len(values) if values else 0.0

        if score((1, 3)) > score((0, 2)) + 0.15:
            rotated = [quad[1], quad[2], quad[3], quad[0]]
            self.table["quad"] = [[round(x, 1), round(y, 1)] for x, y in rotated]
            self.matrix = table_homography(rotated)

    def projection(self, x, y):
        return project(self.matrix, x, y)

    def _meter_distance(self, first, second):
        du = (second[0] - first[0]) * TABLE_LENGTH
        dv = (second[1] - first[1]) * TABLE_WIDTH
        return math.hypot(du, dv)

    def _ingest_track(self, record):
        try:
            frame = int(record.get("f"))
            x, y, confidence = float(record.get("x")), float(record.get("y")), float(record.get("c", 1.0))
        except (TypeError, ValueError):
            return
        if not all(map(math.isfinite, (x, y, confidence))) or frame in self.points:
            return
        self.points[frame] = (x, y)
        if len(self.points) > 120:
            cutoff = frame - 90
            self.points = {key: value for key, value in self.points.items() if key >= cutoff}
        self.recent_track.append((frame, x, y, min(1.0, max(0.0, confidence))))
        self.track_count += 1
        self.last_track_frame = max(self.last_track_frame, frame)
        previous = None
        for offset in (1, 2, 3, 4):
            if frame - offset in self.points:
                previous = (frame - offset, *self.points[frame - offset])
                break
        if self.matrix is not None and previous is not None:
            dt = (frame - previous[0]) / self.fps
            if 0 < dt <= 0.2:
                start = self.projection(previous[1], previous[2])
                end = self.projection(x, y)
                if start is not None and end is not None and max(abs(start[0]), abs(end[0])) < 6:
                    speed = self._meter_distance(start, end) / dt
                    if 0.5 <= speed <= 35.0:
                        self.speed_history.append(speed)
                        recent = list(self.speed_history)[-3:]
                        self.current_speed = round(sum(recent) / len(recent), 2)
                        self.max_speed = max(self.max_speed or 0.0, speed)
        center = frame - 2
        first = self.points.get(center - 2)
        middle = self.points.get(center)
        if first is not None and middle is not None:
            v1 = (middle[0] - first[0], middle[1] - first[1])
            v2 = (x - middle[0], y - middle[1])
            s1 = math.hypot(*v1) / 2.0
            s2 = math.hypot(*v2) / 2.0
            scale = (self.width or 1920.0) / 1920.0
            if s1 >= 2.2 * scale and s2 >= 2.2 * scale:
                cosine = (v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2) + 1e-9)
                if cosine <= 0.2 and not self._turn_known(center):
                    self.turn_candidates.append([center, middle[0], middle[1], max(s1, s2)])
        self._resolve_turns()

    def _turn_known(self, frame):
        if any(abs(candidate[0] - frame) < 5 for candidate in self.turn_candidates):
            return True
        if any(abs(hit["f"] - frame) < 5 for hit in self.hits):
            return True
        return frame in self.resolved_turns

    def _ingest_pose(self, record):
        try:
            frame = int(record.get("f"))
            people = record.get("p") or []
        except (TypeError, ValueError):
            return
        if not isinstance(people, list):
            return
        self.last_pose_people = people
        self._orient_table_from_people(people)
        processed = []
        for raw in people:
            person = self._parse_person(raw)
            if person is not None:
                processed.append(person)
        selected = {}
        if self.matrix is not None:
            for person in processed:
                if person["pos"] is None:
                    continue
                side = "left" if person["pos"][0] < 0.5 else "right"
                if side not in selected or person["score"] > selected[side]["score"]:
                    selected[side] = person
        sample = {"f": frame, "players": selected, "people": processed}
        self.pose_samples.append(sample)
        if len(self.pose_samples) > 1 and self.pose_samples[-2]["f"] > frame:
            ordered = sorted(self.pose_samples, key=lambda item: item["f"])
            self.pose_samples = deque(ordered, maxlen=90)
        self.pose_count += 1
        self.last_pose_frame = max(self.last_pose_frame, frame)
        for side in SIDES:
            person = selected.get(side)
            if person is not None:
                self._update_player(side, person, frame)
        self._resolve_turns()

    def _parse_person(self, raw):
        try:
            joints = [(float(point[0]), float(point[1]), float(point[2])) for point in raw]
        except (TypeError, ValueError, IndexError):
            return None
        if len(joints) != 17:
            return None
        if not all(math.isfinite(value) for point in joints for value in point):
            return None
        left_shoulder, right_shoulder = joints[5], joints[6]
        torso_conf = sum(joints[index][2] for index in (5, 6, 11, 12)) / 4.0
        if left_shoulder[2] < 0.4 or right_shoulder[2] < 0.4 or torso_conf < 0.45:
            return None
        shoulder_width = math.hypot(right_shoulder[0] - left_shoulder[0],
                                    right_shoulder[1] - left_shoulder[1])
        if shoulder_width < max(6.0, 0.004 * (self.width or 1920.0)):
            return None
        shoulder_mid = ((left_shoulder[0] + right_shoulder[0]) / 2.0,
                        (left_shoulder[1] + right_shoulder[1]) / 2.0)
        hips = joints[11], joints[12]
        hips_ok = hips[0][2] >= 0.35 and hips[1][2] >= 0.35
        hip_mid = ((hips[0][0] + hips[1][0]) / 2.0, (hips[0][1] + hips[1][1]) / 2.0) \
            if hips_ok else shoulder_mid
        ankles = joints[15], joints[16]
        ankle_mid = ((ankles[0][0] + ankles[1][0]) / 2.0, (ankles[0][1] + ankles[1][1]) / 2.0) \
            if ankles[0][2] >= 0.35 and ankles[1][2] >= 0.35 else None
        foot = ankle_mid or hip_mid
        # Feet are on the floor below the tabletop plane; projecting them through
        # the tabletop homography pushes the marker far past the table width.
        # Use the higher-confidence hip midpoint as the standing-location anchor.
        anchor = hip_mid if hips_ok else shoulder_mid
        position = self.projection(anchor[0], anchor[1])
        score = 0.0
        if position is not None:
            u, v = position
            if -1.6 <= u <= 2.6 and -0.9 <= v <= 1.9:
                score = torso_conf * (shoulder_width / max(self.width or 1920.0, 1.0))
                score *= max(0.25, 1.0 - 0.4 * abs(v - 0.5))
            else:
                position = None
        return {"joints": joints, "shoulder_width": shoulder_width,
                "shoulder_mid": shoulder_mid, "hip_mid": hip_mid,
                "ankle_mid": ankle_mid, "torso_conf": torso_conf,
                "image": foot, "pos": position, "score": score}

    def _update_player(self, side, person, frame):
        player = self.players[side]
        if player["frame"] is not None and frame <= player["frame"]:
            return
        position = person["pos"]
        if position is None:
            return
        u, v = position
        if player["last_pos"] is not None and player["last_pos_frame"] is not None:
            dt = (frame - player["last_pos_frame"]) / self.fps
            distance = self._meter_distance(player["last_pos"], position)
            if 0 < dt <= 2.0 and distance / dt <= 12.0 and 0.02 <= distance <= 2.5:
                player["distance"] += distance
                player["move_time"] += dt
        pending = player.get("reaction_pending")
        if pending is not None:
            elapsing = (frame - pending["frame"]) / self.fps
            if 0 < elapsing <= 1.5:
                if self._meter_distance(pending["pos"], position) >= 0.12:
                    player["reaction_sum"] += elapsing * 1000.0
                    player["reaction_n"] += 1
                    player["reaction_pending"] = None
            elif elapsing > 1.5:
                player["reaction_pending"] = None
        player["last_pos"] = position
        player["last_pos_frame"] = frame
        player["frame"] = frame
        player["image"] = [round(person["image"][0], 1), round(person["image"][1], 1)]
        player["pos"] = [round(u, 4), round(v, 4)]
        player["confidence"] = round(person["torso_conf"], 2)
        player["min_u"] = u if player["min_u"] is None else min(player["min_u"], u)
        player["max_u"] = u if player["max_u"] is None else max(player["max_u"], u)
        player["min_v"] = v if player["min_v"] is None else min(player["min_v"], v)
        player["max_v"] = v if player["max_v"] is None else max(player["max_v"], v)
        joints = person["joints"]
        width = person["shoulder_width"]
        if joints[15][2] >= 0.35 and joints[16][2] >= 0.35:
            stance = math.hypot(joints[15][0] - joints[16][0],
                                joints[15][1] - joints[16][1]) / width
            if 0.3 <= stance <= 5.0:
                player["stance_sum"] += stance
                player["stance_n"] += 1
                player["posture"]["stance"] = round(stance, 3)
            if joints[11][2] >= 0.35 and joints[12][2] >= 0.35:
                hip_y = (joints[11][1] + joints[12][1]) / 2.0
                ankle_y = (joints[15][1] + joints[16][1]) / 2.0
                crouch = (ankle_y - hip_y) / width
                if -1.0 <= crouch <= 5.0:
                    player["crouch_sum"] += crouch
                    player["crouch_n"] += 1
                    player["posture"]["crouch"] = round(crouch, 3)
        if joints[11][2] >= 0.35 and joints[12][2] >= 0.35:
            hip_x = (joints[11][0] + joints[12][0]) / 2.0
            lean = (person["shoulder_mid"][0] - hip_x) / width
            if abs(lean) <= 2.0:
                player["lean_sum"] += lean
                player["lean_n"] += 1
                player["posture"]["lean"] = round(lean, 3)

    def _nearest_pose(self, frame):
        best = None
        for sample in self.pose_samples:
            if best is None or abs(sample["f"] - frame) < abs(best["f"] - frame):
                best = sample
        return best

    def _ball_speed_around(self, frame):
        before = self.points.get(frame - 2)
        after = self.points.get(frame + 2)
        if before is None or after is None or self.matrix is None:
            return None
        start, end = self.projection(*before), self.projection(*after)
        if start is None or end is None or max(abs(start[0]), abs(end[0])) > 6:
            return None
        speed = self._meter_distance(start, end) / (4.0 / self.fps)
        return round(speed, 1) if 0.5 <= speed <= 35.0 else None

    def _hit_from_sample(self, sample, frame, x, y):
        best = None
        for side, person in sample["players"].items():
            joints = person["joints"]
            width = person["shoulder_width"]
            for wrist_index, elbow_index in ((9, 7), (10, 8)):
                wrist = joints[wrist_index]
                if wrist[2] < 0.5:
                    continue
                elbow = joints[elbow_index]
                if elbow[2] >= 0.35 and math.hypot(wrist[0] - elbow[0], wrist[1] - elbow[1]) < 4.0:
                    continue
                ratio = math.hypot(wrist[0] - x, wrist[1] - y) / width
                if best is None or ratio < best[0]:
                    best = (ratio, side, person, wrist)
        if best is None or best[0] > 1.5:
            return None
        ratio, side, person, wrist = best
        shoulders = person["shoulder_mid"]
        width = person["shoulder_width"]
        position = self.projection(x, y)
        hit = {
            "f": int(frame), "side": side, "x": round(x, 1), "y": round(y, 1),
            "wrist_height": round((shoulders[1] - wrist[1]) / width, 3),
            "wrist_offset": round((wrist[0] - shoulders[0]) / width, 3),
            "distance": round(ratio, 2),
            "speed_mps": self._ball_speed_around(frame),
            "u": round(position[0], 4) if position else None,
            "v": round(position[1], 4) if position else None,
        }
        return hit

    def _resolve_turns(self):
        if not self.turn_candidates:
            return
        remaining = []
        for candidate in self.turn_candidates:
            frame, x, y, _ = candidate
            if frame in self.resolved_turns:
                continue
            sample = self._nearest_pose(frame)
            if sample is None or abs(sample["f"] - frame) > self.pose_window:
                if self.last_track_frame - frame > 45 or frame < self.last_pose_frame - 45:
                    self.resolved_turns.add(frame)
                else:
                    remaining.append(candidate)
                continue
            self.resolved_turns.add(frame)
            hit = self._hit_from_sample(sample, frame, x, y)
            if hit is None:
                continue
            if any(abs(existing["f"] - frame) < 4 for existing in self.hits):
                continue
            self.hits.append(hit)
            if len(self.hits) > 240:
                self.hits = self.hits[-240:]
            target = "right" if hit["side"] == "left" else "left"
            person = sample["players"].get(target)
            if person is not None and person["pos"] is not None:
                self.players[target]["reaction_pending"] = {
                    "frame": frame, "pos": tuple(person["pos"])}
        self.turn_candidates = remaining
        cutoff = self.last_track_frame - 120
        self.resolved_turns = {frame for frame in self.resolved_turns if frame >= cutoff}

    def _landings(self, events):
        items = []
        for event in events or []:
            if not isinstance(event, dict):
                continue
            try:
                frame = int(event.get("frame_id"))
                x, y = float(event.get("x")), float(event.get("y"))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            items.append((frame, x, y))
        items.sort()
        zones = {}
        output = []
        for frame, x, y in items:
            position = self.projection(x, y)
            u = v = side = depth = lateral = None
            if position is not None:
                u, v = position
                if not (math.isfinite(u) and math.isfinite(v)):
                    u = v = None
                else:
                    # Every detected landing is kept on the schematic: clamp
                    # slightly/excessively outside projections to the nearest
                    # table edge instead of dropping the point.
                    cu, cv = min(1.0, max(0.0, u)), min(1.0, max(0.0, v))
                    u, v = cu, cv
                    # Near-net points are unreliable: table-quad corner error or
                    # ball height can flip u across 0.5. Keep them as neutral.
                    if abs(cu - 0.5) >= NET_NEUTRAL_HALF:
                        side = "left" if cu < 0.5 else "right"
                        distance = abs(cu - 0.5) * 2.0
                        depth = "short" if distance < 1 / 3 else "mid" if distance < 2 / 3 else "deep"
                        lateral = "left" if cv < 1 / 3 else "center" if cv < 2 / 3 else "right"
                        key = (side, depth, lateral)
                        zones[key] = zones.get(key, 0) + 1
            output.append({"f": frame, "x": round(x, 1), "y": round(y, 1),
                           "u": round(u, 4) if u is not None else None,
                           "v": round(v, 4) if v is not None else None,
                           "side": side, "depth": depth, "lateral": lateral})
        return output, zones

    def _rallies(self, landings):
        gap = self.rally_gap_s * self.fps
        rallies = []
        current = None
        for item in landings:
            if current is not None and item["f"] - current["end"] <= gap:
                current["end"] = item["f"]
                current["landings"] += 1
                if item["side"] is not None:
                    current["sides"].append(item["side"])
            else:
                if current is not None:
                    rallies.append(current)
                current = {"start": item["f"], "end": item["f"], "landings": 1,
                           "sides": [item["side"]] if item["side"] is not None else []}
        if current is not None:
            rallies.append(current)
        return rallies

    def _aggregate(self, events):
        all_landings, zone_map = self._landings(events)
        landings = [item for item in all_landings if item["u"] is not None]
        unplaced = len(all_landings) - len(landings)
        rallies = self._rallies(landings)
        zones = [{"side": side, "depth": depth, "lateral": lateral,
                  "count": zone_map.get((side, depth, lateral), 0)}
                 for side in SIDES for depth in DEPTHS for lateral in LATERALS]
        blocked = set()
        for item in landings:
            for offset in range(-3, 4):
                blocked.add(item["f"] + offset)
        valid_hits = [hit for hit in self.hits if hit["f"] not in blocked]
        side_counts = {side: sum(1 for item in landings if item["side"] == side) for side in SIDES}
        hit_counts = {side: sum(1 for hit in valid_hits if hit["side"] == side) for side in SIDES}
        total = len(landings)
        return {
            "landings": landings, "unplaced": unplaced, "zones": zones, "rallies": rallies,
            "valid_hits": valid_hits, "side_counts": side_counts,
            "hit_counts": hit_counts,
            "avg_landings": round(total / len(rallies), 2) if rallies else 0.0,
            "max_landings": max((rally["landings"] for rally in rallies), default=0),
        }

    def _players_snapshot(self, aggregate):
        present_window = max(1, int(5 * self.fps))
        output = {}
        for side in SIDES:
            player = self.players[side]
            movement_speed = round(player["distance"] / player["move_time"], 2) \
                if player["move_time"] > 0 else None
            display_pos = None
            if player["pos"] is not None:
                edge_u = -0.05 if side == "left" else 1.05
                lateral = player["pos"][1]
                if not (-0.05 <= lateral <= 1.05) or abs(lateral - 0.5) > 0.45:
                    lateral = 0.5
                lateral = min(0.9, max(0.1, lateral))
                display_pos = [round(edge_u, 4), round(lateral, 4)]
            output[side] = {
                "present": player["frame"] is not None and
                           self.last_track_frame - player["frame"] <= present_window,
                "frame": player["frame"],
                "image": player["image"],
                "pos": display_pos,
                "confidence": player["confidence"],
                "posture": dict(player["posture"]),
                "average": {
                    "stance": round(player["stance_sum"] / player["stance_n"], 3)
                    if player["stance_n"] else None,
                    "crouch": round(player["crouch_sum"] / player["crouch_n"], 3)
                    if player["crouch_n"] else None,
                    "lean": round(player["lean_sum"] / player["lean_n"], 3)
                    if player["lean_n"] else None,
                },
                "movement": {
                    "distance_m": round(player["distance"], 2),
                    "speed_mps": movement_speed,
                    "span_u_m": round((player["max_u"] - player["min_u"]) * TABLE_LENGTH, 2)
                    if player["min_u"] is not None else None,
                    "span_v_m": round((player["max_v"] - player["min_v"]) * TABLE_WIDTH, 2)
                    if player["min_v"] is not None else None,
                },
                "hits": aggregate["hit_counts"][side],
                "last_hit_frame": max((hit["f"] for hit in aggregate["valid_hits"]
                                       if hit["side"] == side), default=None),
                "reaction_ms": round(player["reaction_sum"] / player["reaction_n"])
                if player["reaction_n"] else None,
            }
        return output

    def _snapshot_locked(self, events, session_dir=None):
        self._resolve_turns()
        aggregate = self._aggregate(events)
        landings = aggregate["landings"]
        track = []
        if self.recent_track:
            minimum = self.last_track_frame - int(4 * self.fps)
            for frame, x, y, confidence in self.recent_track:
                if frame < minimum:
                    continue
                position = self.projection(x, y)
                track.append([frame, round(x, 1), round(y, 1), round(confidence, 2),
                              round(position[0], 4) if position else None,
                              round(position[1], 4) if position else None])
        ball = None
        if self.recent_track:
            frame, x, y, confidence = self.recent_track[-1]
            position = self.projection(x, y)
            ball = {"f": frame, "x": round(x, 1), "y": round(y, 1),
                    "u": round(position[0], 4) if position else None,
                    "v": round(position[1], 4) if position else None}
        topdown = {"available": False, "ts": None, "width": TOPDOWN_SIZE[0],
                   "height": TOPDOWN_SIZE[1]}
        if session_dir:
            path = Path(session_dir) / "results" / "topdown.jpg"
            try:
                stat = path.stat()
                topdown.update(available=True, ts=stat.st_mtime_ns)
            except OSError:
                pass
        rallies = aggregate["rallies"]
        recent_rallies = [dict(rally) for rally in rallies[-12:]]
        hits_recent = [hit for hit in aggregate["valid_hits"][-40:]]
        players = self._players_snapshot(aggregate)
        stats = {
            "landings": len(landings),
            "landings_unplaced": aggregate["unplaced"],
            "landings_left": aggregate["side_counts"]["left"],
            "landings_right": aggregate["side_counts"]["right"],
            "rallies": len(rallies),
            "avg_landings": aggregate["avg_landings"],
            "max_landings": aggregate["max_landings"],
            "hits": len(aggregate["valid_hits"]),
            "hits_left": aggregate["hit_counts"]["left"],
            "hits_right": aggregate["hit_counts"]["right"],
            "speed_mps": self.current_speed,
            "max_speed_mps": round(self.max_speed, 1) if self.max_speed is not None else None,
            "zones": aggregate["zones"],
            "recent_rallies": recent_rallies,
            "track_points": self.track_count,
            "pose_samples": self.pose_count,
        }
        return {
            "ok": True,
            "seq": self.track_count + self.pose_count,
            "video": {"width": self.width, "height": self.height, "fps": self.fps,
                      "angle": self.angle, "video_id": self.video_id},
            "table": {"ready": self.matrix is not None,
                      "quad": self.table["quad"] if self.table else None,
                      "frame": self.table["frame"] if self.table else None},
            "topdown": topdown,
            "track": track,
            "ball": ball,
            "landings": landings[-500:],
            "hits": hits_recent,
            "players": players,
            "stats": stats,
        }

    def snapshot(self, events=None, session_dir=None):
        with self.lock:
            return self._snapshot_locked(events, session_dir)

    def summary(self, events=None):
        with self.lock:
            self._resolve_turns()
            aggregate = self._aggregate(events)
            players = self._players_snapshot(aggregate)
            return {
                "landings": len(aggregate["landings"]),
                "landings_unplaced": aggregate["unplaced"],
                "landings_left": aggregate["side_counts"]["left"],
                "landings_right": aggregate["side_counts"]["right"],
                "rallies": len(aggregate["rallies"]),
                "avg_landings": aggregate["avg_landings"],
                "max_landings": aggregate["max_landings"],
                "hits": len(aggregate["valid_hits"]),
                "hits_left": aggregate["hit_counts"]["left"],
                "hits_right": aggregate["hit_counts"]["right"],
                "max_speed_mps": round(self.max_speed, 1) if self.max_speed is not None else None,
                "zones": aggregate["zones"],
                "players": players,
                "track_points": self.track_count,
                "pose_samples": self.pose_count,
                "table_ready": self.matrix is not None,
            }

    def empty_snapshot(self):
        with self.lock:
            return self._snapshot_locked([], None)
